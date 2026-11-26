"""Validate proposals, align quotes, then atomically commit only verified edits."""
from copy import deepcopy
import json
import re

from clh_refinement.data import Failure, catalogue
from clh_refinement import protocol as v1
from .schema import EvidenceAudit, Verification


def _unique(values):
    return list(dict.fromkeys(values))


def validate_audit(content, case):
    audit = v1.parse(content, EvidenceAudit)
    normalizations = []
    entries = [('coverage/'+k,v) for k,v in audit['coverage'].items()]
    for issue in audit['issues']:
        entries.append((issue['issue_id'],issue))
        entries.extend((issue['issue_id']+'/attribute/'+str(i),a)
                       for i,a in enumerate(issue['evidence']['attributes']))
    for path,entry in entries:
        refs = entry['evidence_refs']
        if refs != _unique(refs):
            normalizations.append({'path':path,'before':refs,'after':_unique(refs)})
            entry['evidence_refs'] = _unique(refs)
    # Legacy adapters use certainty only for CLINICAL support, never code-mapping uncertainty.
    for issue in audit['issues']:
        issue['certainty']='clear' if issue['clinical_support']=='clear' else 'uncertain'
    plain = {**audit,'issues':[{k:i[k] for k in v1.Issue.model_fields} for i in audit['issues']]}
    v1.validate_audit(json.dumps(plain), case)
    available = catalogue(case)[0]
    for issue in audit['issues']:
        for attribute in issue['evidence']['attributes']:
            if not set(attribute['evidence_refs']).issubset(available):
                raise Failure('evidence_error','Clinical attributes contain unknown source IDs')
            if attribute['provenance']=='explicit_in_note' and not attribute['evidence_refs']:
                raise Failure('evidence_error','Explicit clinical attributes require a source reference')
    audit['evidence_normalizations'] = normalizations
    return audit


def routing_audit(audit, case=None):
    """Separate retrieval uncertainty from clinical/codability ambiguity.

    This only dispatches tools. It grants no permission to add or remove codes;
    structural Controller checks and the one-shot Verifier are unchanged.
    The raw model audit remains saved separately.
    """
    routed=deepcopy(audit);decisions={}
    for issue in routed['issues']:
        original=issue['recommended_action'];evidence=issue['evidence']
        scoped_uncertain=(case is not None and len(case['notes'])==1 and
            'discharge' in case['notes'][0]['note_type'].casefold() and
            evidence['assertion']=='uncertain' and evidence['temporality'] in {'current','ongoing_chronic'})
        direct=(issue['clinical_support']=='clear' and bool(issue['evidence_refs']) and
                evidence['basis'] in {'diagnosis_statement','history_status_statement'} and
                (evidence['assertion']=='affirmed' or scoped_uncertain) and evidence['temporality']!='unknown' and
                evidence['experiencer'] in {'patient','family'})
        uncertainty=issue['coding_uncertainty']
        reason='Use requested action with clinical-support certainty'
        if not direct:
            issue['recommended_action']='review';reason='Clinical evidence, assertion or status remains unresolved'
        elif uncertainty in {'coding_applicability','mixed'}:
            issue['recommended_action']='review';reason='Codability/applicability unresolved; not only a mapping question'
        elif uncertainty=='code_mapping' and original!='retain' and issue['issue_type'] in {'E01','E03','E05'}:
            issue['recommended_action']='retrieve_codes' if issue['issue_type']=='E01' else 'compare_candidates'
            reason='Clear documented concept; resolve code-mapping uncertainty through official candidates'
        decisions[issue['issue_id']]={'clinical_support':issue['clinical_support'],
            'coding_uncertainty':uncertainty,'requested_action':original,
            'effective_action':issue['recommended_action'],'dispatch_reason':reason}
        # Unverified code guesses in free-text rationales do not enter later decisions.
        # No clinical source text is edited; the complete original audit is retained.
        issue['reason']='Suspected '+issue['issue_type']+' issue; assess structured evidence and official candidates independently.'
        evidence['coding_uncertainties']=[uncertainty] if uncertainty!='none' else []
    return routed,decisions


def validate_proposals(content, case, audit, tools, reference):
    decisions = v1.parse(content, v1.Correction)['decisions']
    if set(decisions) != {i['issue_id'] for i in audit['issues']}:
        raise Failure('coverage_error','Controller must address each issue exactly once')
    eligible, checks = {}, {}
    for iid, decision in decisions.items():
        decision['evidence_refs'] = _unique(decision['evidence_refs'])
        # Structural validation runs on a hypothetical copy, never on actual final codes.
        isolated = {k:{'action':'keep','old_codes':[],'new_codes':[], 'evidence_refs':[],
            'rule_refs':[], 'certainty':'uncertain','reason':'Other proposal validated separately'} for k in decisions}
        isolated[iid] = decision
        _, trace = v1.apply_correction(json.dumps({'decisions':isolated}),case,audit,tools,reference)
        check = next(t for t in trace if t['issue_id']==iid)
        checks[iid] = check
        if check['applied']:
            eligible[iid] = decision
    return {'decisions':decisions,'eligible':eligible,'structural_checks':checks}


def align_quote(item, case):
    """Exact or unique whitespace-only alignment; never change words or cross notes."""
    refs, _ = catalogue(case)
    if len(case['notes']) != 1 or item['evidence_ref'] not in refs:
        raise Failure('evidence_error','Evidence must identify the single evaluated source note')
    cited = refs[item['evidence_ref']]
    full = case['notes'][0]['text']
    wanted = item['quote']
    pattern = re.escape(wanted)
    matches = list(re.finditer(pattern,cited['quote']))
    repair = 'exact'
    whitespace_pattern = r'\s+'.join(re.escape(t) for t in wanted.strip().split())
    if not whitespace_pattern:
        raise Failure('evidence_error','Quote is empty after whitespace normalization')
    if not matches:
        matches = list(re.finditer(whitespace_pattern,cited['quote']))
        if matches:repair='unique_whitespace_only'
    if len(matches)==1:
        start,end = cited['start']+matches[0].start(),cited['start']+matches[0].end()
    elif len(matches)>1:
        raise Failure('evidence_error','Quote has multiple matches in its cited passage')
    else:
        matches = list(re.finditer(pattern,full))
        if not matches:
            matches = list(re.finditer(whitespace_pattern,full))
            repair = 'unique_whitespace_only'
        if len(matches)!=1:
            raise Failure('evidence_error','Quote is absent or ambiguous within this note')
        start,end = matches[0].span()
    anchor = next(k for k,v in refs.items() if v['start']<=start<v['end'])
    return {'evidence_ref':anchor,'note_id':case['notes'][0]['note_id'], 'start':start,'end':end,
        'quote':full[start:end], 'requested_ref':item['evidence_ref'],'requested_quote':wanted,
        'relocated':anchor!=item['evidence_ref'] or not (cited['start']<=start and end<=cited['end']),
        'alignment':repair}


def _resolve(items, case):
    resolved=[]
    for item in items:
        value=align_quote(item,case)
        if not any((r['start'],r['end'])==(value['start'],value['end']) for r in resolved):
            resolved.append(value)
    return resolved


def _code_gate(code, check, case, context):
    if check['status'] not in {'supported','supported_after_relocation'}:
        return 'Verifier did not support this code', []
    if check['basis'] in {'indirect_only','unknown'}:
        return 'A new diagnosis cannot rely on indirect evidence alone', []
    if not check['attributes_checked'] or not check['contradictory_context_checked']:
        return 'Attribute and contradictory-context checks must be completed', []
    if check['temporality']=='unknown':
        return 'Clinical temporal status remains unresolved', []
    descriptions = {r['original_code']:r['description'] or '' for r in context['code_checks']}
    family_code = descriptions.get(code,'').casefold().startswith('family history')
    if check['experiencer']!='patient' and not (check['experiencer']=='family' and family_code):
        return 'Experiencer does not match the proposed code', []
    conventions = context['conventions']
    if not set(check['convention_refs']).issubset(conventions):
        return 'Unknown official convention reference', []
    for rid in check['convention_refs']:
        if rid.startswith('IDX:') and conventions[rid]['owner']!=code:
            return 'Index convention belongs to another code', []
    if check['assertion']=='uncertain':
        discharge = 'discharge' in case['notes'][0]['note_type'].casefold()
        if not (discharge and check['at_discharge'] and
                check['basis']=='inpatient_discharge_uncertainty' and
                'CTX:inpatient_uncertain' in check['convention_refs']):
            return 'Uncertain diagnosis lacks the scoped inpatient discharge convention', []
    elif check['assertion']!='affirmed':
        return 'Diagnosis assertion is not supported', []
    try:
        evidence=_resolve(check['evidence'],case)
    except Failure as exc:
        return str(exc), []
    if not evidence:
        return 'Accepted codes require a real supporting source quotation', []
    anchors = {r['evidence_ref'] for r in evidence} | {r['requested_ref'] for r in evidence}
    for attribute in check['attributes']:
        if not set(attribute['convention_refs']).issubset(conventions):
            return 'Attribute cites an unavailable official convention', evidence
        if attribute['provenance']=='not_supported':
            return 'A selected code attribute is unsupported', evidence
        if attribute['provenance']=='official_convention' and not attribute['convention_refs']:
            return 'Default attributes require a supplied official convention', evidence
        if attribute['provenance']=='official_convention':
            sources=[conventions[r] for r in attribute['convention_refs']]
            if not any(s.get('kind') in {'alphabetic_index','official_guideline','includes','inclusionTerm'} for s in sources):
                return 'Cited directive does not establish a default or inclusion convention', evidence
            if any(r.startswith('IDX:') and conventions[r]['owner']!=code for r in attribute['convention_refs']):
                return 'Attribute Index convention belongs to another code', evidence
        if attribute['provenance']=='explicit_in_note' and (
            not attribute['evidence_refs'] or not set(attribute['evidence_refs']).issubset(anchors)):
            return 'Explicit attributes must refer to verified source quotations', evidence
    return None,evidence


def validate_verification(content, case, proposals, contexts):
    checks = v1.parse(content,Verification)['checks']
    if set(checks)!=set(proposals):
        raise Failure('coverage_error','Verifier must address exactly the eligible proposals')
    result={}
    for iid,decision in proposals.items():
        review=checks[iid]
        if set(review['new_codes'])!=set(decision['new_codes']):
            raise Failure('coverage_error','Verifier must assess every new code, without inventing codes')
        rejected=None
        if review['status'] not in {'supported','supported_after_relocation'}:
            rejected='Edit unsupported or uncertain after verification'
        elif not review['whole_note_reviewed'] or not review['scope_preserved'] or not review['rules_applicable']:
            rejected='Whole-note, clinical-scope or rule-applicability review is incomplete'
        elif not set(review['convention_refs']).issubset(contexts[iid]['conventions']):
            rejected='Edit cites an unavailable convention'
        elif decision['old_codes'] and review['removal_status']!='justified':
            rejected='Removing the old code was not justified independently'
        elif decision['old_codes'] and review['removal_basis']=='not_requested':
            rejected='Removal requires an explicit clinical or coding basis'
        elif not decision['old_codes'] and review['removal_status']!='not_requested':
            rejected='Addition must not request removal'
        elif not decision['old_codes'] and review['removal_basis']!='not_requested':
            rejected='Addition must not provide a removal basis'
        if decision['old_codes'] and review['removal_basis']=='official_coding_rule':
            refs=review['convention_refs']
            if not refs or all(contexts[iid]['conventions'].get(r,{}).get('kind')=='excludes2' for r in refs):
                rejected=rejected or 'Excludes2 alone cannot justify deleting or replacing a code'
        code_results={}
        for code,check in review['new_codes'].items():
            reason,evidence=_code_gate(code,check,case,contexts[iid])
            code_results[code]={'accepted':reason is None,'rejection_reason':reason,'source_evidence':evidence}
            if reason and rejected is None:
                rejected=reason
        try:
            removal=_resolve(review['removal_evidence'],case)
        except Failure as exc:
            rejected=rejected or str(exc);removal=[]
        # Explicit deletion/replacement support is required; absence of one passage is insufficient.
        if decision['old_codes'] and not removal:
            rejected=rejected or 'Deletion/replacement needs a verified reason-bearing source passage'
        result[iid]={'accepted':rejected is None,'rejection_reason':rejected,
            'code_checks':code_results,'removal_source_evidence':removal,'review':review,
            'relocated':any(e['relocated'] for c in code_results.values() for e in c['source_evidence'])}
    return result


def apply_verified(case, audit, tools, proposal_result, verification):
    """Per-issue transactions: rejecting any new code preserves the entire old set."""
    final=set(case['predicted_codes']);removed=set();added=set();trace=[]
    for issue in audit['issues']:
        iid=issue['issue_id'];decision=proposal_result['decisions'][iid]
        row=deepcopy(proposal_result['structural_checks'][iid])
        row['applied']=False
        if iid not in proposal_result['eligible']:
            trace.append(row);continue
        verdict=verification[iid];old=set(decision['old_codes']);new=set(decision['new_codes'])
        reason=verdict['rejection_reason']
        if not reason and (not old.issubset(final) or old & removed or new & removed or old & added or new & (final-old)):
            reason='Conflicting edits at transactional commit'
        if not reason:
            final.difference_update(old);final.update(new);removed.update(old);added.update(new)
            row['applied']=True
        row.update(rejection_reason=reason,evidence_verification=verdict,
                   verification='candidate_a_source_alignment_and_model_semantic_review_not_clinical_adjudication')
        trace.append(row)
    return sorted(final),trace


def verifier_messages(case, audit, eligible, contexts, system, feedback=''):
    _,text=catalogue(case)
    issues={i['issue_id']:i for i in audit['issues']}
    conventions={rid:{k:rule[k] for k in ('kind','owner','text')}
                 for ctx in contexts.values() for rid,rule in ctx['conventions'].items()}
    # Exclude Controller free-text rationale and self-reported confidence to reduce anchoring.
    # Send the full note and common official rules ONCE, not once per issue.
    payload={'scope':'single evaluated inpatient-cohort note; not the entire admission',
        'note_type':case['notes'][0]['note_type'],'clinical_note_with_evidence_ids':text,
        'official_conventions_by_id':conventions,
        'existing_codes':case['predicted_codes'], 'edits':{
            iid:{'action':d['action'],'old_codes':d['old_codes'],'new_codes':d['new_codes'],
                 'proposed_evidence_refs':d['evidence_refs'],
                 'auditor_clinical_evidence':issues[iid]['evidence'],
                 'official_code_checks':contexts[iid]['code_checks'],
                 'allowed_convention_refs':list(contexts[iid]['conventions'])} for iid,d in eligible.items()}}
    if feedback:payload['validation_feedback']=feedback
    return [{'role':'system','content':system},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}]
