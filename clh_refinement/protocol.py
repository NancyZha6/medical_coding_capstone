"""Constrained audit, routed tools, and conservative, traceable edit application."""
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .data import Failure, catalogue


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Coverage(Strict):
    status: Literal['supported', 'unsupported', 'uncertain']
    evidence_refs: list[str]
    reason: str = Field(min_length=1)


class Issue(Strict):
    issue_id: str = Field(pattern=r'^I[0-9]+$')
    issue_type: Literal['E01', 'E02', 'E03', 'E04', 'E05', 'E06', 'UNCLASSIFIED']
    affected_codes: list[str]
    clinical_concept: str = Field(min_length=1)
    evidence_refs: list[str]
    reason: str = Field(min_length=1)
    recommended_action: Literal['retain', 'reextract_evidence', 'retrieve_codes', 'compare_candidates', 'review']
    certainty: Literal['clear', 'uncertain']


class Audit(Strict):
    coverage: dict[str, Coverage]
    text_review_summary: str = Field(min_length=1)
    issues: list[Issue] = Field(max_length=12)


class Decision(Strict):
    action: Literal['keep', 'add', 'delete', 'replace', 'defer']
    old_codes: list[str]
    new_codes: list[str]
    evidence_refs: list[str]
    rule_refs: list[str]
    certainty: Literal['clear', 'uncertain']
    reason: str = Field(min_length=1)


class Correction(Strict):
    decisions: dict[str, Decision]


def mapped_schema(model, field, keys, value_model):
    schema = model.model_json_schema()
    schema['$defs'].update(value_model.model_json_schema().get('$defs', {}))
    schema['$defs'][value_model.__name__] = value_model.model_json_schema()
    schema['properties'][field] = {'type': 'object',
        'properties': {k: {'$ref': '#/$defs/' + value_model.__name__} for k in keys},
        'required': list(keys), 'additionalProperties': False}
    return schema


def audit_schema(case):
    schema = mapped_schema(Audit, 'coverage', case['predicted_codes'], Coverage)
    refs, _ = catalogue(case)
    for name in ('Coverage', 'Issue'):
        schema['$defs'][name]['properties']['evidence_refs']['items'] = {'type': 'string', 'enum': list(refs)}
    field = schema['$defs']['Issue']['properties']['affected_codes']
    if case['predicted_codes']:
        field['items'] = {'type': 'string', 'enum': case['predicted_codes']}
    else:
        field['maxItems'] = 0
    return schema


def correction_schema(audit, case=None, tools=None):
    schema = mapped_schema(Correction, 'decisions', [i['issue_id'] for i in audit['issues']], Decision)
    if case is not None and tools is not None:
        refs, _ = catalogue(case)
        allowed = {'evidence_refs': list(refs), 'old_codes': case['predicted_codes'],
                   'new_codes': sorted({r['code'] for t in tools.values() for r in t['candidates']}),
                   'rule_refs': sorted({r for t in tools.values() for r in t['official_reference']['rules']})}
        for name, values in allowed.items():
            field = schema['$defs']['Decision']['properties'][name]
            if values:
                field['items'] = {'type': 'string', 'enum': values}
            else:
                field['maxItems'] = 0
    return schema


def parse(content, model):
    try:
        return model.model_validate_json(content).model_dump()
    except (ValidationError, ValueError, TypeError) as exc:
        raise Failure('response_schema', 'Response does not match the constrained schema') from exc


def validate_audit(content, case):
    audit = parse(content, Audit)
    refs, _ = catalogue(case)
    if set(audit['coverage']) != set(case['predicted_codes']):
        raise Failure('coverage_error', 'Every predicted code requires exactly one coverage entry')
    ids = [i['issue_id'] for i in audit['issues']]
    if len(ids) != len(set(ids)):
        raise Failure('coverage_error', 'Audit issue IDs must be unique')
    for entry in list(audit['coverage'].values()) + audit['issues']:
        if len(entry['evidence_refs']) != len(set(entry['evidence_refs'])) or not set(entry['evidence_refs']).issubset(refs):
            raise Failure('evidence_error', 'Evidence references must be unique source-catalogue IDs')
    for issue in audit['issues']:
        if not set(issue['affected_codes']).issubset(case['predicted_codes']):
            raise Failure('coverage_error', 'Affected codes must be existing predictions; missing concepts are separate')
        if issue['issue_type'] == 'E01' and issue['affected_codes']:
            raise Failure('coverage_error', 'Missing-concept issues must not target an existing code for deletion')
    return audit


def routed_tools(case, audit, reference, candidate_limit=8):
    """Route different issues to different tools; bounded to one tool pass each."""
    refs, _ = catalogue(case)
    tools = {}
    for issue in audit['issues']:
        kind, recommendation = issue['issue_type'], issue['recommended_action']
        if recommendation in {'retain', 'review'} or issue['certainty'] == 'uncertain':
            route = 'retain_or_defer'
        elif kind in {'E02', 'E04'}:
            route = 'reextract_evidence'
        elif kind in {'E03', 'E05'}:
            route = 'compare_candidates'
        elif kind == 'E06':
            route = 'retrieve_rules_and_candidates'
        elif kind == 'E01':
            route = 'retrieve_codes'
        else:
            route = recommendation
        candidate_query = issue['clinical_concept']
        candidates = []
        if route in {'retrieve_codes', 'compare_candidates', 'retrieve_rules_and_candidates'}:
            candidates = reference.retrieve(candidate_query, issue['affected_codes'], candidate_limit)
        evidence = {k: refs[k] for k in issue['evidence_refs']}
        if route != 'retain_or_defer':
            # Show adjacent passages as well, to preserve assertion and temporal context.
            for key in list(evidence):
                passage = refs[key]
                for other, value in refs.items():
                    if value['note_id'] == passage['note_id'] and (
                        value['start'] == passage['end'] or value['end'] == passage['start']
                    ):
                        evidence[other] = value
        codes = sorted(set(issue['affected_codes'] + [r['code'] for r in candidates]))
        tools[issue['issue_id']] = {'route': route, 'source_passages': evidence,
            'candidates': candidates, 'official_reference': reference.context(codes)}
    return tools


def apply_correction(content, case, audit, tools, reference):
    correction = parse(content, Correction)
    issues = {i['issue_id']: i for i in audit['issues']}
    if set(correction['decisions']) != set(issues):
        raise Failure('coverage_error', 'Controller must address every audit issue exactly once')
    refs, _ = catalogue(case)
    final = set(case['predicted_codes'])
    removed, added, trace = set(), set(), []
    for iid, issue in issues.items():
        d = correction['decisions'][iid]
        old, new = set(d['old_codes']), set(d['new_codes'])
        allowed_new = {r['code'] for r in tools[iid]['candidates']}
        rules = tools[iid]['official_reference']['rules']
        rejected = None
        if d['action'] in {'keep', 'defer'}:
            if old or new:
                rejected = 'Keep/defer must contain no edits'
        else:
            if d['certainty'] != 'clear' or issue['certainty'] != 'clear' or tools[iid]['route'] == 'retain_or_defer':
                rejected = 'Uncertain or deferred issues cannot change codes'
            elif not d['evidence_refs'] or not set(d['evidence_refs']).issubset(refs):
                rejected = 'Changes require resolvable note evidence'
            elif not old.issubset(issue['affected_codes']) or not old.issubset(final):
                rejected = 'An edit targets a code outside its issue or a previously changed code'
            elif old & removed or new & removed or old & added:
                rejected = 'Conflicting edits in the same round'
            elif not new.issubset(allowed_new) or reference.valid_only(sorted(new)) != sorted(new):
                rejected = 'New codes must be retrieved assignable FY2022 candidates'
            elif new & (final - old):
                rejected = 'A proposed new code is already retained in the final set'
            elif not set(d['rule_refs']).issubset(rules):
                rejected = 'A cited official rule was not provided to the controller'
            elif issue['issue_type'] == 'E06' and not d['rule_refs']:
                rejected = 'Guideline-based changes require a provided official rule'
            elif (d['action'] == 'add' and (old or not new)) or (d['action'] == 'delete' and (not old or new)) or (
                d['action'] == 'replace' and (not old or not new or old & new)
            ):
                rejected = 'Edit shape does not match the declared action'
            elif issue['issue_type'] == 'E01' and d['action'] != 'add':
                rejected = 'A missing-concept issue can only add codes'
            elif d['action'] == 'delete' and issue['issue_type'] not in {'E02', 'E04'}:
                rejected = 'Deletion requires an unsupported/assertion issue; otherwise compare replacements'
            elif d['action'] == 'delete' and issue['issue_type'] == 'E02' and any(
                audit['coverage'][c]['status'] != 'unsupported' for c in old
            ):
                rejected = 'An E02 deletion requires unsupported coverage in the audit'
        if rejected is None and d['action'] not in {'keep', 'defer'}:
            final.difference_update(old)
            final.update(new)
            removed.update(old)
            added.update(new)
        evidence = [refs[r] for r in d['evidence_refs'] if r in refs]
        trace.append({'issue_id': iid, 'issue_type': issue['issue_type'], **d,
                      'applied': rejected is None and d['action'] not in {'keep', 'defer'},
                      'rejection_reason': rejected, 'route': tools[iid]['route'],
                      'supporting_text': evidence,
                      'rule_evidence': reference.rule_provenance([r for r in d['rule_refs'] if r in rules]),
                      'verification': 'model_proposed_edit_with_source_and_validity_checks_not_clinical_adjudication'})
    return sorted(final), trace


def audit_messages(case, reference, system, feedback=''):
    _, text = catalogue(case)
    context = reference.context(case['predicted_codes'])
    checks = [{k: row[k] for k in ('original_code', 'status', 'description')} for row in context.pop('code_checks')]
    user = {'scope': 'one baseline-evaluated note; unordered code set',
            'clinical_note_with_evidence_ids': text,
            'predicted_codes_and_descriptions': checks, 'official_reference': context}
    if feedback:
        user['validation_feedback'] = feedback
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': json.dumps(user, ensure_ascii=False)}]


def controller_messages(case, audit, tools, system, feedback=''):
    _, text = catalogue(case)
    rules, compact_tools = {}, {}
    for iid, tool in tools.items():
        rules.update(tool['official_reference']['rules'])
        compact_tools[iid] = {'route': tool['route'], 'evidence_refs_to_reinspect': list(tool['source_passages']),
                              'candidates': tool['candidates'],
                              'rule_refs': list(tool['official_reference']['rules'])}
    # Keep the complete source note and each rule text exactly once. Do not
    # repeat passages and general guidelines for every issue (a previous cause
    # of context overflow in the gold-informed experiment).
    user = {'clinical_note_with_evidence_ids': text, 'predicted_codes': case['predicted_codes'],
            'audit': audit, 'routed_tools': compact_tools, 'official_rules_by_id': rules,
            'reference_limits': 'Scoped FY2022 retrieval, not exhaustive; absence is not proof of no rule.',
            'round_limit': 1}
    if feedback:
        user['validation_feedback'] = feedback
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': json.dumps(user, ensure_ascii=False)}]
