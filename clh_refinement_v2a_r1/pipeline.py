"""Structured audit -> unchanged retrieval -> proposals -> evidence gate -> commit."""
from clh_refinement.protocol import audit_messages, controller_messages, correction_schema, routed_tools
from .schema import audit_schema, verification_schema
from .protocol import validate_audit, validate_proposals, verifier_messages, validate_verification, apply_verified, routing_audit
from .reference import canonical_codes


def runtime_case(case, reference):
    return {**case,'predicted_codes':canonical_codes(reference.valid_only(case['predicted_codes']),reference.bank)}


def refine(case, reference, client, prompts, settings):
    baseline=case['predicted_codes'];work=runtime_case(case,reference)
    result={'status':'ok','baseline_codes':baseline,'validity_codes':work['predicted_codes'],
            'final_codes':work['predicted_codes'],'audit':None,'tools':{},'proposals':None,
            'evidence_verification':{},'changes':[], 'verifier_invoked':False,'routing_decisions':{}}
    result['changes']=[{'issue_type':'E07','action':'delete','old_codes':[c],'new_codes':[],
                       'applied':True,'reason':'Pinned FY2022 complete-code policy','code_check':reference.checks([c])[0]}
                      for c in baseline if c not in reference.valid_only([c])]
    audit=client.call(case['aid'],'audit',
        lambda feedback:audit_messages(work,reference,prompts['auditor'],feedback),audit_schema(work),
        lambda content:validate_audit(content,work))
    result['audit']=audit
    if not audit['issues']:return result
    audit,dispatch=routing_audit(audit,work);result['routing_decisions']=dispatch
    result['routing_audit']=audit
    tools=routed_tools(work,audit,reference,settings['candidate_limit']);result['tools']=tools
    if all(t['route']=='retain_or_defer' for t in tools.values()):
        result['changes'] += [{'issue_id':i['issue_id'],'issue_type':i['issue_type'],'action':'defer',
                               'applied':False,'reason':dispatch[i['issue_id']]['dispatch_reason']} for i in audit['issues']]
        return result
    proposals=client.call(case['aid'],'controller',
        lambda feedback:controller_messages(work,audit,tools,prompts['controller'],feedback),
        correction_schema(audit,work,tools),lambda content:validate_proposals(content,work,audit,tools,reference))
    result['proposals']=proposals
    eligible=proposals['eligible']
    if not eligible:
        result['changes']+=list(proposals['structural_checks'].values());return result
    contexts={iid:reference.verification_context(d['old_codes']+d['new_codes']) for iid,d in eligible.items()}
    result['verifier_invoked']=True
    verified=client.call(case['aid'],'verifier',
        lambda feedback:verifier_messages(work,audit,eligible,contexts,prompts['verifier'],feedback),
        verification_schema(eligible,work),lambda content:validate_verification(content,work,eligible,contexts))
    result['evidence_verification']=verified
    final,trace=apply_verified(work,audit,tools,proposals,verified)
    result['final_codes']=final;result['changes']+=trace
    return result
