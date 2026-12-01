"""Frozen-audit top24 and independent, evidence-first add-only discovery."""
from copy import deepcopy
import json
from typing import Literal

from pydantic import Field
from clh_refinement.data import Failure,catalogue,digest
from clh_refinement.protocol import (Strict,mapped_schema,routed_tools,controller_messages,
    correction_schema,apply_correction)
from .encoding import compact_messages


class Concept(Strict):
    concept_id: str = Field(pattern=r'^C[0-9]+$')
    label: str = Field(min_length=1,max_length=200)
    evidence_refs: list[str] = Field(min_length=1,max_length=4)
    claim_state: Literal['affirmed_current','affirmed_ongoing_chronic','affirmed_history_status',
                         'inpatient_discharge_possible','negated','uncertain']
    experiencer: Literal['patient','family','other','unknown']
    reason: str = Field(min_length=1,max_length=300)


class Discovery(Strict):
    concepts: list[Concept] = Field(max_length=24)
    scan_summary: str = Field(min_length=1,max_length=500)


class Coverage(Strict):
    disposition: Literal['covered','uncovered','defer']
    covered_codes: list[str]
    reason: str = Field(min_length=1,max_length=300)


class Triage(Strict):
    coverage: dict[str,Coverage]
    priority_ids: list[str] = Field(max_length=8)


ELIGIBLE={'affirmed_current','affirmed_ongoing_chronic','affirmed_history_status',
          'inpatient_discharge_possible'}


def discovery_schema(case):
    schema=Discovery.model_json_schema();refs,_=catalogue(case)
    schema['$defs']['Concept']['properties']['evidence_refs']['items']={'type':'string','enum':list(refs)}
    return schema


def validate_discovery(content,case):
    try:result=Discovery.model_validate_json(content).model_dump()
    except ValueError as exc:raise Failure('response_schema','Invalid discovery JSON') from exc
    refs,_=catalogue(case);ids=set();labels=set()
    for c in result['concepts']:
        label=' '.join(c['label'].casefold().split())
        if c['concept_id'] in ids or label in labels:
            raise Failure('discovery_duplicates','Concept IDs and normalized labels must be unique')
        ids.add(c['concept_id']);labels.add(label)
        if len(set(c['evidence_refs']))!=len(c['evidence_refs']) or not set(c['evidence_refs'])<=set(refs):
            raise Failure('evidence_error','Discovery must cite unique existing source IDs')
        if c['claim_state']=='inpatient_discharge_possible' and not any('discharge' in n['note_type'].casefold() for n in case['notes']):
            raise Failure('claim_state','Discharge uncertainty requires a discharge note')
    return result


def discovery_messages(case,prompt,feedback=''):
    _,text=catalogue(case)
    payload={'clinical_note_with_evidence_ids':text,'scope':'one evaluated note'}
    if feedback:payload['validation_feedback']=feedback
    return [{'role':'system','content':prompt},{'role':'user','content':json.dumps(payload)}]


def triage_schema(concepts,codes):
    ids=[c['concept_id'] for c in concepts]
    schema=mapped_schema(Triage,'coverage',ids,Coverage)
    schema['properties']['priority_ids']['items']={'type':'string','enum':ids}
    field=schema['$defs']['Coverage']['properties']['covered_codes']
    if codes:field['items']={'type':'string','enum':codes}
    else:field['maxItems']=0
    return schema


def validate_triage(content,concepts,codes):
    try:row=Triage.model_validate_json(content).model_dump()
    except ValueError as exc:raise Failure('response_schema','Invalid coverage triage JSON') from exc
    lookup={c['concept_id']:c for c in concepts};selected=row['priority_ids']
    if set(row['coverage'])!=set(lookup) or len(selected)!=len(set(selected)) or not set(selected)<=set(lookup):
        raise Failure('coverage_error','Triage requires every concept exactly once and unique priorities')
    for cid,c in row['coverage'].items():
        if not set(c['covered_codes'])<=set(codes):raise Failure('coverage_error','Coverage cites an absent B1 code')
        if (c['disposition']=='covered')!=bool(c['covered_codes']):
            raise Failure('coverage_error','Only covered concepts require existing codes')
        if cid in selected and (c['disposition']!='uncovered' or lookup[cid]['claim_state'] not in ELIGIBLE
                               or lookup[cid]['experiencer']!='patient'):
            raise Failure('claim_state','Priorities require an eligible uncovered patient concept')
    return row


def controller(case,audit,tools,reference,client,prompt,stage,add_only=False):
    schema=correction_schema(audit,case,tools)
    if add_only:
        schema['$defs']['Decision']['properties']['action']['enum']=['keep','add','defer']
        schema['$defs']['Decision']['properties']['old_codes']['maxItems']=0
    def validate(content):
        decisions=json.loads(content)['decisions']
        if add_only:
            for iid,d in decisions.items():
                if d['action'] not in {'keep','add','defer'} or d['old_codes']:
                    raise Failure('add_only','Discovery cannot delete or replace B1 codes')
                issue=next(i for i in audit['issues'] if i['issue_id']==iid)
                if d['action']=='add' and not set(d['evidence_refs'])&set(issue['evidence_refs']):
                    raise Failure('evidence_error','An addition must cite its discovered concept evidence')
        final,changes=apply_correction(content,case,audit,tools,reference)
        if add_only and not set(case['predicted_codes'])<=set(final):
            raise Failure('add_only','An existing B1 code was removed')
        return {'final_codes':final,'changes':changes,'decisions':decisions}
    def messages(feedback):
        result=controller_messages(case,audit,tools,prompt,feedback)
        return compact_messages(result) if stage=='controller' else result
    return client.call(case['aid'],stage,messages,schema,validate)


def retrieval_arm(case,upstream,reference,client,prompt,limit):
    audit=deepcopy(upstream['audit'])
    work={**case,'predicted_codes':reference.valid_only(case['predicted_codes'])}
    tools,effective_limit,budget_plan=budgeted_retrieval(work,audit,reference,client,prompt,limit,
        adaptive=(limit==24))
    if limit==8 and digest(tools)!=digest(upstream['tools']):
        raise Failure('control_mismatch','Matched top8 tools differ from frozen B1')
    result={'status':'ok','audit':audit,'tools':tools,'decision_reused':False,
            'baseline_codes':case['predicted_codes'],'validity_codes':work['predicted_codes'],
            'candidate_limit':effective_limit,'requested_candidate_limit':limit,'retrieval_budget_plan':budget_plan,
            'request_encoding':'lossless_compact_json_v2'}
    validity_changes=[c for c in upstream['changes'] if not c.get('issue_id')]
    if not audit['issues'] or all(t['route']=='retain_or_defer' for t in tools.values()):
        return {**result,'final_codes':work['predicted_codes'],'changes':validity_changes,'decisions':{}}
    response=controller(work,audit,tools,reference,client,prompt,'controller')
    return {**result,**response,'changes':validity_changes+response['changes']}


def c24(case,upstream,reference,client,prompt):
    return retrieval_arm(case,upstream,reference,client,prompt,24)


def c08(case,upstream,reference,client,prompt):
    return retrieval_arm(case,upstream,reference,client,prompt,8)


def budgeted_retrieval(case,audit,reference,client,prompt,requested_limit,adaptive=False):
    """Choose the deepest deterministic candidate pool that meets the frozen token reserve."""
    depths=[requested_limit]
    if adaptive:
        depths=[depth for depth in (24,20,16,12,8) if depth<=requested_limit]
    required=client.settings['initial_output_tokens']+256
    last=None;trace=[]
    for depth in depths:
        tools=routed_tools(case,audit,reference,depth)
        messages=compact_messages(controller_messages(case,audit,tools,prompt))
        try:plan=client.plan(messages,client.settings['initial_output_tokens'])
        except Failure as exc:
            if exc.kind!='context_overflow' or not adaptive:raise
            trace.append({'depth':depth,'status':'context_overflow'})
            last=(depth,'context_overflow')
            continue
        remaining=plan['actual_server_context']-plan['prompt_tokens_preflight']-64
        last=(depth,plan,remaining)
        if remaining>=required:
            return tools,depth,{**plan,'candidate_depth_trace':trace+[{'depth':depth,'status':'selected'}]}
        trace.append({'depth':depth,'status':'insufficient_initial_output_reserve','remaining':remaining})
    raise Failure('context_overflow',
        f'No candidate depth fits the frozen reserve; requested={requested_limit}, '
        f'tried={depths}, last_plan={last}')


def cov8(case,upstream,reference,client,prompts):
    original=list(upstream['final_codes']);work={**case,'predicted_codes':original}
    discovery=client.call(case['aid'],'discovery',
        lambda f:discovery_messages(case,prompts['discovery'],f),discovery_schema(case),
        lambda content:validate_discovery(content,case))
    concepts=discovery['concepts'];result={'status':'ok','discovery':discovery,'final_codes':original,
        'changes':[],'batches':[],'upstream_B1_record_hash':upstream['record_hash']}
    if not concepts:return {**result,'triage':{'coverage':{},'priority_ids':[]},'capped_concept_ids':[]}
    def messages(feedback):
        _,text=catalogue(case)
        payload={'clinical_note_with_evidence_ids':text,'discovered_concepts':concepts,
                 'existing_codes':reference.checks(original)}
        if feedback:payload['validation_feedback']=feedback
        return [{'role':'system','content':prompts['triage']},{'role':'user','content':json.dumps(payload)}]
    triage=client.call(case['aid'],'triage',messages,triage_schema(concepts,original),
        lambda content:validate_triage(content,concepts,original))
    result['triage']=triage
    result['capped_concept_ids']=[cid for cid,c in triage['coverage'].items()
        if c['disposition']=='uncovered' and cid not in triage['priority_ids']]
    lookup={c['concept_id']:c for c in concepts}
    for offset in range(0,len(triage['priority_ids']),4):
        selected=[lookup[cid] for cid in triage['priority_ids'][offset:offset+4]]
        issues=[dict(issue_id='I'+c['concept_id'][1:],issue_type='E01',affected_codes=[],
            clinical_concept=c['label'],evidence_refs=c['evidence_refs'],reason=c['reason'],
            recommended_action='retrieve_codes',certainty='clear') for c in selected]
        work={**work,'predicted_codes':result['final_codes']}
        audit={'coverage':{c:dict(status='uncertain',evidence_refs=[],reason='Frozen B1 code retained; not re-audited')
                           for c in work['predicted_codes']},'text_review_summary':'Independent discovery, add-only pass','issues':issues}
        tools=routed_tools(work,audit,reference,8)
        response=controller(work,audit,tools,reference,client,prompts['addition'],f'addition_{offset//4}',True)
        result['batches'].append({'audit':audit,'tools':tools,**response})
        result['final_codes']=response['final_codes'];result['changes']+=response['changes']
    if not set(original)<=set(result['final_codes']):raise Failure('add_only','Frozen B1 codes changed')
    return result
