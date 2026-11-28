"""B1 Controller output is the exact upstream input of B2, with no re-generation."""
import json

from clh_refinement.data import Failure, digest
from clh_refinement.protocol import routed_tools, controller_messages, correction_schema, apply_correction
from clh_refinement.client import ModelClient as V1Client
from . import evidence
from .retrieval import expand, words


class Client(V1Client):
    def call(self, aid, stage, make_messages, schema, validator):
        cache=self.output/'stages'/f'{aid}_{stage}.json'
        previous=list((self.output/'attempts').glob(f'{aid}_{stage}_*.json')) if not cache.exists() else []
        if any(json.loads(p.read_text()).get('status')=='ok' for p in previous):
            raise Failure('invalid_checkpoint','A validated response lacks its stage pointer; inspect it without re-generating')
        if stage=='evidence':
            if previous:
                raise Failure('evidence_attempt_exhausted','One evidence request per note; inspect recorded failure')
        old=self.settings
        if stage=='evidence':self.settings={**old,'initial_output_tokens':16384,'max_output_tokens':16384,'max_attempts':1}
        elif previous:
            remaining=old['max_attempts']-len(previous)
            if remaining<=0:raise Failure('attempts_exhausted','Recorded Controller attempts exhausted; inspect before recovery')
            self.settings={**old,'max_attempts':remaining}
        try:return super().call(aid,stage,make_messages,schema,validator)
        finally:self.settings=old


def b1(case, audit, reference, client, prompt):
    work={**case,'predicted_codes':reference.valid_only(case['predicted_codes'])}
    result={'status':'ok','baseline_codes':case['predicted_codes'],'validity_codes':work['predicted_codes'],
        'final_codes':work['predicted_codes'],'audit':audit,'tools':{},'decisions':{},'changes':[],
        'audit_reused':True}
    result['changes']=[{'issue_type':'E07','action':'delete','old_codes':[c],'new_codes':[],
        'applied':True,'reason':'Pinned FY2022 complete-code policy'} for c in case['predicted_codes'] if c not in work['predicted_codes']]
    if not audit['issues']:return result
    tools=routed_tools(work,audit,reference,8);result['tools']=tools
    result['retrieval_queries']={i['issue_id']:{'original':i['clinical_concept'],'expanded':expand(i['clinical_concept']),
        'tokens':sorted(words(i['clinical_concept'])),'candidate_limit':8} for i in audit['issues']}
    if all(t['route']=='retain_or_defer' for t in tools.values()):return result
    def validate(content):
        final,trace=apply_correction(content,work,audit,tools,reference)
        return {'final_codes':final,'changes':trace,'decisions':json.loads(content)['decisions']}
    decision=client.call(case['aid'],'controller',lambda feedback:controller_messages(work,audit,tools,prompt,feedback),
        correction_schema(audit,work,tools),validate)
    result['final_codes']=decision['final_codes'];result['decisions']=decision['decisions']
    result['changes']+=decision['changes']
    return result


def b2(case, upstream, reference, client):
    result={**upstream,'changes':list(upstream['changes']), 'upstream_b1_record_hash':upstream['record_hash'],
            'b2_checks':{},'evidence_requested':False}
    applied={c['issue_id'] for c in upstream['changes'] if c.get('issue_id') and c.get('applied')}
    if not applied:return result
    edits={iid:d for iid,d in upstream['decisions'].items() if iid in applied}
    work={**case,'predicted_codes':upstream['validity_codes']}
    units,contexts,schema=evidence.context_and_schema(work,edits,reference)
    checks=client.call(case['aid'],'evidence',lambda _:evidence.messages(work,edits,units,contexts),schema,
        lambda content:evidence.validate(content,edits,units,contexts,schema))
    final,trace=evidence.commit(work,upstream['audit'],upstream['tools'],upstream['decisions'],checks,reference)
    result.update(final_codes=final,b2_checks=checks,evidence_requested=True,
        changes=[c for c in upstream['changes'] if not c.get('issue_id')]+trace,
        b1_decisions_hash=digest(upstream['decisions']))
    return result
