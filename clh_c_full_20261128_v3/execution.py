"""Uniform full-development policy, without gold or case-specific code rules."""
from clh_refinement.data import Failure
import json
from .pipeline import c08,c24,cov8
from .recovery import Adapter,recover_note


def execute(arm,case,upstream,reference,client,prompts,config):
    if arm in {'C08','C24'}:
        return (c08 if arm=='C08' else c24)(case,upstream,reference,client,prompts['controller'])
    try:return cov8(case,upstream,reference,client,prompts)
    except Failure as exc:
        if exc.kind not in {'attempts_exhausted','truncated'}:raise
        attempts=[json.loads(p.read_text()) for p in (client.output/'attempts').glob(case['aid']+'_*')]
        if exc.kind=='attempts_exhausted':
            discovery=[r for r in attempts if r.get('stage')=='discovery']
            if (client.output/'stages'/f'{case["aid"]}_discovery.json').exists() or not discovery or any(r.get('status')!='discovery_duplicates' for r in discovery):raise
        elif not any(r.get('stage','').startswith('addition_') and r.get('status')=='truncated'
            and not (client.output/'stages'/f'{case["aid"]}_{r["stage"]}.json').exists() for r in attempts):raise
        provenance=[]
        adapter=Adapter(client,client,config,case,provenance)
        result=recover_note(case,upstream,adapter,reference,prompts)
        result.update(general_recovery_used=True,original_failure_kind=exc.kind,recovery_provenance=provenance)
        return result
