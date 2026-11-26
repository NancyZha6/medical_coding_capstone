"""Reuse V1 accounting; enforce a single verifier generation across resumes."""
import json
from clh_refinement.client import ModelClient as V1Client, now, usage_summary
from clh_refinement.data import Failure


class ModelClient(V1Client):
    def call(self, aid, stage, make_messages, schema, validator):
        if stage!='verifier':
            if stage!='controller':
                return super().call(aid,stage,make_messages,schema,validator)
            old=self.settings
            self.settings={**old,'max_attempts':3,'max_output_tokens':old['controller_output_tokens']}
            try:return super().call(aid,stage,make_messages,schema,validator)
            finally:self.settings=old
        if not (self.output/'stages'/f'{aid}_{stage}.json').exists():
            prior=[json.loads(p.read_text()) for p in (self.output/'attempts').glob(f'{aid}_{stage}_*.json')]
            if prior:
                kind='ambiguous_request' if any(r['status'] in {'in_flight','transport_error'} for r in prior) else 'verifier_attempt_exhausted'
                raise Failure(kind,'This experiment permits one verifier request per note; inspect the saved attempt')
        old=self.settings
        self.settings={**old,'max_attempts':1,'initial_output_tokens':old['verifier_output_tokens'],
                       'max_output_tokens':old['verifier_output_tokens']}
        try:return super().call(aid,stage,make_messages,schema,validator)
        finally:self.settings=old
