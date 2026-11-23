"""Bounded vLLM calls with token preflight, immutable attempts, and stage resume."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid

import httpx

from gold_error_analysis.report import choice_content, recorded_usage
from .data import Failure, atomic_json, digest


def now():
    return datetime.now(timezone.utc).isoformat()


class ModelClient:
    def __init__(self, output, settings, config_hash, client=None):
        self.output, self.settings, self.config_hash = Path(output), settings, config_hash
        self.client = client or httpx.Client(timeout=httpx.Timeout(settings['timeout'], connect=10))
        self.context = None

    def close(self):
        self.client.close()

    def connect(self):
        response = self.client.get(self.settings['base_url'] + '/models', timeout=15)
        response.raise_for_status()
        card = next((c for c in response.json()['data'] if c['id'] == self.settings['model']), None)
        if card is None or card.get('root') != self.settings['expected_model_root']:
            raise Failure('model_error', 'Server model/root does not match the frozen configuration')
        self.context = card.get('max_model_len')
        if type(self.context) is not int or self.context < self.settings['minimum_server_context']:
            raise Failure('context_configuration', 'Server context is below the configured minimum')
        atomic_json(self.output / 'server_model.json', card)

    def plan(self, messages, desired):
        if self.context is None:
            self.connect()
        response = self.client.post(self.settings['base_url'].removesuffix('/v1') + '/tokenize', json={
            'model': self.settings['model'], 'messages': messages, 'add_generation_prompt': True,
            'chat_template_kwargs': {'enable_thinking': False}}, timeout=60)
        response.raise_for_status()
        count = response.json().get('count')
        if type(count) is not int or count < 1:
            raise Failure('tokenization_error', 'No valid token count returned')
        available = self.context - count - 64
        if available < self.settings['min_output_tokens']:
            raise Failure('context_overflow', 'Complete prompt does not fit; no note text was truncated')
        return {'prompt_tokens_preflight': count, 'actual_server_context': self.context,
                'max_tokens': min(desired, available, self.settings['max_output_tokens'])}

    def call(self, aid, stage, make_messages, schema, validator):
        cache = self.output / 'stages' / f'{aid}_{stage}.json'
        if cache.exists():
            saved = json.loads(cache.read_text())
            attempt = json.loads((self.output / 'attempts' / f"{saved['attempt_id']}.json").read_text())
            if (saved['config_hash'] != self.config_hash or attempt['config_hash'] != self.config_hash
                    or attempt['aid'] != aid or attempt['stage'] != stage or attempt['status'] != 'ok'
                    or attempt['schema_hash'] != digest(schema) or saved['attempt_hash'] != digest(attempt)):
                raise Failure('invalid_checkpoint', 'Saved stage fingerprint mismatch')
            return validator(choice_content(attempt['raw_response']))
        # An interrupted/read-timeout request may still be executing. Require inspection.
        for p in (self.output / 'attempts').glob(f'{aid}_{stage}_*.json'):
            prior = json.loads(p.read_text())
            if prior['aid'] == aid and prior['stage'] == stage and prior['status'] in {'in_flight', 'transport_error'}:
                raise Failure('ambiguous_request', 'An unconfirmed request exists; inspect it before using a new output directory')
        desired, feedback = self.settings['initial_output_tokens'], ''
        for retry in range(self.settings['max_attempts']):
            messages = make_messages(feedback)
            plan = self.plan(messages, desired)
            attempt_id = f'{aid}_{stage}_{uuid.uuid4().hex}'
            path = self.output / 'attempts' / f'{attempt_id}.json'
            row = {'attempt_id': attempt_id, 'aid': aid, 'stage': stage, 'config_hash': self.config_hash,
                   'schema_hash': digest(schema), 'messages_hash': digest(messages), 'retry_index': retry,
                   'started_utc': now(), 'status': 'in_flight', 'usage': None,
                   'inference_sent': True, **plan}
            atomic_json(path, row)
            started = time.monotonic()
            fatal = None
            result = None
            try:
                response = self.client.post(self.settings['base_url'] + '/chat/completions', json={
                    'model': self.settings['model'], 'messages': messages,
                    'temperature': 0, 'top_p': 1, 'seed': 1, 'max_tokens': plan['max_tokens'],
                    'stream': False, 'chat_template_kwargs': {'enable_thinking': False},
                    'structured_outputs': {'json': schema}})
                row.update(http_status=response.status_code, raw_http_response=response.text)
                response.raise_for_status()
                raw = response.json()
                row.update(raw_response=raw, usage=raw.get('usage'))
                result = validator(choice_content(raw))
                row['status'] = 'ok'
            except Failure as exc:
                row.update(status=exc.kind, error=str(exc))
                feedback = str(exc)
                if exc.kind == 'thinking_enabled':
                    fatal = exc
                if exc.kind == 'truncated':
                    desired = min(self.settings['max_output_tokens'], plan['max_tokens'] * 2)
                    if desired <= plan['max_tokens']:
                        fatal = exc
            except httpx.HTTPError as exc:
                row.update(status='http_error' if isinstance(exc, httpx.HTTPStatusError) else 'transport_error',
                           error=type(exc).__name__)
                # Never automatically duplicate an ambiguous server-side generation.
                fatal = Failure(row['status'], 'Inspect server and saved attempt before resuming')
            except (ValueError, KeyError, TypeError) as exc:
                row.update(status='response_schema', error=type(exc).__name__)
                feedback = 'Malformed API response or JSON'
            finally:
                row.update(finished_utc=now(), elapsed_seconds=time.monotonic() - started)
                atomic_json(path, row)
            if row['status'] == 'ok':
                atomic_json(cache, {'attempt_id': attempt_id, 'attempt_hash': digest(row), 'config_hash': self.config_hash})
                return result
            if fatal:
                raise fatal
        raise Failure('attempts_exhausted', f'{stage} did not pass validation; successful earlier stages remain saved')


def usage_summary(output):
    totals = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
    missing, unfinished, attempts, by_stage = 0, 0, 0, {}
    for path in sorted((Path(output) / 'attempts').glob('*.json')):
        row = json.loads(path.read_text())
        if not row.get('inference_sent'):
            continue
        attempts += 1
        usage = recorded_usage(row.get('usage'))
        unfinished += row['status'] == 'in_flight'
        if usage is None:
            missing += 1
            continue
        stage = by_stage.setdefault(row['stage'], {k: 0 for k in totals})
        for key in totals:
            totals[key] += usage[key]
            stage[key] += usage[key]
    return {'recorded_api_tokens_all_attempts': totals, 'tokens_by_stage': by_stage,
            'sent_attempts': attempts, 'sent_attempts_without_usage': missing,
            'unfinished_requests': unfinished, 'accounting_complete': missing == 0 and unfinished == 0,
            'scope': 'This refinement run only, including recorded failed attempts; excludes original CLH and gold-error analysis.'}
