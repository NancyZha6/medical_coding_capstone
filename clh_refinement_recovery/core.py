"""Validate frozen inputs, repair duplicate IDs, and retain code identity."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from clh_refinement import METHOD as BASE_METHOD
from clh_refinement.data import Failure, atomic_json, code_list, digest, prediction_projection
from clh_refinement.protocol import audit_schema, validate_audit
from clh_refinement.run import ROOT as BASE_ROOT, load_record, make_config, runtime_case
from gold_error_analysis.icd2022 import normalize
from gold_error_analysis.report import choice_content


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_base(base, reference):
    config = json.loads((base/'config.json').read_text())
    if config.get('method') != BASE_METHOD or config['settings']['mode'] != 'controlled':
        raise Failure('base_configuration', 'Expected the frozen controlled CLH refinement v1 run')
    cases = json.loads((base/'runtime_cases.json').read_text())
    if set(cases) != set(config['aids']) or any(digest(c) != config['input_hashes'][a] for a,c in cases.items()):
        raise Failure('invalid_checkpoint', 'Frozen runtime cases changed')
    prompts = {name: (BASE_ROOT/'prompts'/f'{name}.txt').read_text() for name in ('auditor','controller')}
    if make_config(config['settings'], cases, config['cohort'], reference, prompts) != config:
        raise Failure('base_configuration', 'Frozen v1 code, prompts, or reference changed; restore the original package')
    projected = prediction_projection(config['settings']['predictions'])
    if any(projected.get(a) != case['predicted_codes'] for a,case in cases.items()):
        raise Failure('base_configuration', 'Original baseline predictions changed')
    records = {}
    for a,case in cases.items():
        path = base/'records'/f'{a}.json'
        if not path.exists():
            raise Failure('base_configuration', 'A base record is missing; this recovery expects a completed pass')
        records[a] = load_record(path, digest(config), digest(case))
    fingerprints = {'config_hash': digest(config), 'runtime_cases_sha256': sha(base/'runtime_cases.json'),
                    'records': {a: sha(base/'records'/f'{a}.json') for a in records},
                    'attempts': {p.name: sha(p) for p in sorted((base/'attempts').glob('*.json'))}}
    failed = [a for a in cases if records[a]['status'] != 'ok']
    return config, cases, records, prompts, fingerprints, failed


def deduplicate_audit(content, case):
    """Remove only repeated IDs within evidence arrays, then run the full v1 validator.

    Never drop unknown IDs, add evidence, edit reasons/categories, or accept
    truncated/invalid JSON. The caller keeps the original response unchanged.
    """
    try:
        wire = json.loads(content)
    except (ValueError, TypeError) as exc:
        raise Failure('response_schema', 'Audit is not complete JSON') from exc
    if not isinstance(wire, dict) or not isinstance(wire.get('coverage'), dict) or not isinstance(wire.get('issues'), list):
        raise Failure('response_schema', 'Audit has unexpected structure')
    repaired, patches = deepcopy(wire), []
    entries = [(f'coverage/{key}/evidence_refs', value) for key,value in repaired['coverage'].items()]
    entries += [(f'issues/{index}/evidence_refs', value) for index,value in enumerate(repaired['issues'])]
    for location,entry in entries:
        if not isinstance(entry, dict):
            continue
        values = entry.get('evidence_refs')
        if not isinstance(values, list) or any(not isinstance(x,str) for x in values):
            continue
        unique = list(dict.fromkeys(values))
        if values != unique:
            patches.append({'path': location, 'before': values, 'after': unique})
            entry['evidence_refs'] = unique
    audit = validate_audit(json.dumps(repaired, ensure_ascii=False), case)
    return audit, patches


def offline_audit(base, aid, work):
    config_hash = digest(json.loads((base/'config.json').read_text()))
    attempts = [json.loads(p.read_text()) for p in (base/'attempts').glob(f'{aid}_audit_*.json')]
    for attempt in sorted(attempts, key=lambda a: a.get('started_utc','')):
        if (attempt['status'] != 'evidence_error' or attempt.get('config_hash') != config_hash
                or attempt.get('schema_hash') != digest(audit_schema(work))):
            continue
        try:
            content = choice_content(attempt['raw_response'])
            audit, patches = deduplicate_audit(content, work)
        except (Failure, KeyError, TypeError):
            continue
        if patches:
            source = base/'attempts'/f"{attempt['attempt_id']}.json"
            return {'audit': audit, 'patches': patches, 'source_attempt': str(source),
                    'source_attempt_sha256': sha(source), 'original_content_sha256': digest(content),
                    'verification': 'Unchanged v1 audit validator passed after evidence-ID deduplication only',
                    'new_api_tokens': 0, 'original_usage_already_in_base': attempt.get('usage')}
    return None


def canonical_code(code, bank):
    """Format-only normalization of known FY2022 identities, including headers."""
    key = normalize(code)
    if key not in bank['codes']:
        return code  # Never erase/replace an unknown prediction to improve metrics.
    return key[:3] + ('.'+key[3:] if len(key)>3 else '')


def canonical_codes(values, bank):
    return sorted({canonical_code(c,bank) for c in code_list(values)})


def build_view(root, base_config, cases, original, recovered, resources, reference):
    """Separate posthoc view. Source records and their original strings are untouched."""
    signature = digest({'base_config':digest(base_config),'cases':digest(cases),
                        'original_records':{a:r['record_hash'] for a,r in original.items()},
                        'recovered_records':{a:r['record_hash'] for a,r in recovered.items()},
                        'resources':resources,'gold_source_sha256':sha(base_config['settings']['predictions'])})
    if root.exists():
        manifest_path=root/'view_manifest.json'
        if not manifest_path.exists():
            raise Failure('view_exists','Incomplete view directory exists; use a fresh --view-name')
        manifest=json.loads(manifest_path.read_text())
        if manifest['signature']!=signature or any(sha(root/name)!=checksum for name,checksum in manifest['files'].items()):
            raise Failure('view_exists','View inputs or files changed; use a fresh --view-name')
        return root
    root.mkdir(parents=True)
    source_predictions = json.loads(Path(base_config['settings']['predictions']).read_text())
    canonical_baseline = [{'aid': str(row['aid']),
                           'output': canonical_codes(row['output'],reference.bank),
                           'targets': canonical_codes(row['targets'],reference.bank)} for row in source_predictions]
    canonical_path = root/'evaluation_inputs'/'canonical_baseline_predictions.json'
    atomic_json(canonical_path, canonical_baseline)
    normalized_cases = {a: {**case, 'predicted_codes': canonical_codes(case['predicted_codes'],reference.bank)} for a,case in cases.items()}
    config = {'method': 'clh_refinement_combined_format_only_evaluation_view_v1',
              'purpose': 'Posthoc evaluation view only; never use for model inference/resume',
              'settings': {**base_config['settings'], 'predictions': str(canonical_path.resolve())},
              'cohort': base_config['cohort'], 'aids': list(cases),
              'input_hashes': {a: digest(c) for a,c in normalized_cases.items()},
              'base_config_hash': digest(base_config), 'official_reference': reference.manifest,
              'formatting_policy': 'Known FY2022 code identities formatted with decimal after position 3; same rule for all predictions and gold. Unknown codes retained.'}
    atomic_json(root/'config.json', config)
    atomic_json(root/'runtime_cases.json', normalized_cases)
    mappings, statuses = [], []
    for a in cases:
        source = recovered.get(a) if recovered.get(a,{}).get('status') == 'ok' else original[a]
        result = deepcopy(source)
        for field in ('baseline_codes','validity_codes','final_codes'):
            raw = result[field]
            result['raw_'+field] = raw
            result[field] = canonical_codes(raw,reference.bank)
            mappings.extend({'aid':a,'field':field,'original_code':c,'canonical_code':canonical_code(c,reference.bank)}
                            for c in raw if canonical_code(c,reference.bank) != c)
        result.update(config_hash=digest(config), input_hash=digest(normalized_cases[a]),
                      provenance={'source':'targeted_recovery' if source is recovered.get(a) else 'original_v1_record',
                                  'source_record_hash':source['record_hash'],
                                  'original_audit_tools_and_trace_preserved':True,
                                  'only_output_code_formatting_normalized':True})
        result.pop('record_hash',None)
        result['record_hash'] = digest(result)
        atomic_json(root/'records'/f'{a}.json',result)
        statuses.append(result['status'])
    atomic_json(root/'formatting_changes.json',mappings)
    atomic_json(root/'summary.json', {**resources, 'method': config['method'],
                'completed_notes':sum(s=='ok' for s in statuses), 'failed_or_incomplete':sum(s!='ok' for s in statuses),
                'formatting_changes':len(mappings), 'view_is_not_a_new_model_run':True,
                'gold_used_only_for_posthoc_evaluation':True})
    atomic_json(root/'view_manifest.json',{'signature':signature,
                'files':{str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*.json'))}})
    return root
