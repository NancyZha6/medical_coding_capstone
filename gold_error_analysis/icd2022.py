"""Offline FY2022 validity checks, scoped rule retrieval and narrow formal checks."""
from functools import lru_cache
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

from .build_icd2022 import RELEASE, SOURCES
from .data import Failure

DEFAULT_REFERENCE_DIR = Path(__file__).parent / 'references/icd2022'
SNAPSHOT_SHA256 = 'eb2eb45af875d7c6f2f4cba7ba651a5c86be9a53dc3bb1c6c84b09e4059889ff'


@lru_cache(maxsize=2)
def load_reference(directory=str(DEFAULT_REFERENCE_DIR)):
    folder = Path(directory)
    try:
        packed = (folder / 'reference.json.gz').read_bytes()
        manifest = json.loads((folder / 'manifest.json').read_text())
    except (OSError, ValueError) as exc:
        raise Failure('reference_version', 'Bundled official FY2022 reference files are missing or unreadable') from exc
    actual = hashlib.sha256(packed).hexdigest()
    if actual != manifest['sha256'] or actual != SNAPSHOT_SHA256 or manifest['release'] != RELEASE:
        raise Failure('reference_version', 'Official FY2022 reference snapshot is missing or changed')
    expected = {name: {'url': url, 'sha256': sha} for name, (url, sha) in SOURCES.items()}
    bank = json.loads(gzip.decompress(packed))
    if bank['sources'] != expected or manifest['sources'] != expected or bank['release'] != RELEASE:
        raise Failure('reference_version', 'Reference provenance does not match the pinned 2022 edition')
    return bank, manifest


def normalize(code):
    """Format-only lookup normalization; never changes baseline FP/FN strings."""
    candidate = code.strip().upper()
    if not re.fullmatch(r'[A-Z][0-9][A-Z0-9](?:\.?[A-Z0-9]{1,4})?', candidate):
        return None
    return candidate.replace('.', '')


def code_check(code, bank):
    normalized = normalize(code)
    entry = bank['codes'].get(normalized)
    status = ('invalid_format' if normalized is None else 'not_in_fy2022' if entry is None
              else 'valid' if entry['valid'] else 'nonassignable_header')
    return {'original_code': code, 'normalized_code': normalized, 'status': status,
            'description': entry['description'] if entry else None,
            'release': RELEASE, 'source_file': 'order.txt',
            'source_sha256': bank['sources']['order.txt']['sha256'],
            'source_url': bank['sources']['order.txt']['url']}


def resolve_rule(rid, bank):
    rule = bank['rules'][rid]
    return {**rule, 'release': RELEASE, **bank['sources'][rule['source_file']]}


def automatic_issue(items, kind, reason, verification, rules=()):
    return {'difference_ids': [d['difference_id'] for d in items], 'error_type': kind,
            'clinical_concept': 'Invalid FY2022 code' if kind == 'E07_INVALID_CODE' else 'Missing CKD stage additional code',
            'is_replacement': False, 'evidence_refs': [], 'rule_refs': [r['reference_id'] for r in rules],
            'assessment': 'supported', 'reference_status': 'consistent_with_available_notes',
            'reason': reason, 'difference_items': items,
            'predicted_codes': sorted({d['code'] for d in items if d['kind'] == 'FP'}),
            'gold_codes': sorted({d['code'] for d in items if d['kind'] == 'FN'}),
            'evidence': [], 'rule_evidence': list(rules), 'verification': verification}


def retrieve_guidelines(case, bank):
    """Deterministic IDF-ranked passages; never use held-out notes or gold spans."""
    stop = {'the', 'and', 'with', 'without', 'other', 'unspecified', 'disease', 'condition',
            'code', 'codes', 'type', 'due', 'for', 'from', 'not', 'that', 'this', 'of', 'to', 'in', 'a', 'an'}
    def words(value):
        return set(re.findall(r'[a-z]{3,}', value.lower())) - stop
    if '_search_index' not in bank:
        docs = {r: words(bank['rules'][r]['text']) for r in bank.get('search_rule_ids', [])}
        df = Counter(w for terms in docs.values() for w in terms)
        bank['_search_index'] = (docs, {w: math.log((len(docs)+1)/(n+1)) for w, n in df.items()})
    docs, idf = bank['_search_index']
    relevant = {normalize(d['code']) for d in case['model_differences']}
    entries = [bank['codes'][c] for c in relevant if c in bank['codes']]
    query = words(' '.join(e['description'] for e in entries))
    scored = []
    for rid, terms in docs.items():
        score = sum(idf[w] for w in sorted(query & terms))
        content = bank['rules'][rid]['text']
        score += 8 * sum(bool(re.search(r'(?<![A-Za-z0-9.])' + re.escape(e['tabular_name']) + r'(?![A-Za-z0-9.])', content)) for e in entries)
        if score:
            scored.append((-score, rid))
    return [r for _, r in sorted(scored)[:4]]


def stage_rule_checks(case, bank, already_used):
    """Only a documented, bounded rule subset; not a universal clinical rule engine.

    Shared P/G CKD anchor + explicit stage directive + a known FN stage + no
    predicted CKD stage. Confirms set consistency conditional on that shared
    anchor/reference, not the patient's independent clinical diagnosis.
    """
    p = {normalize(c) for c in case['predicted_codes']}
    g = {normalize(c) for c in case['gold_codes']}
    if any(c and c.startswith('N18') for c in p):
        return []  # A conflicting/invalid stage is not a missing-additional-code proof.
    anchors = {'E0822', 'E0922', 'E1022', 'E1122', 'E1322', 'I120', 'I129'}
    issues = []
    for anchor in sorted(p & g & anchors):
        entry = bank['codes'][anchor]
        candidates = [bank['rules'][r] for r in entry['rule_ids']
                      if bank['rules'][r]['kind'] == 'useAdditionalCode'
                      and bank['rules'][r]['owner'].replace('.', '') == anchor]
        for rule in candidates:
            if 'stage of chronic kidney disease' not in rule['text'].lower():
                continue
            allowed_text = ('(N18.5, N18.6)' if anchor == 'I120' else
                            '(N18.1-N18.4, N18.9)' if anchor == 'I129' else '(N18.1-N18.6)')
            if not rule['text'].endswith(allowed_text):
                continue  # Do not guess how to parse arbitrary conditional instructions.
            prefixes = ({'N185', 'N186'} if anchor == 'I120' else
                        {'N181', 'N182', 'N183', 'N184', 'N189'} if anchor == 'I129' else
                        {'N181', 'N182', 'N183', 'N184', 'N185', 'N186'})
            items = [d for d in case['differences'] if d['kind'] == 'FN'
                     and d['difference_id'] not in already_used
                     and (normalize(d['code']) or '')[:4] in prefixes
                     and code_check(d['code'], bank)['status'] == 'valid']
            if not items:
                continue
            resolved = resolve_rule(rule['reference_id'], bank)
            reason = (f"Both prediction and reference contain {entry['tabular_name']}. Its FY2022 useAdditionalCode "
                      f"instruction requires identifying CKD stage. No N18 stage code is predicted, while the "
                      f"reference supplies {', '.join(d['code'] for d in items)}. This is a code-set consistency "
                      "finding conditional on the shared anchor and reference; clinical diagnoses are not independently verified.")
            issues.append(automatic_issue(items, 'E06_GUIDELINE_COMBINATION_ERROR', reason,
                          {'method': 'deterministic_rule', 'status': 'automated_code_set_check',
                           'scope': 'conditional_on_shared_prediction_reference_anchor', 'anchor': entry['tabular_name'],
                           'clinical_applicability': 'not_independently_verified'}, [resolved]))
            already_used.update(d['difference_id'] for d in items)
    return issues


def enrich_cases(cases, bank):
    for case in cases.values():
        checks = {c: {**code_check(c, bank), 'in_prediction': c in case['predicted_codes'],
                      'in_reference': c in case['gold_codes']}
                  for c in sorted(set(case['predicted_codes'] + case['gold_codes']))}
        automatic, used = [], set()
        for item in case['differences']:
            check = checks[item['code']]
            if item['kind'] == 'FP' and check['status'] != 'valid':
                automatic.append(automatic_issue([item], 'E07_INVALID_CODE',
                    f"Official {RELEASE} lookup: {item['code']} is {check['status']}. "
                    "This verifies code validity only, not the underlying clinical diagnosis.",
                    {'method': 'official_code_lookup', 'status': 'automated_code_validity_check', 'lookup': check}))
                used.add(item['difference_id'])
        automatic.extend(stage_rule_checks(case, bank, used))
        case['automatic_issues'] = automatic
        case['model_differences'] = [d for d in case['differences'] if d['difference_id'] not in used]
        rule_ids, index_matches, descriptions = set(bank['general_rule_ids']), {}, []
        retrieved = retrieve_guidelines(case, bank)
        rule_ids.update(retrieved)
        for code, check in checks.items():
            normalized = check['normalized_code']
            entry = bank['codes'].get(normalized)
            descriptions.append(check)
            if entry:
                rule_ids.update(entry['rule_ids'])
                matches = bank['index'].get(normalized, [])
                index_matches[code] = {'shown': matches[:6], 'total_matches': len(matches),
                                      'retrieval': 'first_6_exact_code_matches_not_exhaustive',
                                      'source': bank['sources']['index.xml']}
        case['reference_context'] = {'release': RELEASE, 'code_checks': descriptions,
            'rules': {r: resolve_rule(r, bank) for r in sorted(rule_ids)}, 'index_matches': index_matches,
            'retrieved_guideline_ids': retrieved,
            'limits': 'Relevant tabular ancestors, four general guideline sections, at most four deterministically ranked '
                      'guideline passages and up to six exact-code index paths. '
                      'Absence from this retrieval is not proof of absence from the full guidelines. '
                      'Checks are relative to the benchmark FY2022 snapshot, not deidentified encounter dates.'}
    return cases
