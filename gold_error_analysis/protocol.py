"""Wire schema, complete difference coverage and exact source evidence."""
import copy
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .data import Failure, catalogue

ERROR_TYPES = ['E01_MISSING_DIAGNOSIS', 'E02_UNSUPPORTED_CODE', 'E03_WRONG_CLINICAL_CONCEPT',
               'E04_ASSERTION_TEMPORAL_ERROR', 'E05_WRONG_SPECIFICITY_MODIFIER',
               'E06_GUIDELINE_COMBINATION_ERROR', 'E07_INVALID_CODE']
UNCLASSIFIED = 'UNCLASSIFIED'
OPERATIVE_RULE_KINDS = {'guideline', 'useAdditionalCode', 'codeAlso', 'codeFirst', 'excludes1'}


class Issue(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    difference_ids: list[str] = Field(min_length=1)
    error_type: Literal['E01_MISSING_DIAGNOSIS', 'E02_UNSUPPORTED_CODE', 'E03_WRONG_CLINICAL_CONCEPT',
                        'E04_ASSERTION_TEMPORAL_ERROR', 'E05_WRONG_SPECIFICITY_MODIFIER',
                        'E06_GUIDELINE_COMBINATION_ERROR', 'UNCLASSIFIED']
    clinical_concept: str = Field(min_length=1, max_length=200)
    is_replacement: bool
    evidence_refs: list[str] = Field(max_length=4)
    rule_refs: list[str] = Field(max_length=4)
    assessment: Literal['supported', 'needs_verification', 'insufficient_evidence']
    reference_status: Literal['consistent_with_available_notes', 'possible_reference_issue', 'uncertain']
    reason: str = Field(min_length=1, max_length=1200)


class WireAnalysis(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    admission_id: str
    issues: list[Issue] = Field(min_length=1)
    overall_reason: str = Field(min_length=1, max_length=1200)


def schema(case):
    refs, _ = catalogue(case)
    reference_ids = [r for r, span in refs.items() if span['quote'].strip()]
    pending = case.get('model_differences', case['differences'])
    difference_ids = [d['difference_id'] for d in pending]
    rule_ids = list(case.get('reference_context', {}).get('rules', {}))
    e06_rules = [r for r in rule_ids if case['reference_context']['rules'][r]['kind'] in OPERATIVE_RULE_KINDS]
    if not difference_ids or not reference_ids:
        raise Failure('schema_error', 'Model requests require differences and usable source passages')
    properties = {
        'difference_ids': {'type': 'array', 'minItems': 1, 'maxItems': len(difference_ids),
                           'items': {'type': 'string', 'enum': difference_ids}},
        'error_type': {'type': 'string'},
        'clinical_concept': {'type': 'string', 'minLength': 1, 'maxLength': 200},
        'is_replacement': {'type': 'boolean'},
        'evidence_refs': {'type': 'array', 'maxItems': 4, 'items': {'type': 'string', 'enum': reference_ids}},
        'rule_refs': ({'type': 'array', 'maxItems': 4, 'items': {'type': 'string', 'enum': rule_ids}}
                      if rule_ids else {'type': 'array', 'maxItems': 0, 'items': {'type': 'string'}}),
        'assessment': {'type': 'string', 'enum': ['supported', 'needs_verification', 'insufficient_evidence']},
        'reference_status': {'type': 'string', 'enum': ['consistent_with_available_notes', 'possible_reference_issue', 'uncertain']},
        'reason': {'type': 'string', 'minLength': 1, 'maxLength': 1200},
    }
    branches = []
    def branch(types, ids, assessments=None):
        if not ids:
            return
        fields = copy.deepcopy(properties)
        fields['error_type']['enum'] = types
        fields['difference_ids']['items']['enum'] = ids
        if types == ['E06_GUIDELINE_COMBINATION_ERROR']:
            fields['rule_refs']['minItems'] = 1
            fields['rule_refs']['items']['enum'] = e06_rules
        if assessments:
            fields['assessment']['enum'] = assessments
        if len({d['kind'] for d in case['differences'] if d['difference_id'] in ids}) == 1:
            fields['is_replacement'] = {'type': 'boolean', 'enum': [False]}
        branches.append({'type': 'object', 'additionalProperties': False, 'required': list(fields), 'properties': fields})
    fp = [d['difference_id'] for d in pending if d['kind'] == 'FP']
    fn = [d['difference_id'] for d in pending if d['kind'] == 'FN']
    branch(['E03_WRONG_CLINICAL_CONCEPT', 'E04_ASSERTION_TEMPORAL_ERROR', 'E05_WRONG_SPECIFICITY_MODIFIER'], difference_ids)
    branch(['E01_MISSING_DIAGNOSIS'], fn)
    branch(['E02_UNSUPPORTED_CODE'], fp)
    if e06_rules:
        branch(['E06_GUIDELINE_COMBINATION_ERROR'], difference_ids)
    branch([UNCLASSIFIED], difference_ids, ['needs_verification', 'insufficient_evidence'])
    return {'type': 'object', 'additionalProperties': False,
            'required': ['admission_id', 'issues', 'overall_reason'],
            'properties': {'admission_id': {'type': 'string', 'enum': [case['admission_id']]},
                           'issues': {'type': 'array', 'minItems': 1, 'maxItems': len(difference_ids),
                                      'items': {'anyOf': branches}},
                           'overall_reason': {'type': 'string', 'minLength': 1, 'maxLength': 1200}}}


def validate_content(content, case):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate key')
            result[key] = value
        return result
    try:
        raw = json.loads(content, object_pairs_hook=unique)
        wire = WireAnalysis.model_validate(raw)
    except (ValueError, TypeError, ValidationError) as exc:
        raise Failure('schema_validation', 'Expected one complete schema-valid JSON object') from exc
    if wire.admission_id != case['admission_id'] or not wire.overall_reason.strip():
        raise Failure('schema_validation', 'Admission or overall reason is invalid')
    differences = {d['difference_id']: d for d in case.get('model_differences', case['differences'])}
    refs, _ = catalogue(case)
    used, results = set(), []
    for index, issue in enumerate(wire.issues, 1):
        ids = issue.difference_ids
        if len(ids) != len(set(ids)) or not set(ids).issubset(differences) or used.intersection(ids):
            raise Failure('difference_coverage', 'Unknown or repeated difference IDs')
        used.update(ids)
        kinds = {differences[d]['kind'] for d in ids}
        available_rules = case.get('reference_context', {}).get('rules', {})
        if len(issue.rule_refs) != len(set(issue.rule_refs)) or not set(issue.rule_refs).issubset(available_rules):
            raise Failure('rule_reference', 'Unknown or duplicate official rule reference')
        if issue.error_type == 'E06_GUIDELINE_COMBINATION_ERROR' and not issue.rule_refs:
            raise Failure('rule_reference', 'E06 requires an applicable supplied FY2022 rule reference')
        if issue.error_type == 'E06_GUIDELINE_COMBINATION_ERROR' and any(
                available_rules[r]['kind'] not in OPERATIVE_RULE_KINDS for r in issue.rule_refs):
            raise Failure('rule_reference', 'E06 requires an operative coding rule, not only inclusion terms or Excludes2')
        if issue.error_type == 'E01_MISSING_DIAGNOSIS' and kinds != {'FN'}:
            raise Failure('taxonomy_validation', 'E01 must concern only missing reference codes')
        if issue.error_type == 'E02_UNSUPPORTED_CODE' and kinds != {'FP'}:
            raise Failure('taxonomy_validation', 'E02 must concern only extra predicted codes')
        if issue.is_replacement and kinds != {'FP', 'FN'}:
            raise Failure('taxonomy_validation', 'A replacement must link both FP and FN items')
        if issue.error_type == UNCLASSIFIED and issue.assessment == 'supported':
            raise Failure('taxonomy_validation', 'Unclassified findings cannot claim a supported classification')
        if not issue.reason.strip() or not issue.clinical_concept.strip():
            raise Failure('schema_validation', 'Reasons and concepts must be nonempty')
        if len(issue.evidence_refs) != len(set(issue.evidence_refs)):
            raise Failure('evidence_reference', 'Duplicate source references')
        if any(r not in refs or not refs[r]['quote'].strip() for r in issue.evidence_refs):
            raise Failure('evidence_reference', 'Unknown or empty source reference')
        if issue.assessment == 'supported' and not issue.evidence_refs:
            raise Failure('evidence_reference', 'Supported classification requires source evidence')
        evidence = [{'reference_id': r, **refs[r]} for r in issue.evidence_refs]
        for entry in evidence:
            note = next(n for n in case['notes'] if n['note_id'] == entry['note_id'])
            if note['text'][entry['start']:entry['end']] != entry['quote']:
                raise Failure('evidence_reference', 'Evidence is not the original source span')
        result = issue.model_dump()
        result.update(issue_id=f'I{index:04d}',
                      difference_items=[differences[d] for d in ids],
                      predicted_codes=sorted({differences[d]['code'] for d in ids if differences[d]['kind'] == 'FP'}),
                      gold_codes=sorted({differences[d]['code'] for d in ids if differences[d]['kind'] == 'FN'}),
                      evidence=evidence, rule_evidence=[available_rules[r] for r in issue.rule_refs],
                      verification={'method': 'llm_with_official_rules' if issue.rule_refs else 'llm_note_assessment',
                                    'status': 'rule_grounded_model_assessment' if issue.rule_refs else 'model_assessment',
                                    'rule_text_verified': bool(issue.rule_refs),
                                    'clinical_applicability': 'model_assessed_not_independently_verified'})
        results.append(result)
    if used != set(differences):
        raise Failure('difference_coverage', 'Uncovered difference IDs: ' + ', '.join(sorted(set(differences) - used)))
    return assemble_analysis(case, results, wire.overall_reason), raw


def assemble_analysis(case, model_issues, overall_reason):
    results = copy.deepcopy(case.get('automatic_issues', [])) + model_issues
    expected = {d['difference_id'] for d in case['differences']}
    covered = [d for issue in results for d in issue['difference_ids']]
    if len(covered) != len(set(covered)) or set(covered) != expected:
        raise Failure('difference_coverage', 'Automatic and model results must cover every difference exactly once')
    for index, result in enumerate(results, 1):
        result['issue_id'] = f'I{index:04d}'
    unknown = sum(r['error_type'] == UNCLASSIFIED for r in results)
    status = 'unclassified' if unknown == len(results) else 'partially_classified' if unknown else 'classified'
    return {'admission_id': case['admission_id'], 'benchmark_status': 'code_difference',
            'classification_status': status, 'issues': results, 'overall_reason': overall_reason,
            'code_validity_audit': case.get('reference_context', {}).get('code_checks', [])}


def deterministic_analysis(case):
    if not case['differences']:
        return exact_match(case)
    if case.get('model_differences', case['differences']):
        raise Failure('difference_coverage', 'This case still needs model explanations')
    return assemble_analysis(case, [], 'All benchmark differences were handled by deterministic FY2022 checks; see each check scope.')


def exact_match(case):
    if case['differences'] or case['predicted_codes'] != case['gold_codes']:
        raise Failure('input_error', 'Only exact code matches can receive automatic NA')
    return {'admission_id': case['admission_id'], 'benchmark_status': 'no_code_difference',
            'classification_status': 'NA_no_code_difference', 'issues': [],
            'overall_reason': 'Prediction and reference code unions are identical over the same evaluated notes; no discrepancy classification requested.'}
