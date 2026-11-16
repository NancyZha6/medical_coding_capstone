"""Transport-only recovery; every result passes the original full validator."""
import copy
import json

from gold_error_analysis.data import Failure
from gold_error_analysis.protocol import schema as original_schema, validate_content
from gold_error_analysis.report import choice_content


def parse_object(content):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError('Duplicate JSON key')
            value[key] = item
        return value
    try:
        value = json.loads(content, object_pairs_hook=unique)
        if not isinstance(value, dict):
            raise ValueError('Expected object')
        return value
    except (TypeError, ValueError) as exc:
        raise Failure('recovery_schema', 'Expected one complete JSON object with unique keys') from exc


def repair_flags(wire, case):
    repaired = copy.deepcopy(wire)
    differences = {d['difference_id']: d for d in case['model_differences']}
    repairs = []
    if not isinstance(repaired.get('issues'), list):
        return repaired, repairs
    for index, issue in enumerate(repaired['issues']):
        if not isinstance(issue, dict) or issue.get('is_replacement') is not True:
            continue
        ids = issue.get('difference_ids')
        if not isinstance(ids, list) or not ids or any(not isinstance(d, str) or d not in differences for d in ids):
            continue
        kinds = {differences[d]['kind'] for d in ids}
        if len(kinds) == 1:
            issue['is_replacement'] = False
            repairs.append({'path': f'issues[{index}].is_replacement', 'before': True, 'after': False,
                            'basis': 'Explicit group contains only ' + next(iter(kinds)),
                            'scope': 'No paired FP+FN is represented; no clinical assertion was added or changed'})
    return repaired, repairs


def offline_candidate(attempt, case):
    raw = parse_object(choice_content(attempt['raw_response']))
    wire, repairs = repair_flags(raw, case)
    analysis, canonical = validate_content(json.dumps(wire), case)
    return analysis, canonical, repairs


def fixed_schema(case):
    original = original_schema(case)
    ids = [d['difference_id'] for d in case['model_differences']]
    groups = [f'G{i:04d}' for i in range(1, len(ids)+1)]
    branches = []
    for source in original['properties']['issues']['items']['anyOf']:
        branch = copy.deepcopy(source)
        for field in ('difference_ids', 'is_replacement'):
            branch['properties'].pop(field)
        branch['properties']['group_id'] = {'type': 'string', 'enum': groups}
        branch['required'] = list(branch['properties'])
        branches.append(branch)
    return {'type': 'object', 'additionalProperties': False,
            'required': ['admission_id', 'assignments', 'groups', 'overall_reason'],
            'properties': {
                'admission_id': original['properties']['admission_id'],
                'assignments': {'type': 'object', 'additionalProperties': False, 'required': ids,
                                'properties': {d: {'type': 'string', 'enum': groups} for d in ids}},
                'groups': {'type': 'array', 'minItems': 1, 'maxItems': len(ids), 'items': {'anyOf': branches}},
                'overall_reason': original['properties']['overall_reason']}}


def convert_fixed(content, case):
    raw = parse_object(content)
    if set(raw) != {'admission_id', 'assignments', 'groups', 'overall_reason'} or raw['admission_id'] != case['admission_id']:
        raise Failure('recovery_schema', 'Recovery fields or admission ID are incorrect')
    differences = {d['difference_id']: d for d in case['model_differences']}
    assignments, groups = raw['assignments'], raw['groups']
    if not isinstance(assignments, dict) or set(assignments) != set(differences):
        raise Failure('difference_coverage', 'Assignments must contain every pending difference ID exactly once')
    allowed = {f'G{i:04d}' for i in range(1, len(differences)+1)}
    if any(not isinstance(g, str) or g not in allowed for g in assignments.values()):
        raise Failure('recovery_schema', 'An assignment references an unknown group')
    if not isinstance(groups, list) or not groups:
        raise Failure('recovery_schema', 'At least one group definition is required')
    definitions = {}
    group_fields = {'group_id','error_type','clinical_concept','evidence_refs','rule_refs',
                    'assessment','reference_status','reason'}
    for group in groups:
        if not isinstance(group, dict) or set(group)!=group_fields:
            raise Failure('recovery_schema', 'Group definitions must be objects')
        gid = group.get('group_id')
        if not isinstance(gid, str) or gid not in allowed or gid in definitions:
            raise Failure('recovery_schema', 'Group IDs must be valid and unique')
        definitions[gid] = group
    if set(definitions) != set(assignments.values()):
        raise Failure('recovery_schema', 'Every referenced group needs one definition; unused groups are forbidden')
    issues = []
    for gid in sorted(definitions):
        group = definitions[gid]
        ids = [d for d in differences if assignments[d] == gid]
        kinds = {differences[d]['kind'] for d in ids}
        issue = {k: v for k, v in group.items() if k != 'group_id'}
        issue.update(difference_ids=ids, is_replacement=kinds == {'FP', 'FN'})
        issues.append(issue)
    wire = {'admission_id': raw['admission_id'], 'issues': issues, 'overall_reason': raw['overall_reason']}
    analysis, canonical = validate_content(json.dumps(wire), case)
    return analysis, canonical, raw
