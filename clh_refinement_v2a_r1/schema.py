"""Structured clinical evidence and per-edit verification, without reference labels."""
from typing import Literal
from pydantic import Field
from clh_refinement.protocol import Strict, Coverage, Issue, Audit, Decision, Correction, mapped_schema
from clh_refinement.data import catalogue


class ClinicalAttribute(Strict):
    name: str = Field(min_length=1, max_length=80)
    value: str = Field(min_length=1, max_length=160)
    provenance: Literal['explicit_in_note', 'not_stated', 'uncertain']
    evidence_refs: list[str] = Field(max_length=4)


class ClinicalEvidence(Strict):
    basis: Literal['diagnosis_statement', 'history_status_statement', 'indirect_only', 'unknown']
    assertion: Literal['affirmed', 'negated', 'uncertain', 'unknown']
    temporality: Literal['current', 'ongoing_chronic', 'historical_resolved', 'unknown']
    experiencer: Literal['patient', 'family', 'other', 'unknown']
    attributes: list[ClinicalAttribute] = Field(max_length=8)
    coding_uncertainties: list[str] = Field(max_length=5)


class EvidenceIssue(Strict):
    issue_id: str = Field(pattern=r'^I[0-9]+$')
    issue_type: Literal['E01','E02','E03','E04','E05','E06','UNCLASSIFIED']
    affected_codes: list[str]
    clinical_concept: str = Field(min_length=1)
    evidence_refs: list[str]
    reason: str = Field(min_length=1)
    recommended_action: Literal['retain','reextract_evidence','retrieve_codes','compare_candidates','review']
    clinical_support: Literal['clear','uncertain','contradicted']
    coding_uncertainty: Literal['none','code_mapping','coding_applicability','mixed']
    evidence: ClinicalEvidence


class EvidenceAudit(Audit):
    issues: list[EvidenceIssue] = Field(max_length=12)


class SourceQuote(Strict):
    evidence_ref: str
    quote: str = Field(min_length=1, max_length=400)


class AttributeCheck(Strict):
    name: str = Field(min_length=1, max_length=80)
    value: str = Field(min_length=1, max_length=160)
    provenance: Literal['explicit_in_note', 'official_convention', 'not_supported']
    evidence_refs: list[str] = Field(max_length=4)
    convention_refs: list[str] = Field(max_length=4)


class CodeCheck(Strict):
    status: Literal['supported', 'supported_after_relocation', 'unsupported', 'uncertain']
    concept: str = Field(min_length=1, max_length=200)
    basis: Literal['diagnosis_statement', 'history_status_statement',
                   'inpatient_discharge_uncertainty', 'indirect_only', 'unknown']
    assertion: Literal['affirmed', 'negated', 'uncertain', 'unknown']
    temporality: Literal['current', 'ongoing_chronic', 'historical_resolved', 'unknown']
    experiencer: Literal['patient', 'family', 'other', 'unknown']
    at_discharge: bool
    evidence: list[SourceQuote] = Field(max_length=3)
    attributes: list[AttributeCheck] = Field(max_length=8)
    convention_refs: list[str] = Field(max_length=6)
    attributes_checked: bool
    contradictory_context_checked: bool
    reason: str = Field(min_length=1, max_length=600)


class EditCheck(Strict):
    status: Literal['supported', 'supported_after_relocation', 'unsupported', 'uncertain']
    new_codes: dict[str, CodeCheck]
    removal_status: Literal['not_requested', 'justified', 'unsupported', 'uncertain']
    removal_basis: Literal['not_requested', 'unsupported_diagnosis', 'assertion_or_temporality',
                           'documented_specificity', 'official_coding_rule']
    removal_evidence: list[SourceQuote] = Field(max_length=3)
    whole_note_reviewed: bool
    scope_preserved: bool
    rules_applicable: bool
    convention_refs: list[str] = Field(max_length=6)
    reason: str = Field(min_length=1, max_length=600)


class Verification(Strict):
    checks: dict[str, EditCheck]


def _source_enums(schema, case):
    refs = list(catalogue(case)[0])
    for definition in schema.get('$defs', {}).values():
        properties = definition.get('properties', {})
        if 'evidence_refs' in properties:
            properties['evidence_refs']['items'] = {'type': 'string', 'enum': refs}
        if 'evidence_ref' in properties:
            properties['evidence_ref'] = {'type': 'string', 'enum': refs}
    return schema


def audit_schema(case):
    schema = mapped_schema(EvidenceAudit, 'coverage', case['predicted_codes'], Coverage)
    field = schema['$defs']['EvidenceIssue']['properties']['affected_codes']
    if case['predicted_codes']:
        field['items'] = {'type': 'string', 'enum': case['predicted_codes']}
    else:
        field['maxItems'] = 0
    return _source_enums(schema, case)


def verification_schema(proposals, case):
    schema = mapped_schema(Verification, 'checks', list(proposals), EditCheck)
    # Each issue has exactly one result for each proposed new code.
    for iid, decision in proposals.items():
        name = 'Edit_' + iid
        item = {'type':'object', 'properties':dict(schema['$defs']['EditCheck']['properties']),
                'required':list(schema['$defs']['EditCheck']['required']), 'additionalProperties':False}
        item['properties']['new_codes'] = {'type':'object',
            'properties':{c:{'$ref':'#/$defs/CodeCheck'} for c in decision['new_codes']},
            'required':decision['new_codes'], 'additionalProperties':False}
        schema['$defs'][name] = item
        schema['properties']['checks']['properties'][iid] = {'$ref':'#/$defs/'+name}
    return _source_enums(schema, case)
