"""Checks for the source-reference engine used by the final successful run."""
import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import retry_failed_development as engine
from common import AnalysisFailure
from helpers import issue


def test_full_source_reconstruction_and_reference_resolution():
    text = "Repeated phrase.\n" * 150 + "Final\t phrase.\n"
    case = {"admission_id": "101", "predicted_codes": [{"code": "I10"}],
            "notes": [{"note_id": "11", "note_type": "example", "text": text}]}
    refs, rendered = engine.catalogue(case)
    assert "".join(p["quote"] for p in refs.values()) == text
    for passage in refs.values():
        assert text[passage["start"]:passage["end"]] == passage["quote"]
    raw = issue()
    ref = list(refs)[1]
    raw["issues"][0].pop("clinical_evidence")
    raw["issues"][0]["evidence_refs"] = [ref]
    parsed, _ = engine.decode_wire(json.dumps(raw), case, refs)
    assert parsed["issues"][0]["clinical_evidence"][0]["quote"] == refs[ref]["quote"]
    assert f"[{ref}]" in rendered
    invalid = copy.deepcopy(raw)
    invalid["issues"][0]["evidence_refs"] = ["N99P99"]
    with pytest.raises(AnalysisFailure):
        engine.decode_wire(json.dumps(invalid), case, refs)


def test_rule_verification_and_unordered_codes():
    case = {"admission_id": "101", "predicted_codes": [{"code": "I10"}],
            "notes": [{"note_id": "11", "note_type": "example", "text": "Exact source."}]}
    branches = engine.wire_schema(case)["properties"]["issues"]["items"]["anyOf"]
    assert "E07_SEQUENCING_ERROR" not in json.dumps(branches)
    assert branches[1]["properties"]["assessment"]["enum"] == ["needs_verification"]
    raw = issue()
    raw["issues"][0].pop("clinical_evidence")
    raw["issues"][0].update(error_type="E06_GUIDELINE_COMBINATION_ERROR", evidence_refs=["N0P0"])
    refs, _ = engine.catalogue(case)
    with pytest.raises(AnalysisFailure):
        engine.decode_wire(json.dumps(raw), case, refs)
    raw["issues"][0]["assessment"] = "needs_verification"
    assert engine.decode_wire(json.dumps(raw), case, refs)[0]["issues"]


def test_output_budget_is_capped_by_remaining_context():
    assert engine.budget(25000, 32768, 8192, 30000, 2048) == 7704
    assert engine.budget(1000, 32768, 16384, 30000, 2048) == 16384
    with pytest.raises(AnalysisFailure):
        engine.budget(31000, 32768, 8192, 30000, 2048)
