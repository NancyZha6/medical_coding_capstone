"""Reference-format validity is insufficient: finite source IDs are required."""
import json
from pathlib import Path
import sys

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_enum_rescue"))
sys.path.insert(0, str(ROOT / "tools"))
import rescue_reference as rescue
import run_evaluated_development as full
from helpers import inputs, issue, no_issues
from test_evaluated_development import command


def test_finite_schema_allows_only_actual_nonempty_passages():
    case = {"admission_id": "101", "predicted_codes": [{"code": "I10"}],
            "notes": [{"note_id": "11", "note_type": "example", "text": "Repeated words. " * 80}]}
    engine = full.engine
    refs, _ = engine.catalogue(case)
    schema = rescue.finite_schema(engine.wire_schema, case, engine.catalogue)
    for branch in schema["properties"]["issues"]["items"]["anyOf"]:
        item = branch["properties"]["evidence_refs"]["items"]
        assert set(item["enum"]) == {r for r, span in refs.items() if span["quote"].strip()}
        assert "N0P999" not in item["enum"]
        assert "pattern" not in item


def setup_parent(inputs, monkeypatch):
    root, _ = inputs
    calls = []
    real = httpx.Client
    def handler(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen38-27b", "root": "synthetic", "max_model_len": 65536}]})
        if request.url.path.endswith("/metrics"):
            return httpx.Response(200, text="synthetic 1\n")
        payload = json.loads(request.content)
        assert "SECRET_GOLD" not in json.dumps(payload)
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"count": 150})
        admission = payload["messages"][1]["content"].split("[ADMISSION ID]\n", 1)[1].splitlines()[0]
        calls.append((admission, payload))
        value = issue() if admission == "101" else no_issues(admission)
        if admission == "101":
            item = payload["structured_outputs"]["json"]["properties"]["issues"]["items"]["anyOf"][0]["properties"]["evidence_refs"]["items"]
            value["issues"][0].pop("clinical_evidence")
            value["issues"][0]["evidence_refs"] = [item["enum"][0] if "enum" in item else "N0P999"]
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}],
             "usage": {"prompt_tokens": 150, "completion_tokens": 100, "total_tokens": 250}})
    monkeypatch.setattr(full.engine.httpx, "Client", lambda **kwargs: real(transport=httpx.MockTransport(handler), **kwargs))
    monkeypatch.setattr(full.engine.time, "sleep", lambda _: None)
    assert command(monkeypatch, root) == 1
    return root, calls


def invoke(monkeypatch, root, *options):
    monkeypatch.setattr(sys, "argv", ["rescue", "--parent-run", str(root / "fresh"),
        "--code-dir", str(ROOT), "--output-dir", str(root / "enum"), "--admission-id", "101", *options])
    return rescue.main()


def test_rescue_only_missing_case_preserves_parent_and_totals(inputs, monkeypatch):
    root, calls = setup_parent(inputs, monkeypatch)
    source = root / "fresh"
    before = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    assert len(calls) == 4
    assert invoke(monkeypatch, root, "--preflight-only") == 0
    assert len(calls) == 4
    assert invoke(monkeypatch, root) == 0
    assert [a for a, _ in calls[4:]] == ["101"]
    result = json.loads((root / "enum/combined_summary.json").read_text())
    assert result["successfully_analyzed"] == 2
    assert result["preserved_parent_valid_results"] == result["new_valid_results"] == 1
    assert result["tokens_all_recorded_attempts"]["total_tokens"] == 1250
    assert result["parent_run_usage"]["failure_counts"] == {"evidence_reference": 3}
    for relative, contents in before.items():
        assert (source / relative).read_bytes() == contents
    diagnostic = json.loads((root / "enum/parent_failure_diagnostics.json").read_text())
    assert diagnostic["attempts"][0]["unknown_references"] == ["N0P999"]
    monkeypatch.setattr(sys, "argv", ["rescue", "--output-dir", str(root / "enum"), "--report-only"])
    assert rescue.main() == 0
    assert len(calls) == 5


def test_rescue_refuses_changed_parent_input(inputs, monkeypatch):
    root, calls = setup_parent(inputs, monkeypatch)
    notes = root / "notes.jsonl"
    notes.write_text(notes.read_text().replace("Diagnosis: hypertension.", "Changed source wording."))
    with pytest.raises(ValueError, match="Parent inputs, code or prompt changed"):
        invoke(monkeypatch, root)
    assert len(calls) == 4


def test_rescue_does_not_reprocess_valid_admission(inputs, monkeypatch):
    root, calls = setup_parent(inputs, monkeypatch)
    with pytest.raises(ValueError, match="Expected only target"):
        invoke(monkeypatch, root, "--admission-id", "102")
    assert len(calls) == 4
