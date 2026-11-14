"""Fresh evaluated-only runs must not inherit old results, costs, or extra notes."""
import json
from pathlib import Path
import sys

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_evaluated_development as full
from helpers import inputs, issue, no_issues


def server(monkeypatch):
    calls = []
    real = httpx.Client
    def handler(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen38-27b", "root": "synthetic", "max_model_len": 65536}]})
        if request.url.path.endswith("/metrics"):
            return httpx.Response(200, text="synthetic 1\n")
        payload = json.loads(request.content)
        assert "SECRET_GOLD" not in json.dumps(payload)
        assert "An additional source note." not in json.dumps(payload)
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"count": 150})
        calls.append(payload)
        admission = payload["messages"][1]["content"].split("[ADMISSION ID]\n", 1)[1].splitlines()[0]
        value = issue() if admission == "101" else no_issues(admission)
        if admission == "101":
            value["issues"][0].pop("clinical_evidence")
            value["issues"][0]["evidence_refs"] = ["N0P0"]
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}],
            "usage": {"prompt_tokens": 150, "completion_tokens": 100, "total_tokens": 250}})
    monkeypatch.setattr(full.engine.httpx, "Client", lambda **kwargs: real(transport=httpx.MockTransport(handler), **kwargs))
    return calls


def command(monkeypatch, root, *options):
    argv = ["full", "--predictions", str(root / "predictions.json"),
            "--notes", str(root / "notes.jsonl"), "--manifest", str(root / "manifest.csv"),
            "--output-dir", str(root / "fresh"), "--expected-model-root", "synthetic",
            "--expected-admissions", "2", "--expected-notes", "3", *options]
    monkeypatch.setattr(sys, "argv", argv)
    return full.main()


def test_fresh_full_run_scope_resume_and_report(inputs, monkeypatch):
    root, _ = inputs
    calls = server(monkeypatch)
    assert command(monkeypatch, root, "--preflight-only") == 0
    assert not calls
    assert command(monkeypatch, root) == 0
    assert len(calls) == 2
    out = root / "fresh"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["input_notes"] == 3 and summary["note_scope"] == "evaluated"
    assert summary["successfully_analyzed"] == 2
    assert summary["admissions_with_potential_issues"] == 1
    assert summary["admissions_by_error_type"] == {"E02_UNSUPPORTED_CODE": 1}
    assert summary["inherited_results"] == 0 and summary["prior_run_tokens_included"] is False
    assert summary["tokens_all_recorded_attempts"]["total_tokens"] == 500
    membership = json.loads((out / "input_membership.json").read_text())
    assert membership["note_ids_by_admission"]["101"] == ["11", "12"]
    assert command(monkeypatch, root) == 0
    assert len(calls) == 2
    monkeypatch.setattr(sys, "argv", ["report", "--output-dir", str(out), "--report-only"])
    assert full.main() == 0
    assert len(calls) == 2
    row = json.loads((out / "records/101.json").read_text())
    row["analysis"]["issues"][0]["reason"] = "Modified assessment"
    (out / "records/101.json").write_text(json.dumps(row))
    assert full.main() == 1


def test_wrong_cohort_count_aborts_before_generation(inputs, monkeypatch):
    root, _ = inputs
    calls = server(monkeypatch)
    with pytest.raises(ValueError, match="Scope count mismatch"):
        command(monkeypatch, root, "--expected-admissions", "183")
    assert not calls


def test_offline_dry_run_never_contacts_server(inputs, monkeypatch):
    root, _ = inputs
    def forbidden(**kwargs):
        raise AssertionError("Offline check contacted server")
    monkeypatch.setattr(full.engine.httpx, "Client", forbidden)
    assert command(monkeypatch, root, "--dry-run") == 0
    summary = json.loads((root / "fresh/summary.json").read_text())
    assert summary["tokens_all_recorded_attempts"]["total_tokens"] == 0


def test_old_protocol_output_is_not_reused(inputs, monkeypatch):
    root, _ = inputs
    out = root / "fresh"
    out.mkdir()
    (out / "config.json").write_text(json.dumps({"experiment": {"settings": {}}}))
    with pytest.raises(SystemExit):
        command(monkeypatch, root)
