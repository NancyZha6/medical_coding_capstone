"""Regression checks for initializing full runs and obeying preflight failure."""
import json
import sys
from types import SimpleNamespace

import pytest

from gold_error_analysis import run, start_full


@pytest.mark.parametrize('preflight_code,expected_calls', [(0,3),(1,2)])
def test_full_launcher_preserves_inputs_and_never_bypasses_preflight(tmp_path, monkeypatch, preflight_code, expected_calls):
    previous = tmp_path / 'old'
    previous.mkdir()
    settings = dict(run.DEFAULTS, predictions='/frozen/predictions.json', notes='/frozen/notes.parquet',
                    manifest='/frozen/manifest.csv', base_url='http://127.0.0.1:6546/v1',
                    admission_ids=['101'], limit=1, initial_output_tokens=4096)
    original = {'method': 'gold_informed_known_difference_classification_v2_icd2022', 'settings': settings}
    (previous / 'config.json').write_text(json.dumps(original))
    output = tmp_path / 'new'
    monkeypatch.setattr(sys, 'argv', ['launcher', '--previous-run', str(previous), '--output-dir', str(output), '--run'])
    calls = []
    def fake(command):
        calls.append(command)
        return SimpleNamespace(returncode=preflight_code if '--preflight-only' in command else 0)
    monkeypatch.setattr(start_full.subprocess, 'run', fake)
    assert start_full.main() == preflight_code
    assert len(calls) == expected_calls
    initialize = calls[0]
    assert '--all-development' in initialize and '--dry-run' in initialize
    assert initialize[initialize.index('--predictions')+1] == settings['predictions']
    assert initialize[initialize.index('--notes')+1] == settings['notes']
    assert initialize[initialize.index('--manifest')+1] == settings['manifest']
    assert initialize[initialize.index('--initial-output-tokens')+1] == '4096'
    assert '--admission-ids' not in initialize and '--limit' not in initialize
    assert json.loads((previous / 'config.json').read_text()) == original
    assert '--preflight-only' in calls[1]
    if preflight_code == 0:
        assert calls[2][-2:] == ['--output-dir', str(output)]
    assert (tmp_path / 'clh_gold_error_development_v2_1_icd2022_latest.txt').read_text().strip() == str(output)


def test_full_launcher_refuses_to_overwrite_existing_results(tmp_path, monkeypatch):
    (tmp_path/'config.json').write_text(json.dumps({'method': run.METHOD,'settings':run.DEFAULTS}))
    monkeypatch.setattr(sys, 'argv', ['launcher','--previous-run',str(tmp_path),'--output-dir',str(tmp_path),'--run'])
    monkeypatch.setattr(start_full.subprocess, 'run', lambda _: pytest.fail('No subprocess should be started'))
    with pytest.raises(SystemExit):
        start_full.main()
