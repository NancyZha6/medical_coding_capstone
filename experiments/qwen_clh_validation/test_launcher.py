"""Guard against accidentally launching a different cohort or changed pipeline."""
import hashlib
import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def launcher():
    path = Path(__file__).resolve().parents[2] / 'run_clh_validation_20261119.py'
    spec = importlib.util.spec_from_file_location('validation_launcher', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('change', [
    {'split': 'development'}, {'split': 'test'},
    {'selected_notes': 120}, {'selected_admissions': 58}, {'selected_patients': 58},
])
def test_nonvalidation_or_incomplete_cohort_never_passes(launcher, change):
    config = {'cohort': dict(split='validation', selected_notes=121,
                            selected_admissions=59, selected_patients=59),
              'settings': dict(all_notes=True, aids=None)}
    launcher.checked_cohort(config)
    config['cohort'].update(change)
    with pytest.raises(RuntimeError, match='exactly validation'):
        launcher.checked_cohort(config)


def test_subset_selection_is_rejected_even_if_counts_are_forged(launcher):
    config = {'cohort': dict(split='validation', selected_notes=121,
                            selected_admissions=59, selected_patients=59),
              'settings': dict(all_notes=True, aids=['10_100'])}
    with pytest.raises(RuntimeError, match='every selected note'):
        launcher.checked_cohort(config)


def test_changed_or_missing_frozen_source_stops_launch(launcher, tmp_path, monkeypatch):
    path = tmp_path / 'agent.py'
    path.write_text('original source\n')
    monkeypatch.setattr(launcher, 'PINNED_FILES', {
        'agent.py': hashlib.sha256(path.read_bytes()).hexdigest()})
    launcher.verify_sources(tmp_path)
    path.write_text('changed clinical rules\n')
    with pytest.raises(RuntimeError, match='frozen source differs'):
        launcher.verify_sources(tmp_path)
    path.unlink()
    with pytest.raises(RuntimeError, match='frozen source differs'):
        launcher.verify_sources(tmp_path)
