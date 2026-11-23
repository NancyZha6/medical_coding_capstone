"""Run the fixed validation cohort with the unchanged development v1 protocol.

This is an orchestration entry point, not a new clinical agent or prompt.
No test inference, service management, or GPU allocation is performed.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


BASELINE_PROJECTION_HASH = '391912ede4634263d9bc328f9667817854d48a3413fb3ac0020ffbc9a685d2e6'
MANIFEST_SHA256 = "6f3f7c7439cdfef0fffcc69183225cf1dfc98acaa8ab0720fd3be1d13ee2e7b0"
PINNED_FILES = {'clh_refinement/__init__.py': 'efcbb9779809ce4fbbbbba3ae2732c7f70876587f72e130249f88b4883efef5a', 'clh_refinement/client.py': '344a4bbf80d396d4f5f0c6e9264690c4db0a78aeb67e1bf036e3f9a2984c7ff9', 'clh_refinement/data.py': '2292510352f56ccb46f9ab71b75a572cb0a3edce031a9e6d26a497af8be2abbe', 'clh_refinement/evaluate.py': 'b1f67d83f7fa51f3d1572db7191c713806f9be06e7408f61c22bd7b9b2e72d2b', 'clh_refinement/prompts/auditor.txt': '7cee07c3767b393a829f552aec25ce6ba708102060555c127d73e402708bbd80', 'clh_refinement/prompts/controller.txt': '768b0764444cc2c855fa6aa712def5b6e900512e6b8197fe82e6d59bdbda0c65', 'clh_refinement/protocol.py': 'aabdd30d47f6dbd86e8265ce7356e8b09507fb51f1cdd8765e8c1382535a633b', 'clh_refinement/reference.py': '377893a77b2f9d848f2f375493c26f960cc5f7b6937218d480f8eed473261e29', 'clh_refinement/run.py': '347697383121121f2ff5d2b2ce91ed3338395f0a1dd9210bf153288f65cfff14', 'clh_refinement/run.sh': 'b4fd75c69cdd68024656c2d578c7889cd47b15aa700cbc9e4b26beb4cba3174e', 'clh_refinement_recovery/__init__.py': '3357b50264630614928c5c20c56283fdcdab88293ad2575811d97a26237d3c58', 'clh_refinement_recovery/core.py': 'd05d13988a7ccb989386e5842feffd98a8e19f95a77ecd27cddeb7c8217e7f3b', 'clh_refinement_recovery/run.py': 'bc72eab77e6698c0776b59239e64960d6d62fa9f158c4ccf8876c26d929d5dd7'}


def checked_cohort(config):
    cohort = config['cohort']
    expected = dict(split='validation', selected_notes=121,
                    selected_admissions=59, selected_patients=59)
    if any(cohort.get(k) != v for k, v in expected.items()):
        raise RuntimeError('STOP: expected exactly validation 121 notes / 59 admissions / 59 patients')
    if not config.get('settings', {}).get('all_notes') or config.get('settings', {}).get('aids'):
        raise RuntimeError('STOP: validation must include every selected note, not a pilot/subset')
    return cohort


def verify_sources(project):
    for name, expected in PINNED_FILES.items():
        path = project / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'STOP: frozen source differs or is absent: {name}')


def execute(project, *args, allow_failed=False):
    print('+', ' '.join(map(str, args)), flush=True)
    result = subprocess.run(list(map(str, args)), cwd=project)
    if result.returncode and not allow_failed:
        raise RuntimeError(f'STOP: command exited {result.returncode}')
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    project, output = args.project_root.resolve(), args.output_dir.resolve()
    verify_sources(project)
    sys.path.insert(0, str(project))
    from clh_refinement.data import atomic_json, digest, prediction_projection
    from clh_refinement.client import usage_summary
    from clh_refinement.reference import OfficialRetriever
    from clh_refinement_recovery.core import build_view, load_base

    output.mkdir(parents=True, exist_ok=True)
    with (output / '.validation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = {
            'split': 'validation',
            'expected_notes_admissions_patients': [121, 59, 59],
            'driver_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'manifest_sha256': MANIFEST_SHA256,
            'baseline_projection_hash': BASELINE_PROJECTION_HASH,
            'pinned_sources': PINNED_FILES,
            'clinical_pipeline': 'Frozen development v1; unchanged prompts and routing rules',
            'recovery_selection': 'Execution failure only, never gold disagreement or score',
            'recovery_policy': 'Same bounded technical recovery used on development',
            'primary_unit': 'admission union over evaluated individual notes',
            'primary_metrics': ['f1_micro', 'f1_macro', 'precision', 'recall'],
            'runtime_gold': False,
            'cost_scope': 'New refinement attempts plus technical recovery; original CLH excluded',
            'split_decision': 'Retain existing fixed patient split; no patient reassignment',
            'historical_disclosure': (
                'Earlier baseline inference and technical pilots included current test patients. '
                'Gold was used by baseline evaluators; case-specific gold-guided tuning of the '
                'new agents is not established. Retain this history when reporting final test '
                'evaluation; do not describe the entire historical workflow as untouched.'),
        }
        protocol_path = output / 'validation_protocol.json'
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
            raise RuntimeError('STOP: validation driver/protocol changed; use a fresh experiment directory')
        atomic_json(protocol_path, protocol)
        base, recovery = output / 'base', output / 'recovery'
        launcher = project / 'clh_refinement/run.sh'
        # Use identical defaults to development; no budget/prompt selection on validation.
        execute(project, 'bash', launcher, 'offline', base,
                '--split', 'validation', '--all-notes')
        config = json.loads((base / 'config.json').read_text())
        cohort = checked_cohort(config)
        if digest(prediction_projection(config['settings']['predictions'])) != BASELINE_PROJECTION_HASH:
            raise RuntimeError('STOP: baseline predictions differ from the audited Qwen thinking-disabled CLH result')
        manifest = Path(config['settings']['manifest'])
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != MANIFEST_SHA256:
            raise RuntimeError('STOP: patient manifest differs from the audited fixed split')
        print(json.dumps({'validated_cohort': cohort,
                          'thinking': False, 'gold_in_runtime': False}), flush=True)
        if args.action == 'prepare':
            print('Offline preparation passed. No API inference or tokenization sent.')
            return 0

        if not (base / 'summary.json').exists():
            raise RuntimeError('STOP: missing preparation summary')
        if json.loads((base / 'summary.json').read_text())['failed_or_incomplete']:
            execute(project, 'bash', launcher, 'preflight', base)
            execute(project, 'bash', launcher, 'run', base, allow_failed=True)

        reference = OfficialRetriever()
        # Requires a full pass with records for ALL validation notes; stops on partial runs.
        config, cases, original, _, _, failed = load_base(base, reference)
        checked_cohort(config)
        if not usage_summary(base)['accounting_complete']:
            raise RuntimeError('STOP: missing usage or unconfirmed requests; inspect before retrying')
        if failed:
            command = [sys.executable, '-m', 'clh_refinement_recovery.run',
                       '--base-dir', str(base), '--output-dir', str(recovery)]
            execute(project, *command, '--dry-run')
            execute(project, *command, '--preflight-only')
            execute(project, *command)
            summary = json.loads((recovery / 'summary.json').read_text())
            if summary['combined_failed_or_incomplete'] or not summary['accounting_complete']:
                raise RuntimeError('STOP: recovery incomplete; no completed validation claim')
            execute(project, *command, '--report-only', '--evaluate')
            view = recovery / 'combined_canonical'
            resources = json.loads((recovery / 'summary.json').read_text())
        else:
            resources = json.loads((base / 'summary.json').read_text())
            view = build_view(output / 'canonical', config, cases, original, {}, resources, reference)
            if not (view / 'evaluation/evaluation.json').exists():
                execute(project, sys.executable, '-m', 'clh_refinement.evaluate',
                        '--run-dir', view,
                        '--predictions', view / 'evaluation_inputs/canonical_baseline_predictions.json',
                        '--manifest', manifest, '--clh-project-root', project,
                        '--output-dir', view / 'evaluation')

        report_path = view / 'evaluation/evaluation.json'
        report = json.loads(report_path.read_text())
        if report['runtime_config_hash'] != digest(json.loads((view / 'config.json').read_text())):
            raise RuntimeError('STOP: evaluation config does not match the canonical view')
        if not report['complete_inference'] or report['selected_notes'] != 121 or report['partial_admissions']:
            raise RuntimeError('STOP: incomplete validation evaluation')
        differences = [{"unit": r['unit'], "variant": r['variant'], "metric": k,
                        "exact": r[k], "original_clh": r['original_clh_monitor'][k]}
                       for r in report['results'] for k in ('f1_micro', 'f1_macro', 'precision', 'recall')
                       if not math.isclose(r[k], r['original_clh_monitor'][k], rel_tol=1e-5, abs_tol=1e-6)]
        final = {'split': 'validation', 'cohort': cohort, 'completed_notes': 121,
                 'failed_or_incomplete': 0, 'gold_in_runtime': False,
                 'code_policy': 'Same FY2022 format-only normalization for all variants and gold',
                 'recorded_api_tokens_all_attempts': resources['recorded_api_tokens_all_attempts'],
                 'inference_session_seconds_sum': resources['inference_session_seconds_sum'],
                 'accounting_complete': resources['accounting_complete'],
                 'scope': 'Validation refinement plus any status-selected technical recovery; excludes original CLH, development and gold-analysis inference costs.',
                 'four_metrics_match_original_clh': not differences,
                 'metric_universe_differences': differences,
                 'evaluation_file': str(report_path), 'base_dir': str(base),
                 'recovery_dir': str(recovery) if failed else None,
                 'primary_admission_metrics': [r for r in report['results'] if r['unit'] == 'admission']}
        atomic_json(output / 'validation_summary.json', final)
        print(json.dumps(final, indent=2), flush=True)
        return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (RuntimeError, FileNotFoundError, BlockingIOError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
