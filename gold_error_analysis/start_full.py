"""Initialize a fresh full-development run using an existing v2 run's settings."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from .data import atomic_json
from .run import DEFAULTS, METHOD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--run', action='store_true', help='Start inference only after preflight succeeds')
    args = parser.parse_args()
    os.umask(0o077)
    previous = args.previous_run.resolve()
    prior = json.loads((previous / 'config.json').read_text())
    if prior.get('method') not in {'gold_informed_known_difference_classification_v2_icd2022', METHOD}:
        parser.error('Expected an existing v2 or v2.1 gold-informed run')
    settings = prior['settings']
    if set(settings) - set(DEFAULTS):
        parser.error('Previous run has unsupported settings; inspect rather than silently dropping them')
    if args.output_dir:
        output = args.output_dir.resolve()
        if output.exists() and any(output.iterdir()):
            parser.error('Use a new, empty output directory; previous results are never overwritten')
        output.mkdir(parents=True, exist_ok=True, mode=0o700)
    else:
        output = Path(tempfile.mkdtemp(prefix='clh_gold_error_development_v2_1_icd2022_', dir=previous.parent))
    atomic_json(output / 'launch_source.json', {'previous_config': str(previous / 'config.json'),
                'method': METHOD, 'scope': 'all development; no prior inference results or usage copied'})
    initialize = [sys.executable, '-m', 'gold_error_analysis.run', '--output-dir', str(output), '--all-development']
    for key, value in settings.items():
        if key in {'all_development', 'admission_ids', 'limit'} or value is None:
            continue
        initialize.extend(['--' + key.replace('_', '-'), str(value)])
    print(f'New full-run directory: {output}', flush=True)
    result = subprocess.run(initialize + ['--dry-run'])
    if result.returncode:
        return result.returncode
    (output.parent / 'clh_gold_error_development_v2_1_icd2022_latest.txt').write_text(str(output) + '\n')
    resume = [sys.executable, '-u', '-m', 'gold_error_analysis.run', '--output-dir', str(output)]
    result = subprocess.run(resume + ['--preflight-only'])
    if result.returncode:
        print('Preflight did not pass. Full inference was not started; inspect preflight_plan.json.', flush=True)
        return result.returncode
    if args.run:
        return subprocess.run(resume).returncode
    print('Preflight passed. Start inference with:\n' + shlex.join(resume), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
