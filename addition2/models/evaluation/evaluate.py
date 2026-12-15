"""Explicit entry point for frozen, historical Table IV inference (no SFT)."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TASKS = ['lenet', 'resnet', 'mobile', 'base-sst2', 'large-sst2', 'base-stsb', 'large-stsb']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=TASKS+['all', 'bert'], default='all')
    p.add_argument('--output-root', type=Path, default=HERE.parent/'results/accuracy')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--mode', choices=['baseline','hp','lp','exact'])
    args = p.parse_args()
    tasks = TASKS if args.task == 'all' else TASKS[3:] if args.task == 'bert' else [args.task]
    env = {k: v for k,v in os.environ.items() if k not in {'PYTHONPATH', 'PYTHONHOME'}}
    env.update(OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4',
               APESM_PROJECT_ROOT=str(HERE.parent))
    for task in tasks:
        if task in TASKS[3:]:
            command = [sys.executable, '-uB', str(HERE/'bert.py'), '--task', task]
            for key, option in [('APESM_ORT123_SITE', '--ort123-site'), ('APESM_ORT132_SITE', '--ort132-site'),
                                ('APESM_BERT_LIBRARY', '--library')]:
                if env.get(key):
                    command += [option, env[key]]
        else:
            command = [sys.executable, '-uB', str(HERE/'cnn.py'), task]
        if args.mode:
            if args.mode == 'exact':
                raise SystemExit('Use the original run.py exact diagnostic explicitly; final model modes are baseline/hp/lp.')
            command += ['--mode', args.mode]
        command += ['--output-root', str(args.output_root.resolve())]
        print(' '.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, env=env, check=True)


if __name__ == '__main__':
    main()
