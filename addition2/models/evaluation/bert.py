"""Reproduce the archived Table IV BERT protocols in isolated processes."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
TASKS = ['base-sst2', 'large-sst2', 'base-stsb', 'large-stsb']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=TASKS + ['all'], default='all')
    p.add_argument('--mode', choices=['baseline', 'hp', 'lp'])
    p.add_argument('--output-root', type=Path, default=PROJECT/'results/accuracy')
    p.add_argument('--mobile-store', type=Path, default=Path(os.environ.get('APESM_MOBILE_STORE', str(PROJECT/'assets/reproduction'))))
    p.add_argument('--bert-store', type=Path, default=Path(os.environ.get('APESM_BERT_STORE', str(PROJECT/'assets/reproduction'))))
    p.add_argument('--ort123-site', type=Path)
    p.add_argument('--ort132-site', type=Path)
    p.add_argument('--library', type=Path)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
    local123 = PROJECT/'build/ort123'
    local132 = PROJECT/'build/ort132'
    args.ort123_site = args.ort123_site or (local123 if local123.is_dir() else local123)
    args.ort132_site = args.ort132_site or (local132 if local132.is_dir() else None)
    args.library = args.library or PROJECT/'build/libapesm_onnx_cuda.so'
    manifest = json.loads((PROJECT/'evaluation/bert.json').read_text())
    tasks = TASKS if args.task == 'all' else [args.task]
    modes = [args.mode] if args.mode else ['baseline', 'hp', 'lp']
    cases = [(task, mode, manifest['cases'][task][mode]) for task in tasks for mode in modes]
    if args.dry_run:
        print(json.dumps([dict(task=t, mode=m, **c) for t, m, c in cases], indent=2))
        return
    if args.worker:
        if len(cases) != 1:
            raise SystemExit('Worker requires one task and mode')
        worker(args, *cases[0])
        return
    for task, mode, _case in cases:
        command = [sys.executable, '-uB', str(Path(__file__).resolve()), '--worker', '--task', task,
                   '--mode', mode, '--output-root', str(args.output_root.resolve()),
                   '--mobile-store', str(args.mobile_store), '--bert-store', str(args.bert_store),
                   '--ort123-site', str(args.ort123_site), '--library', str(args.library)]
        if args.ort132_site:
            command += ['--ort132-site', str(args.ort132_site)]
        env = {k: v for k, v in os.environ.items() if k not in {'PYTHONPATH', 'PYTHONHOME'}}
        env.update(OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4',
                   APESM_PROJECT_ROOT=str(PROJECT))
        subprocess.run(command, env=env, check=True)
    for task in tasks:
        scores = {mode: json.loads((args.output_root/task/mode/'results.json').read_text()) for mode in modes}
        target = args.output_root/task/'results.json'
        target.write_text(json.dumps({'status': 'complete', 'task': task,
                                     'protocol': 'table_iv_historical_v1', 'cases': scores}, indent=2)+'\n')


def worker(args, task, mode, case):
    site = args.ort123_site if case['ort_version'] == '1.23.2' else args.ort132_site
    sys.path.insert(0, str(PROJECT))
    if site:
        sys.path.insert(0, str(site.resolve()))
    import onnxruntime as ort
    if ort.__version__ != case['ort_version']:
        raise RuntimeError(f'{task}/{mode} requires ORT {case["ort_version"]}; loaded {ort.__version__} from {ort.__file__}')
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    from training.bert.glue import BertGraph, Samples, evaluate
    from training.bert.adapt_stsb import Pairs, evaluate as pair_evaluate
    from training.bert.frozen_inference import restore_historical_stsb
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    roots = {'project': str(PROJECT), 'mobile_store': str(args.mobile_store), 'bert_store': str(args.bert_store)}
    paths = {k: Path(case[k].format(**roots)) for k in ['model', 'tokenizer', 'validation']}
    if case.get('adapter'):
        paths['adapter'] = Path(case['adapter'].format(**roots))
    paths['table'] = PROJECT/'build/lut'/('hp.bin' if mode == 'hp' else 'lp.bin')
    paths['library'] = args.library
    hashes = {k: digest(v) for k, v in paths.items()}
    for name in ['model', 'tokenizer', 'validation', 'table', 'adapter']:
        if case.get(name+'_sha256') and hashes.get(name) != case[name+'_sha256']:
            raise ValueError(f'Frozen {name} SHA256 mismatch: {paths[name]}')
    sentence = task == 'base-stsb'
    if sentence:
        tok = Tokenizer.from_file(str(paths['tokenizer']))
        tok.enable_truncation(max_length=128)
        tok.enable_padding(pad_id=0, pad_token='[PAD]')
        samples = Pairs(paths['validation'], tok)
    else:
        samples = Samples(task.split('-')[1], paths['validation'], paths['tokenizer'], 128)
    expected_count = 872 if task.endswith('sst2') else 1500
    if len(samples.labels) != expected_count:
        raise ValueError('Wrong validation sample count')
    out = args.output_root/task/mode
    out.mkdir(parents=True, exist_ok=True)
    graph = BertGraph(paths['model'], paths['library'], paths['table'], out, 8,
                      sentence_encoder=sentence, float_attention=sentence)
    restoration = None
    if 'adapter' in paths:
        with np.load(paths['adapter']) as z:
            restoration = restore_historical_stsb(graph, {k: z[k].copy() for k in z.files})
    if graph.dynamic_routes:
        raise ValueError('Dynamic attention must remain FP32')
    route = graph.session('baseline' if mode == 'baseline' else 'lp')
    batch = case['batch_size']
    score = pair_evaluate(route, samples, np.arange(expected_count), batch) if sentence else evaluate(route, samples, batch)
    metric = 'accuracy' if task.endswith('sst2') else 'pearson'
    quantum = Decimal('.01') if metric == 'accuracy' else Decimal('.0001')
    scale = 100 if metric == 'accuracy' else 1
    rounded = lambda v: Decimal(str(v*scale)).quantize(quantum, rounding=ROUND_HALF_UP)
    match = rounded(score[metric]) == rounded(case['expected_metric'])
    result = {'status': 'complete', 'task': task, 'mode': mode, 'metric': metric,
              'metrics': score, 'expected_metric': case['expected_metric'],
              'matches_table_at_display_precision': match, 'batch_size': batch, 'max_length': 128,
              'host': os.uname().nodename, 'protocol': 'table_iv_historical_v1',
              'paths': {k: str(v.resolve()) for k,v in paths.items()}, 'sha256': hashes,
              'ort_version': ort.__version__, 'ort_file': ort.__file__,
              'python': sys.version, 'numpy_version': np.__version__, 'torch_version': torch.__version__,
              'integer_projections': len(graph.routes), 'fp32_attention': graph.float_count,
              'restoration': restoration, 'script_sha256': digest(Path(__file__)),
              'manifest_sha256': digest(PROJECT/'evaluation/bert.json')}
    (out/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(task, mode, score[metric], 'MATCH' if match else 'DIFFERENT', flush=True)
    if not match:
        raise SystemExit('Score differs from archived table; raw result preserved, no checkpoint selection.')


if __name__ == '__main__':
    main()
