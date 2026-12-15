"""Screen APESM-LP routes on the pinned, quantized ResNet-50 graph."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys
from time import monotonic

import numpy as np
import onnx
from onnx import helper

ROOT = Path(os.environ.get('APESM_PROJECT_ROOT', Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from drivers import resnet50
from kernels.native import Counter
from resnet_cuda import conv_library, open_session
from run import Run, sha256, write_json


def inventory(model):
    graph = model.graph
    shapes = {graph.input[0].name: (3, 224, 224)}
    initializers = {v.name: v for v in graph.initializer}
    stages = defaultdict(set)
    macs = {}
    for n in graph.node:
        if n.op_type in ('QuantizeLinear', 'QLinearAdd') and n.input[0] in shapes:
            shapes[n.output[0]] = shapes[n.input[0]]
        if n.op_type == 'MaxPool':
            cin, h, w = shapes[n.input[0]]
            shapes[n.output[0]] = (cin, (h + 2 - 3) // 2 + 1, (w + 2 - 3) // 2 + 1)
        if n.op_type != resnet50.OP:
            continue
        m = re.search(r'_stage([1-4])_conv(\d+)_fwd', n.name)
        scope = f'conv{int(m[1])+1}_x' if m else 'conv1'
        stages[scope].add(n.name)
        if m and int(m[2]) == 3:
            stages['shortcuts'].add(n.name)
        cout, cin, kh, kw = initializers[n.input[3]].dims
        ic, h, w = shapes[n.input[0]]
        attr = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        sh, sw = attr['strides']
        pt, pl, pb, pr = attr['pads']
        oh, ow = (h + pt + pb - kh) // sh + 1, (w + pl + pr - kw) // sw + 1
        if ic != cin or attr['group'] != 1 or attr['dilations'] != [1, 1]:
            raise ValueError('Unexpected group, dilation, or convolution dimension')
        shapes[n.output[0]] = (cout, oh, ow)
        macs[n.name] = int(cin * kh * kw * cout * oh * ow)
    check = {n: len(v) for n, v in stages.items()}
    if check != {'conv1': 1, 'conv2_x': 10, 'conv3_x': 13, 'conv4_x': 19, 'conv5_x': 10, 'shortcuts': 4}:
        raise ValueError(f'Unexpected ResNet topology: {check}')
    return {n: sorted(v) for n,v in stages.items()}, macs


def routed(source, modes, table, threads, out):
    model = onnx.load(source)
    if modes:
        model.opset_import.append(helper.make_opsetid('apesm', 1))
    available = {n.name for n in model.graph.node if n.op_type == resnet50.OP}
    if not set(modes) <= available:
        raise ValueError('Unknown QLinearConv in the route')
    for n in model.graph.node:
        if n.name in modes:
            if n.op_type != resnet50.OP:
                raise ValueError('Route must select only QLinearConv')
            n.domain, n.op_type = 'apesm', 'QConvU8'
            n.attribute.extend([helper.make_attribute('apesm_table', str(table) if modes[n.name] else ''),
                                helper.make_attribute('apesm_threads', threads)])
    onnx.save(model, out)
    return out


def balanced(samples, count, seed):
    bins = defaultdict(list)
    for row in samples:
        bins[row[1]].append(row)
    rng = np.random.default_rng(seed)
    return sorted([group[i] for group in bins.values() for i in rng.permutation(len(group))[:count]])


def evaluate(sessions, rows, counter, counts, batch_size, observe=None):
    hits = dict.fromkeys(sessions, 0)
    start = monotonic()
    for start_idx in range(0, len(rows), batch_size):
        batch = rows[start_idx:start_idx+batch_size]
        pixels = np.concatenate([resnet50.input_image(path) for path, _ in batch])
        labels = np.asarray([k for _, k in batch])
        outputs = {}
        for name, session in sessions.items():
            counter.reset()
            logits, = session.run([resnet50.OUTPUT], {'data': pixels})
            if counter.calls() != counts[name]:
                raise AssertionError(f'{name}: expected {counts[name]} convolutions per batch, got {counter.calls()}')
            hits[name] += int(np.count_nonzero(logits.argmax(1) == labels))
            if observe:
                outputs[name] = logits
        if observe:
            observe(labels, outputs)
        done = start_idx + len(batch)
        if done % 128 == 0 or done == len(rows):
            print(f'Images {done}/{len(rows)} ({monotonic()-start:.1f}s)', flush=True)
    return {n: {'count': len(rows), 'correct': k, 'top1': k / len(rows)} for n,k in hits.items()}


def run(args):
    start_time = monotonic()
    argv = json.loads((ROOT / 'models.json').read_text())
    manifest = next(x for x in argv['models'] if x['name'] == 'ResNet-50')
    ctx = Run(manifest, args.output, ROOT / 'build/lut', False, args.threads)
    original = ctx.asset('model')
    if sha256(original) != manifest['sha256']:
        raise ValueError('ImageNet checkpoint differs from the manifest')
    table = ctx.tables / 'lp.bin'
    table_hash = sha256(table)
    table_manifest = json.loads((ctx.tables / 'manifest.json').read_text())
    if table_hash != table_manifest['tables']['lp.bin']:
        raise ValueError('LP lookup table differs from the RTL manifest')
    args.output.mkdir(exist_ok=False, parents=True)
    stages, macs = inventory(onnx.load(original))
    all_lp = set(macs)
    total_macs = sum(macs.values())
    variants = {'baseline': set(), 'all_lp': all_lp, 'conv1_exact': all_lp - set(stages['conv1']),
                'shortcuts_exact': all_lp - set(stages['shortcuts'])}
    prefix = set()
    for name in ('conv2_x', 'conv3_x', 'conv4_x', 'conv5_x'):
        current = set(stages[name])
        prefix |= current
        variants[name + '_only_lp'] = current
        variants[name + '_exact'] = all_lp - current
        if name in ('conv3_x','conv4_x'):
            variants['through_' + name + '_lp'] = set(prefix)
    summary = {'status': 'preflight', 'checkpoint_sha256': sha256(original), 'lp_sha256': table_hash,
               'stages': stages, 'total_conv_macs': total_macs, 'runner_sha256': sha256(Path(__file__)),
               'routes': {n: {'lp_layers': sorted(v), 'lp_mac_share': sum(macs[i] for i in v)/total_macs}
                          for n,v in variants.items()}}
    result_path = args.output / 'summary.json'
    write_json(result_path, summary)
    library = args.library or conv_library(args.output, args.nvcc, args.arch)
    counter = Counter(library)
    samples = resnet50.dataset(ctx, manifest['samples'])
    dry = [samples[17], samples[len(samples)//2]]
    data = np.concatenate([resnet50.input_image(p) for p,_ in dry])
    feeds = {'data': data}
    baseline = open_session(original, args.threads)
    check_onnx = routed(original, dict.fromkeys(all_lp, False), table, args.threads, args.output / 'exact-check.onnx')
    exact_ck = open_session(check_onnx, args.threads, library)
    want, = baseline.run([resnet50.OUTPUT], feeds)
    got, = exact_ck.run([resnet50.OUTPUT], feeds)
    if counter.calls() != 53 or not np.array_equal(want, got):
        raise AssertionError(f'Quantized exact CUDA did not reproduce native logits: {counter.calls()} calls')
    del exact_ck
    print('Native exact / CUDA exact logit parity passed on batch of two', flush=True)
    rows = dry if args.smoke else balanced(samples, args.per_class, args.seed)
    summary['screen_sample_ids'] = [str(p.relative_to(ctx.asset('dataset'))) for p, _ in rows]
    summary['status'] = 'screening'
    write_json(result_path, summary)
    
    def session(name):
        if name == 'baseline':
            return baseline
        model = routed(original, dict.fromkeys(variants[name], True), table, args.threads, args.output / f'{name}.onnx')
        return open_session(model, args.threads, library)

    counts = {k: len(v) for k,v in variants.items()}
    if args.smoke:
        counts = {k:counts[k] for k in ('baseline','all_lp','conv1_exact','shortcuts_exact')}
    result = evaluate({k:session(k) for k in counts}, rows, counter, counts, args.batch)
    summary['screen'] = result
    summary['drop_points'] = {k:100*(result['baseline']['top1']-v['top1']) for k,v in result.items()}
    summary['status'] = 'smoke_passed' if args.smoke else 'completed'
    summary['seconds'] = monotonic() - start_time
    write_json(result_path, summary)
    print(json.dumps(summary['drop_points'], indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--library', type=Path)
    p.add_argument('--nvcc', default='/usr/local/cuda/bin/nvcc')
    p.add_argument('--arch', default='sm_120')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--per-class', type=int, default=2)
    p.add_argument('--seed', type=int, default=20261123)
    p.add_argument('--smoke', action='store_true')
    run(p.parse_args())
