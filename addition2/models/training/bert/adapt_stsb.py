"""Adapt the STS-B sentence encoder with every integer matrix product using LP."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from run import sha256, write_json
from training.bert.adapt import BertProxy
from training.bert.glue import BertGraph
from training.bert.progressive_lut import LUTGradKernel, build_quant_taps
from training.bert.stsb import score


class Pairs:
    def __init__(self, path, tokenizer):
        data = pq.read_table(path, columns=['sentence1', 'sentence2', 'label']).to_pydict()
        self.labels = np.asarray(data['label'], np.float64)
        self.tokens = tokenizer.encode_batch([s for pair in zip(data['sentence1'], data['sentence2']) for s in pair])

    def feed(self, indices):
        rows = [self.tokens[2*i+j] for i in indices for j in (0, 1)]
        length = max(sum(row.attention_mask) for row in rows)
        return {name: np.asarray([getattr(row, field)[:length] for row in rows], np.int64)
                for name, field in [('input_ids', 'ids'), ('attention_mask', 'attention_mask'),
                                    ('token_type_ids', 'type_ids')]}


def pooling(hidden, mask):
    return F.normalize((hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True), dim=1)


def pair_similarity(embedding):
    return (embedding[::2] * embedding[1::2]).sum(-1)


def evaluate(route, pairs, indices, size, weights=None):
    pred = []
    macs, fp_macs = route.macs, route.float_macs
    total = 0
    for lo in range(0, len(indices), size):
        feed = pairs.feed(indices[lo:lo+size])
        hidden = route.forward(feed, ['last_hidden_state'], weights)['last_hidden_state']
        emb = pooling(torch.from_numpy(hidden), torch.from_numpy(feed['attention_mask']))
        pred.extend(pair_similarity(emb).numpy())
        b, t = feed['input_ids'].shape
        total += b*(t*sum(route.graph.mac_units.values())+route.graph.dynamic_integer_count*route.graph.width*t*t)
    metrics = score(pairs.labels[indices], np.asarray(pred))
    lp = route.macs - macs
    fp = route.float_macs - fp_macs
    return {**metrics, 'lp_mac_count': lp, 'integer_mac_count': total,
            'float_attention_mac_count': fp, 'lp_fraction': lp/total,
            'model_matmul_lp_fraction': lp/(total+fp)}


def run(args):
    torch.set_num_threads(args.threads)
    tokens = Tokenizer.from_file(str(args.tokenizer))
    tokens.enable_truncation(max_length=128)
    tokens.enable_padding(pad_id=0, pad_token='[PAD]')
    train, valid = Pairs(args.train, tokens), Pairs(args.validation, tokens)
    rng = np.random.default_rng(20261219)
    dev, train_ids = np.split(rng.permutation(len(train.labels)), [256])
    official = np.arange(len(valid.labels))
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output/'summary.json'
    report = {'model_sha256': sha256(args.model), 'lp_sha256': sha256(args.table),
              'validation_sha256': sha256(args.validation), 'train_sha256': sha256(args.train),
              'development_rows': dev.tolist(), 'history': [], 'status': 'running'}
    with TemporaryDirectory(dir=args.output) as d:
        graph = BertGraph(args.model, args.library, args.table, Path(d),
                          args.threads, sentence_encoder=True, float_attention=args.float_attention)
        routes = set(graph.routes)|graph.dynamic_routes
        names = [*graph.int_out, *graph.dynamic_out, 'last_hidden_state']
        ref = graph.session(taps=names)
        fx = valid.feed(official[:4])
        exact_custom = graph.session('exact', routes, taps=names)
        actual = exact_custom.forward(fx, names)
        for name, value in ref.forward(fx, names).items():
            np.testing.assert_array_equal(value, actual[name], err_msg=name)
        del exact_custom, ref
        print('Exact parity passed', len(routes), 'integer MatMuls', flush=True)
        teacher = graph.session(taps=[graph.hidden[-1]] if args.lut_grad_library else [])
        model = BertProxy(graph, json.loads(args.config.read_text()))
        names = tuple(dict.fromkeys([*graph.hidden, *model.post_attention, *(p.tap for p in model.nodes.values())]))
        refined = {}
        extra_taps = []
        kernel = None
        if args.lut_grad_library:
            if not args.float_attention or not args.init_adapter:
                raise ValueError('Weight refinement requires FP32 attention and the scale checkpoint')
            torch.set_float32_matmul_precision('highest')
            torch.cuda.set_per_process_memory_fraction(
                12 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
            kernel = LUTGradKernel(args.lut_grad_library, args.table)
            last_layers = tuple(f'/layer.{i}/' for i in range(graph.layers-2, graph.layers))
            refined = {n: p for n, p in model.nodes.items() if any(layer in n for layer in last_layers)}
            for p in refined.values():
                p.enable_weight_training()
                p.code_delta.requires_grad_(True)
            quant_taps, extra_taps = build_quant_taps(graph, refined)
            report['refined_weight_nodes'] = sorted(refined)
        if args.init_adapter:
            with np.load(args.init_adapter) as saved, torch.no_grad():
                for n, p in model.nodes.items():
                    name, scale, _ = graph.initial_scales[n]
                    p.log_gain.copy_(torch.from_numpy(np.log(saved[name] / scale)))
            report['init_adapter_sha256'] = sha256(args.init_adapter)
        all_taps = tuple(dict.fromkeys((*names, *extra_taps)))
        target = graph.session('lp', routes, taps=all_taps, gain=True, mutable=refined)
        for p in model.nodes.values():
            p.log_gain.requires_grad_(True)
        params = [p.log_gain for p in model.nodes.values()]
        groups = [{'params': params, 'lr': .0005 if refined else .002}]
        code_params = [p.code_delta for p in refined.values()]
        if code_params:
            groups.append({'params': code_params, 'lr': .10})
        opt = torch.optim.AdamW(groups, weight_decay=0.)
        params = params + code_params

        def overrides():
            values = weights(model, graph)
            values.update({graph.initializers[n]: p.weight_codes().cpu().numpy() for n, p in refined.items()})
            return values
        report.update(bitwise_parity=True, projection_nodes=len(graph.routes),
                      dynamic_attention_nodes=len(graph.dynamic_routes),
                      fp32_attention_nodes=graph.float_count,
                      selection_metric='pearson' if args.float_attention else 'pearson_plus_spearman')
        report['exact'] = evaluate(teacher, valid, official, args.batch)
        selected = overrides()
        report['full_lp_before'] = evaluate(target, valid, official, args.batch, selected)
        print('Official before', report['exact'], report['full_lp_before'], flush=True)
        best = evaluate(target, train, dev, args.batch, selected)
        report['development_before'] = best
        write_json(path, report)
        for step in range(1, args.steps+1):
            idx = rng.choice(train_ids, args.batch, replace=False)
            feed = train.feed(idx)
            actual = target.forward(feed, all_taps, overrides())
            trace = {k: torch.as_tensor(actual[k], device='cuda') for k in names}
            if kernel:
                kernel.attach(refined, quant_taps, actual)
            mask = torch.as_tensor(feed['attention_mask'], device='cuda')
            x = model(mask, trace)
            if step == 1 and not torch.equal(x, trace['last_hidden_state']):
                raise AssertionError('Proxy changed the real LP forward')
            student = pooling(x, mask)
            gold = torch.as_tensor(train.labels[idx]/5, dtype=torch.float32, device='cuda')
            h = teacher.forward(feed, ['last_hidden_state'])['last_hidden_state']
            exact = pooling(torch.as_tensor(h, device='cuda'), mask)
            sim = F.mse_loss(pair_similarity(student), gold)
            distill = F.mse_loss(pair_similarity(student), pair_similarity(exact))
            align = 1-(student*exact).sum(-1).mean()
            loss = .5*sim+.3*distill+.2*align
            if refined:
                exact_hidden = torch.as_tensor(h, device='cuda')[mask.bool()]
                loss = loss + .15 * F.mse_loss(x[mask.bool()], exact_hidden)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if kernel:
                kernel.detach(refined)
            grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            if step == 1 and not float(grad):
                raise AssertionError('No adaptation gradient')
            opt.step()
            with torch.no_grad():
                for p in params:
                    p.clamp_(-.45, .45)
                for p in code_params:
                    p.clamp_(-8, 8)
            if step % 20 == 0:
                print('Step', step, 'loss', float(loss.detach()), 'gradient', float(grad), flush=True)
            if step % 30 == 0 or step == args.steps:
                candidate = overrides()
                result = evaluate(target, train, dev, args.batch, candidate)
                if args.float_attention:
                    accepted = result['pearson'] > best['pearson']
                else:
                    accepted = result['pearson']+result['spearman'] > best['pearson']+best['spearman']
                if accepted:
                    best, selected = result, candidate
                report['history'].append({'step': step, 'accepted': accepted, **result})
                print('Development', report['history'][-1], flush=True)
                write_json(path, report)
        report['full_lp_sft'] = evaluate(target, valid, official, args.batch, selected)
        np.savez(args.output/'adapter.npz', **selected)
        report['adapter_sha256'] = sha256(args.output/'adapter.npz')
    report['status'] = 'completed'
    write_json(path, report)
    print('Official after SFT', report['full_lp_sft'], flush=True)


def weights(model, graph):
    return {graph.initial_scales[n][0]: graph.initial_scales[n][1]*p.log_gain.detach().exp().cpu().numpy()
            for n,p in model.nodes.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'config', 'tokenizer', 'train', 'validation', 'library', 'table', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--steps', type=int, default=120)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--float-attention', action='store_true',
                        help='Use FP32 dynamic attention for both baseline and LP')
    parser.add_argument('--init-adapter', type=Path)
    parser.add_argument('--lut-grad-library', type=Path)
    run(parser.parse_args())
