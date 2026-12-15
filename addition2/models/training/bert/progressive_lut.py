"""Progressive block-by-block LP-LUT feature reconstruction for BERT-Large."""
import argparse
import ctypes
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from onnx import numpy_helper
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from run import sha256, write_json
from training.bert.adapt import BertProxy
from training.bert.glue import BertGraph, HEAD, Samples, evaluate


class LUTGradKernel:
    """Wrap real finite-difference LUT gradients instead of exact-multiply STE slopes."""

    def __init__(self, library_path, table_path, radius=4):
        self.lib = ctypes.CDLL(str(library_path))
        self.fn = self.lib.apesm_lp_weight_gradient
        self.fn.argtypes = (
            [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        )
        self.fn.restype = ctypes.c_int
        self.lut = torch.from_numpy(np.fromfile(table_path, dtype='<u2').reshape(256, 256)).to('cuda')
        self.radius = radius

    def attach(self, nodes, qtaps, trace):
        for name, proj in nodes.items():
            qx_n, xs_n, xz_n = qtaps[name]
            act_q = torch.as_tensor(trace[qx_n], device='cuda').reshape(-1, proj.proxy.shape[0]).contiguous()
            w_q = proj.weight_codes().contiguous()
            za_i = int(np.asarray(trace[xz_n]).item())
            weight_zero = proj.zero_point.reshape(-1)
            if weight_zero.numel() > 1 and not torch.all(weight_zero == weight_zero[0]).item():
                raise ValueError(f'LP gradient requires a shared weight zero point: {name}')
            zw_i = int(weight_zero[0].item())
            xs_f = float(np.asarray(trace[xs_n]).item())

            def bw(g_up, proj=proj, act_q=act_q, w_q=w_q, za_i=za_i, zw_i=zw_i, xs_f=xs_f):
                k_d, c_d = w_q.shape
                g2 = g_up.reshape(-1, c_d).contiguous()
                out = torch.empty((k_d, c_d), device='cuda', dtype=torch.float32)
                rc = self.fn(
                    act_q.data_ptr(), w_q.data_ptr(), g2.data_ptr(), self.lut.data_ptr(), out.data_ptr(),
                    act_q.shape[0], k_d, c_d, za_i, zw_i, xs_f, self.radius,
                    torch.cuda.current_stream().cuda_stream,
                )
                if rc:
                    raise RuntimeError(f'apesm_lp_weight_gradient failed with code {rc}')
                return out / proj.base_scale

            proj.weight_gradient = bw

    @staticmethod
    def detach(nodes):
        for proj in nodes.values():
            proj.weight_gradient = None


def build_quant_taps(graph, node_names):
    producers = {o: node for node in graph.base.graph.node for o in node.output}
    qtaps, extra = {}, []
    for node in graph.base.graph.node:
        if node.name in node_names:
            qx, xz = node.input[0], node.input[2]
            xs = producers[qx].output[1]
            qtaps[node.name] = (qx, xs, xz)
            extra.extend((qx, xs, xz))
    return qtaps, extra


def apply_saved_params(graph, params):
    for k, v in params.items():
        if k in graph.tensors:
            graph.tensors[k].CopyFrom(numpy_helper.from_array(v, k))
    for node, (name, scale, width) in graph.initial_scales.items():
        if name in params:
            restored = np.broadcast_to(params[name], scale.shape).astype(np.float32, copy=True)
            graph.initial_scales[node] = (name, restored, width)


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(12 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    args.output.mkdir(parents=True, exist_ok=False)

    config = json.loads(args.config.read_text())
    if args.sentence_encoder:
        if args.task != 'stsb':
            raise ValueError('Sentence encoder mode requires STS-B')
        from training.bert.adapt_stsb import Pairs, evaluate as evaluate_pairs, pooling, pair_similarity
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer.enable_truncation(max_length=args.max_length)
        tokenizer.enable_padding(pad_id=0, pad_token='[PAD]')
        train_set, valid_set = Pairs(args.train, tokenizer), Pairs(args.validation, tokenizer)

        def score_route(route, dataset, size, indices=None, overrides=None):
            rows = np.arange(len(dataset.labels)) if indices is None else indices
            return evaluate_pairs(route, dataset, rows, size, overrides)
    else:
        train_set = Samples(args.task, args.train, args.tokenizer, args.max_length)
        valid_set = Samples(args.task, args.validation, args.tokenizer, args.max_length)
        score_route = evaluate
    regression = args.task == 'stsb'

    rng = np.random.default_rng(20261219)
    order = rng.permutation(len(train_set.labels))
    dev_ids = order[:min(args.development_size, len(order) // 5)]
    probe_ids = dev_ids[:64]
    train_pool = order[len(dev_ids):]

    kernel = LUTGradKernel(args.lut_grad_library, args.table, args.lut_grad_radius)
    report = {
        'status': 'running',
        'task': args.task,
        'model_sha256': sha256(args.model),
        'lp_sha256': sha256(args.table),
        'steps_per_stage': args.steps_per_stage,
        'head_steps': args.head_steps,
        'block_size': args.block_size,
        'lut_grad_radius': args.lut_grad_radius,
        'stages': [],
    }
    summary_path = args.output / 'summary.json'
    accumulated_params = {}

    with TemporaryDirectory(dir=args.output) as tmp:
        work = Path(tmp)

        def make_graph():
            return BertGraph(args.model, args.library, args.table, work, args.threads,
                             sentence_encoder=args.sentence_encoder, float_attention=args.sentence_encoder)

        ref_graph = make_graph()
        report.update(projection_nodes=len(ref_graph.routes), fp32_attention_nodes=ref_graph.float_count)
        if args.init_adapter:
            with np.load(args.init_adapter) as init_ad:
                accumulated_params = {k: init_ad[k].copy() for k in init_ad.files}
                report['init_adapter_sha256'] = sha256(args.init_adapter)

        exact_taps = list(ref_graph.hidden[1:])
        if not args.sentence_encoder:
            exact_taps.append('logits')
        exact_sess = ref_graph.session(taps=exact_taps)
        report['exact_official'] = score_route(exact_sess, valid_set, args.batch_size)
        print('Exact official:', report['exact_official'], flush=True)
        write_json(summary_path, report)

        train_rng = np.random.default_rng(args.train_seed)
        layers = ref_graph.layers
        blocks = [(i, min(i + args.block_size, layers)) for i in range(0, layers, args.block_size)]
        active_route = set()
        if args.start_block > 0:
            for lo, hi in blocks[:args.start_block]:
                active_route |= {n for n in ref_graph.routes if any(f'/layer.{i}/' in n for i in range(lo, hi))}

        # Align encoder features progressively from shallow to deep layers.
        for idx_blk, (lo, hi) in enumerate(blocks[args.start_block:], args.start_block + 1):
            stage_nodes = {n for n in ref_graph.routes if any(f'/layer.{i}/' in n for i in range(lo, hi))}
            active_route |= stage_nodes

            g = make_graph()
            apply_saved_params(g, accumulated_params)
            model = BertProxy(g, config)
            model.freeze()
            if 'classifier' in model.head:
                model.head['classifier'].code_delta.requires_grad_(False)

            stage_projs = {}
            norms, biases = {}, {}
            for n in sorted(stage_nodes):
                p = model.nodes[n]
                p.enable_weight_training()
                p.code_delta.requires_grad_(True)
                p.log_gain.requires_grad_(True)
                p.bias = torch.nn.Parameter(p.bias.detach().clone())
                biases[p.bias_name] = p.bias
                stage_projs[n] = p
            for i in range(lo, hi):
                for key, mod in [('attention.output', model.attn_norm[i]), ('output', model.layer_norm[i])]:
                    mod.weight.requires_grad_(True)
                    mod.bias.requires_grad_(True)
                    prefix = '' if args.sentence_encoder else 'bert.'
                    norms[f'{prefix}encoder.layer.{i}.{key}.LayerNorm.weight'] = mod.weight
                    norms[f'{prefix}encoder.layer.{i}.{key}.LayerNorm.bias'] = mod.bias

            qtaps, extra_taps = build_quant_taps(g, stage_nodes)
            h_targets = g.hidden[lo + 1: hi + 1]
            trace_taps = tuple(dict.fromkeys([
                g.hidden[lo], *g.hidden[lo + 1: hi + 1],
                *(model.post_attention[i] for i in range(lo, hi)),
                *(p.tap for p in stage_projs.values()),
            ]))
            all_taps = tuple(dict.fromkeys([*trace_taps, *extra_taps]))
            target = g.session(
                'lp', route=active_route, taps=all_taps, gain=True,
                mutable=stage_nodes, parameters={**norms, **biases},
            )

            def current_overrides():
                ov = {g.initial_scales[n][0]: g.initial_scales[n][1] * p.log_gain.detach().cpu().exp().numpy()
                      for n, p in stage_projs.items()}
                ov.update({g.initializers[n]: p.weight_codes().cpu().numpy() for n, p in stage_projs.items()})
                ov.update({k: p.detach().cpu().numpy().copy() for k, p in {**norms, **biases}.items()})
                return ov

            def probe_rmse(ov):
                ref_e, err_e = np.zeros(hi - lo), np.zeros(hi - lo)
                for start in range(0, len(probe_ids), args.batch_size):
                    f = train_set.feed(probe_ids[start:start + args.batch_size])
                    m = f['attention_mask'].astype(bool)
                    r0 = exact_sess.forward(f, h_targets)
                    r1 = target.forward(f, h_targets, ov)
                    for j, hn in enumerate(h_targets):
                        e = r0[hn][m].astype(np.float64)
                        x = r1[hn][m].astype(np.float64)
                        ref_e[j] += np.square(e).sum()
                        err_e[j] += np.square(x - e).sum()
                return [float(np.sqrt(err_e[j] / ref_e[j])) for j in range(hi - lo)]

            before_rmse = probe_rmse(current_overrides())
            best_score = before_rmse[-1]
            best_ov = current_overrides()

            opt = torch.optim.AdamW([
                {'params': [p.code_delta for p in stage_projs.values()], 'lr': args.code_lr},
                {'params': [p.log_gain for p in stage_projs.values()], 'lr': 0.002},
                {'params': list(norms.values()) + list(biases.values()), 'lr': 0.001},
            ], weight_decay=0.)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps_per_stage, eta_min=args.code_lr * 0.05)

            layer_weights = torch.linspace(1.0, 2.0, hi - lo, device='cuda')
            layer_weights = layer_weights / layer_weights.sum()

            for step in range(1, args.steps_per_stage + 1):
                batch = train_rng.choice(train_pool, args.batch_size, replace=False)
                feed = train_set.feed(batch)
                true = target.forward(feed, all_taps, current_overrides())
                trace = {k: torch.as_tensor(true[k], device='cuda') for k in trace_taps}
                kernel.attach(stage_projs, qtaps, true)
                ex_v = exact_sess.forward(feed, h_targets)
                mask = torch.as_tensor(feed['attention_mask'], device='cuda')
                b, t = mask.shape
                x = trace[g.hidden[lo]]
                errs = []
                for idx_l, i in enumerate(range(lo, hi)):
                    p, an, ln = model.layers[i], model.attn_norm[i], model.layer_norm[i]
                    q, k, v = [p[j](x, trace).view(b, t, model.heads, model.head_width).transpose(1, 2) for j in ('q', 'k', 'v')]
                    att = (q @ k.transpose(-1, -2)) * (model.head_width ** -0.5)
                    pr = F.softmax(att.masked_fill(mask[:, None, None, :] == 0, -1e9), dim=-1)
                    out_a = (pr @ v).transpose(1, 2).reshape(b, t, model.width)
                    att_out = an(x + p['o'](out_a, trace))
                    x = trace[model.post_attention[i]] + (att_out - att_out.detach())
                    ffn_out = ln(x + p['down'](F.gelu(p['up'](x, trace)), trace))
                    x = trace[model.hidden[i + 1]] + (ffn_out - ffn_out.detach())
                    if step == 1 and idx_l == 0 and not torch.equal(x, trace[model.hidden[i + 1]]):
                        raise AssertionError(f'Proxy changed forward output at layer {i + 1}')
                    want = torch.as_tensor(ex_v[h_targets[idx_l]], device='cuda')
                    rel = F.mse_loss(x[mask.bool()], want[mask.bool()]) / want[mask.bool()].square().mean().clamp_min(1e-6)
                    if args.sentence_encoder:
                        student, teacher = pooling(x, mask), pooling(want, mask)
                    else:
                        student, teacher = x[:, 0], want[:, 0]
                    cosine_error = 1.0 - F.cosine_similarity(student, teacher, dim=-1).mean()
                    errs.append(rel + 0.15 * cosine_error)
                loss = (torch.stack(errs) * layer_weights).sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                kernel.detach(stage_projs)
                opt.step()
                sched.step()
                with torch.no_grad():
                    for p in stage_projs.values():
                        p.code_delta.clamp_(-16, 16)
                        p.log_gain.clamp_(-0.45, 0.45)
                if step % 40 == 0 or step == args.steps_per_stage:
                    ov = current_overrides()
                    cur_rmse = probe_rmse(ov)
                    acc_flag = cur_rmse[-1] < best_score
                    if acc_flag:
                        best_score = cur_rmse[-1]
                        best_ov = ov
                    print(f'Block L{lo+1:02d}-{hi:02d} step {step:3d} loss={float(loss.detach()):.4f} rmse={[round(r,4) for r in cur_rmse]} best={acc_flag}', flush=True)

            accumulated_params.update(best_ov)
            np.savez(args.output / f'stage-L{lo+1:02d}-{hi:02d}.npz', **accumulated_params)
            off_stage = None
            if (not args.sentence_encoder and args.eval_stage_every > 0
                    and (idx_blk % args.eval_stage_every == 0 or idx_blk == len(blocks))):
                off_stage = evaluate(target, valid_set, args.batch_size, overrides=best_ov)
            stage_info = {
                'stage': f'L{lo+1:02d}-{hi:02d}',
                'rmse_before': before_rmse,
                'rmse_after': probe_rmse(best_ov),
                'official_cumulative_lp': off_stage,
            }
            report['stages'].append(stage_info)
            print(f'==> Finished L{lo+1:02d}-{hi:02d}: official_cumulative={off_stage}', flush=True)
            write_json(summary_path, report)

        if args.sentence_encoder:
            assert active_route == set(ref_graph.routes)
            graph = make_graph()
            apply_saved_params(graph, accumulated_params)
            model = BertProxy(graph, config)
            tail = {n: p for n, p in model.nodes.items()
                    if any(f'/layer.{i}/' in n for i in range(layers - args.block_size, layers))}
            gains = [p.log_gain.requires_grad_(True) for p in tail.values()]
            opt = torch.optim.AdamW(gains, lr=.001, weight_decay=0.)
            taps = tuple(dict.fromkeys([*graph.hidden, *model.post_attention,
                                        *(p.tap for p in model.nodes.values())]))
            route = graph.session('lp', active_route, taps=taps, gain=True)

            def task_overrides():
                return {graph.initial_scales[n][0]:
                        graph.initial_scales[n][1] * p.log_gain.detach().exp().cpu().numpy()
                        for n, p in tail.items()}

            before = task_overrides()
            report['official_after_blocks'] = score_route(route, valid_set, args.batch_size, overrides=before)
            best = score_route(route, train_set, args.batch_size, dev_ids, before)['pearson']
            selected = before
            report['task_history'] = []
            for step in range(1, args.head_steps + 1):
                ids = train_rng.choice(train_pool, args.batch_size, replace=False)
                feed = train_set.feed(ids)
                trace = {n: torch.as_tensor(x, device='cuda')
                         for n, x in route.forward(feed, taps, task_overrides()).items()}
                mask = torch.as_tensor(feed['attention_mask'], device='cuda')
                hidden = model(mask, trace)
                if step == 1 and not torch.equal(hidden, trace['last_hidden_state']):
                    raise AssertionError('Sentence proxy changed LP forward')
                exact = exact_sess.forward(feed, ['last_hidden_state'])['last_hidden_state']
                student = pooling(hidden, mask)
                teacher = pooling(torch.as_tensor(exact, device='cuda'), mask)
                pred = pair_similarity(student)
                y = torch.as_tensor(train_set.labels[ids] / 5, dtype=torch.float32, device='cuda')
                loss = (.5 * F.mse_loss(pred, y)
                        + .3 * F.mse_loss(pred, pair_similarity(teacher))
                        + .2 * (1 - (student * teacher).sum(-1).mean()))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    for gain in gains:
                        gain.clamp_(-.45, .45)
                if step % 30 == 0 or step == args.head_steps:
                    candidate = task_overrides()
                    pearson = score_route(route, train_set, args.batch_size, dev_ids, candidate)['pearson']
                    accepted = pearson > best
                    if accepted:
                        best, selected = pearson, candidate
                    report['task_history'].append(dict(step=step, pearson=pearson, accepted=accepted))
                    print('Sentence task', report['task_history'][-1], flush=True)
                    write_json(summary_path, report)
            accumulated_params.update(selected)
            report['final_official_all_lp'] = score_route(route, valid_set, args.batch_size, overrides=selected)
            adapter = args.output / 'all_lp-adapter.npz'
            np.savez(adapter, **accumulated_params)
            report.update(status='completed', adapter_sha256=sha256(adapter))
            write_json(summary_path, report)
            print('FINAL OFFICIAL ALL-LP:', report['final_official_all_lp'], flush=True)
            return

        # Adapt the task head and final encoder layers with every quantized projection enabled.
        all_route = set(ref_graph.routes)
        assert len(all_route) == 6 * layers + 2
        g = BertGraph(args.model, args.library, args.table, work, args.threads)
        apply_saved_params(g, accumulated_params)
        model = BertProxy(g, config)
        model.freeze()

        head_nodes = {n for n, k in g.routes.items() if k in {'pooler', 'classifier'}}
        # Train the final FFN/attention affine parameters, LayerNorm, and task head.
        tail_start = max(0, layers - 8)
        tail_nodes = {n for n in g.routes if any(f'/layer.{i}/' in n for i in range(tail_start, layers))}
        tail_affine = head_nodes | tail_nodes
        head_projs = {}
        norms, biases = {}, {}
        for n in sorted(tail_affine):
            p = model.nodes[n]
            p.log_gain.requires_grad_(True)
            if n != next(k for k, v in g.routes.items() if v == 'classifier'):
                p.bias = torch.nn.Parameter(p.bias.detach().clone())
                biases[p.bias_name] = p.bias
            if n in head_nodes:
                p.enable_weight_training()
                p.code_delta.requires_grad_(True)
                head_projs[n] = p
        start_cls_bias = model.head['classifier'].bias.detach().clone()
        cls_bias_delta = torch.nn.Parameter(torch.zeros_like(start_cls_bias))
        for i in range(tail_start, layers):
            for key, mod in [('attention.output', model.attn_norm[i]), ('output', model.layer_norm[i])]:
                mod.weight.requires_grad_(True)
                mod.bias.requires_grad_(True)
                norms[f'bert.encoder.layer.{i}.{key}.LayerNorm.weight'] = mod.weight
                norms[f'bert.encoder.layer.{i}.{key}.LayerNorm.bias'] = mod.bias

        qtaps, extra_taps = build_quant_taps(g, head_nodes)
        trace_taps = tuple(dict.fromkeys([
            g.hidden[tail_start], *g.hidden[tail_start + 1:],
            *(model.post_attention[i] for i in range(tail_start, layers)),
            *(model.nodes[n].tap for n in tail_affine),
        ]))
        all_taps = tuple(dict.fromkeys(['logits', *trace_taps, *extra_taps]))
        target = g.session(
            'lp', route=all_route, taps=all_taps, gain=True,
            mutable=head_nodes, parameters={**norms, **biases, 'classifier.bias': model.head['classifier'].bias},
        )

        def head_overrides():
            ov = {g.initial_scales[n][0]: g.initial_scales[n][1] * model.nodes[n].log_gain.detach().cpu().exp().numpy()
                  for n in tail_affine}
            ov.update({g.initializers[n]: p.weight_codes().cpu().numpy() for n, p in head_projs.items()})
            ov.update({k: p.detach().cpu().numpy().copy() for k, p in {**norms, **biases}.items()})
            ov['classifier.bias'] = (start_cls_bias + cls_bias_delta.detach()).cpu().numpy()
            return ov

        def rank_dev(m):
            return (m['pearson'] + m['spearman'],) if regression else (m['accuracy'], m['mcc'], -m['mean_nll'])

        dev_before = evaluate(target, train_set, args.batch_size, dev_ids, head_overrides())
        best_rank = rank_dev(dev_before)
        best_head_ov = head_overrides()

        opt = torch.optim.AdamW([
            {'params': [p.code_delta for p in head_projs.values()], 'lr': 0.08},
            {'params': [model.nodes[n].log_gain for n in tail_affine], 'lr': 0.002},
            {'params': list(norms.values()) + list(biases.values()) + [cls_bias_delta], 'lr': 0.001},
        ], weight_decay=0.)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.head_steps, eta_min=0.0)

        for step in range(1, args.head_steps + 1):
            batch = train_rng.choice(train_pool, args.batch_size, replace=False)
            feed = train_set.feed(batch)
            true = target.forward(feed, all_taps, head_overrides())
            trace = {k: torch.as_tensor(true[k], device='cuda') for k in trace_taps}
            trace['logits'] = torch.as_tensor(true['logits'], device='cuda')
            kernel.attach(head_projs, qtaps, true)
            ex_v = exact_sess.forward(feed, [HEAD, 'logits'])
            mask = torch.as_tensor(feed['attention_mask'], device='cuda')
            b, t = mask.shape
            x = trace[g.hidden[layers - 8]]
            for i in range(layers - 8, layers):
                p, an, ln = model.layers[i], model.attn_norm[i], model.layer_norm[i]
                q, k, v = [p[j](x, trace).view(b, t, model.heads, model.head_width).transpose(1, 2) for j in ('q', 'k', 'v')]
                att = (q @ k.transpose(-1, -2)) * (model.head_width ** -0.5)
                pr = F.softmax(att.masked_fill(mask[:, None, None, :] == 0, -1e9), dim=-1)
                out_a = (pr @ v).transpose(1, 2).reshape(b, t, model.width)
                att_out = an(x + p['o'](out_a, trace))
                x = trace[model.post_attention[i]] + (att_out - att_out.detach())
                ffn_out = ln(x + p['down'](F.gelu(p['up'](x, trace)), trace))
                x = trace[model.hidden[i + 1]] + (ffn_out - ffn_out.detach())
            pooled = trace[HEAD] + (torch.tanh(model.head['pooler'](x[:, 0], trace)) - torch.tanh(model.head['pooler'](x[:, 0], trace)).detach())
            logits = trace['logits'] + (model.head['classifier'](pooled, trace) - model.head['classifier'](pooled, trace).detach())
            logits = logits + (cls_bias_delta - cls_bias_delta.detach())
            if step == 1 and not torch.equal(logits, trace['logits']):
                raise AssertionError('Head proxy changed forward logits')

            t_pool = torch.as_tensor(ex_v[HEAD], device='cuda')
            t_logits = torch.as_tensor(ex_v['logits'], device='cuda')
            y_true = torch.as_tensor(train_set.labels[batch], device='cuda')
            pool_loss = F.mse_loss(pooled, t_pool) + 0.5 * (1.0 - F.cosine_similarity(pooled, t_pool, dim=-1).mean())
            if regression:
                kd = F.mse_loss(logits, t_logits)
                s_delta = logits[:, 0, None] - logits[:, 0]
                t_delta = t_logits[:, 0, None] - t_logits[:, 0]
                ce = F.mse_loss(logits[:, 0], y_true)
                loss = 0.35 * pool_loss + 0.35 * kd + 0.15 * F.smooth_l1_loss(s_delta, t_delta) + 0.15 * ce
            else:
                kd = 4.0 * F.kl_div(F.log_softmax(logits / 2, dim=-1), F.softmax(t_logits / 2, dim=-1), reduction='batchmean')
                ce = F.cross_entropy(logits, y_true)
                loss = 0.30 * pool_loss + 0.50 * kd + 0.20 * ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            kernel.detach(head_projs)
            opt.step()
            sched.step()
            with torch.no_grad():
                for p in head_projs.values():
                    p.code_delta.clamp_(-16, 16)
                for n in tail_affine:
                    model.nodes[n].log_gain.clamp_(-0.45, 0.45)
                cls_bias_delta.clamp_(-2.0, 2.0)
            if step % 30 == 0 or step == args.head_steps:
                ov = head_overrides()
                cur_dev = evaluate(target, train_set, args.batch_size, dev_ids, ov)
                acc_flag = rank_dev(cur_dev) > best_rank
                if acc_flag:
                    best_rank = rank_dev(cur_dev)
                    best_head_ov = ov
                print(f'Head step {step:3d} dev={rank_dev(cur_dev)} accepted={acc_flag}', flush=True)

        accumulated_params.update(best_head_ov)
        frozen = make_graph()
        apply_saved_params(frozen, accumulated_params)
        final_official = evaluate(frozen.session('lp'), valid_set, args.batch_size)
        report['final_official_all_lp'] = final_official
        if args.reference_adapter:
            ref = make_graph()
            with np.load(args.reference_adapter) as data:
                apply_saved_params(ref, data)
            report['reference_adapter_sha256'] = sha256(args.reference_adapter)
            report['reference_frozen_official'] = evaluate(ref.session('lp'), valid_set, args.batch_size)
            print('FROZEN REFERENCE:', report['reference_frozen_official'], flush=True)
        np.savez(args.output / 'all_lp-adapter.npz', **accumulated_params)
        report['adapter_sha256'] = sha256(args.output / 'all_lp-adapter.npz')
        report['status'] = 'completed'
        write_json(summary_path, report)
        print('FINAL OFFICIAL ALL-LP:', final_official, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('model', 'config', 'tokenizer', 'validation', 'train', 'library', 'table', 'lut-grad-library', 'output'):
        p.add_argument('--' + k, type=Path, required=True)
    p.add_argument('--init-adapter', type=Path)
    p.add_argument('--reference-adapter', type=Path)
    p.add_argument('--task', choices=('sst2', 'stsb'), required=True)
    p.add_argument('--sentence-encoder', action='store_true',
                   help='Use STS-B sentence embeddings with FP32 dynamic attention')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--max-length', type=int, default=128)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--block-size', type=int, default=4)
    p.add_argument('--steps-per-stage', type=int, default=160)
    p.add_argument('--head-steps', type=int, default=180)
    p.add_argument('--code-lr', type=float, default=0.12)
    p.add_argument('--lut-grad-radius', type=int, default=4)
    p.add_argument('--development-size', type=int, default=512)
    p.add_argument('--start-block', type=int, default=0)
    p.add_argument('--eval-stage-every', type=int, default=1)
    p.add_argument('--train-seed', type=int, default=20270203)
    run(p.parse_args())


if __name__ == '__main__':
    main()
