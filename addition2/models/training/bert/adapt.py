"""Supervised APESM adaptation with real BERT ONNX forwards and surrogate backward."""
import ctypes
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from onnx import numpy_helper
import torch
from torch import nn
import torch.nn.functional as F

from run import sha256, write_json
from training.bert.glue import BertGraph, HEAD, Samples, evaluate
from training.qwen.model import Projection,ProjectionSTE,attach


class BertProjection(Projection):
    def enable_low_rank(self, rank):
        width,outputs=self.proxy.shape
        self.lora_a=nn.Parameter(torch.empty(width,rank,device=self.proxy.device).normal_(std=.30))
        self.lora_b=nn.Parameter(torch.zeros(rank,outputs,device=self.proxy.device))

    def merged_delta(self):
        return (self.lora_a@self.lora_b).clamp(-8,8)

    def weight_codes(self):
        if not hasattr(self,'lora_a'):
            return super().weight_codes()
        with torch.no_grad():
            return (self.original_codes.float()+self.code_delta+self.merged_delta()).round().clamp(0,255).to(torch.uint8)

    def forward(self,x,trace):
        if not hasattr(self,'lora_a'):
            return super().forward(x,trace)
        actual=trace[self.tap]
        delta=self.merged_delta()
        signed=self.weight_codes().float()-self.zero_point
        weight=(signed+(delta-delta.detach()))*self.base_scale
        result=ProjectionSTE.apply(x,actual,weight,self.log_gain.detach().exp(),None)
        result=result+(self.log_gain-self.log_gain.detach())*actual
        return result+self.bias


class BertProxy(nn.Module):
    def __init__(self,graph,config):
        super().__init__()
        identity={n.output[0]:n.input[0] for n in graph.base.graph.node if n.op_type=='Identity'}
        consumers={inp:n for n in graph.base.graph.node if n.op_type=='Add' for inp in n.input}
        def tensor(name):
            while name in identity:
                name=identity[name]
            return torch.as_tensor(numpy_helper.to_array(graph.tensors[name]).copy(),device='cuda')
        self.attn_norm=nn.ModuleList()
        self.layer_norm=nn.ModuleList()
        self.layers=nn.ModuleList(nn.ModuleDict() for _ in range(graph.layers))
        self.sentence_encoder=graph.sentence_encoder
        self.width=graph.width
        self.heads=config['num_attention_heads']
        self.head_width=self.width//self.heads
        self.head=nn.ModuleDict()
        self.nodes={}
        self.post_attention=[]
        self.head_input=HEAD
        self.eps=config['layer_norm_eps']
        prefix='' if self.sentence_encoder else 'bert'
        for i in range(graph.layers):
            block=f'{prefix+"." if prefix else ""}encoder.layer.{i}'
            for norms,suffix in ((self.attn_norm,'attention.output.LayerNorm'),(self.layer_norm,'output.LayerNorm')):
                norm=nn.LayerNorm(self.width,self.eps,device='cuda')
                with torch.no_grad():
                    norm.weight.copy_(tensor(f'{block}.{suffix}.weight'))
                    norm.bias.copy_(tensor(f'{block}.{suffix}.bias'))
                norms.append(norm.requires_grad_(False))
            self.post_attention.append(graph.norm_output(f'{"/"+prefix if prefix else ""}/encoder/layer.{i}/attention/output/LayerNorm'))
        for node in graph.base.graph.node:
            if node.name not in graph.routes:
                continue
            kind=graph.routes[node.name]
            weight=node.input[1]
            tap=node.output[0].removesuffix('_output_quantized')
            add=consumers[tap]
            bias_name=next(x for x in add.input if x!=tap)
            bias=tensor(bias_name)
            projection=BertProjection(node.name,tensor(weight),tensor(graph.initial_scales[node.name][0]),
                                  tensor(node.input[3]),bias)
            projection.tap=tap
            projection.bias_name=bias_name
            self.nodes[node.name]=projection
            if kind in ('pooler','classifier'):
                self.head[kind]=projection
            else:
                layer=int(re.search(r'/layer\.(\d+)/',node.name)[1])
                self.layers[layer][kind]=projection
        self.feature_layers=[0,graph.layers//3-1,2*graph.layers//3-1,graph.layers-1]
        self.hidden=graph.hidden
        self.emb=graph.hidden[0]
        self.freeze()

    def freeze(self):
        self.requires_grad_(False)
        for p in self.nodes.values():
            p.log_gain.data.zero_()
        if 'classifier' in self.head:
            cls=self.head['classifier']
            cls.enable_weight_training()
            cls.code_delta.data.zero_()

    def forward(self,mask,trace,features=False):
        b,t=mask.shape
        x=trace[self.emb]
        hidden=[]
        for i,(p,an,ln) in enumerate(zip(self.layers,self.attn_norm,self.layer_norm,strict=True)):
            q,k,v=[p[j](x,trace).view(b,t,self.heads,self.head_width).transpose(1,2) for j in ('q','k','v')]
            attention=(q@k.transpose(-1,-2))*(self.head_width**-.5)
            prob=F.softmax(attention.masked_fill(mask[:,None,None,:]==0,-1e9),dim=-1)
            out=(prob@v).transpose(1,2).reshape(b,t,self.width)
            x=attach(trace[self.post_attention[i]],an(x+p['o'](out,trace)))
            x=attach(trace[self.hidden[i+1]],ln(x+p['down'](F.gelu(p['up'](x,trace)),trace)))
            if features and i in self.feature_layers:
                hidden.append(x)
        if self.sentence_encoder:
            return x
        pooled=attach(trace[self.head_input],torch.tanh(self.head['pooler'](x[:,0],trace)))
        logits=attach(trace['logits'],self.head['classifier'](pooled,trace))
        return (logits,hidden,pooled) if features else logits


def train(graph,valid,args,report):
    config=json.loads(args.config.read_text())
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(0).total_memory)
    train_set=Samples(args.task,args.train,args.tokenizer,args.max_length)
    rng=np.random.default_rng(20261219)
    order=rng.permutation(len(train_set.labels))
    development=order[:min(getattr(args,'development_size',256),len(order)//5)]
    training=order[len(development):]
    if not len(development) or not len(training):
        raise ValueError('Not enough labeled training examples')
    init_adapter=getattr(args,'init_adapter',None)
    early_code_layers=getattr(args,'early_code_layers',0)
    early_alignment=getattr(args,'early_alignment',False)
    norm_only=getattr(args,'norm_only',False)
    joint_layers=getattr(args,'joint_layers',0)
    joint_lr=getattr(args,'joint_lr',.00025)
    local_distill=getattr(args,'local_distill',False)
    lora_rank=getattr(args,'lora_rank',0)
    lora_aligned=getattr(args,'lora_aligned',False)
    hard_distill=getattr(args,'hard_distill',False)
    task_focused=getattr(args,'task_focused',False)
    dense_reconstruct=getattr(args,'dense_reconstruct',False)
    cls_reconstruct=getattr(args,'cls_reconstruct',False)
    sensitivity_reconstruct=getattr(args,'sensitivity_reconstruct',False)
    candidate_guard=getattr(args,'candidate_guard',False)
    joint_all_affine=getattr(args,'joint_all_affine',False)
    lut_grad_radius=getattr(args,'lut_grad_radius',0)
    lut_grad_library=getattr(args,'lut_grad_library',None)
    code_l2=getattr(args,'code_l2',0.)
    cosine_lr=getattr(args,'cosine_lr',False)
    lut_kernel=None
    if lut_grad_radius:
        # Load the finite-difference CUDA gradient kernel.
        clib=ctypes.CDLL(str(lut_grad_library))
        lut_fn=clib.apesm_lp_weight_gradient
        lut_fn.argtypes=([ctypes.c_void_p]*5+[ctypes.c_int]*5+[ctypes.c_float,ctypes.c_int,ctypes.c_void_p])
        lut_fn.restype=ctypes.c_int
        lut_gpu=torch.from_numpy(np.fromfile(args.table,dtype='<u2').reshape(256,256)).to('cuda')
        lut_kernel=(lut_fn,lut_gpu)
    model=BertProxy(graph,config)
    if local_distill:
        model.feature_layers=list(range(graph.layers))
    classifier=next(n for n,k in graph.routes.items() if k=='classifier')
    balanced=getattr(args,'balanced',False)
    train_steps=getattr(args,'steps',120)
    regression=args.task=='stsb'
    hidden_names=[graph.hidden[i+1] for i in model.feature_layers]+[HEAD]
    exact=graph.session(taps=hidden_names if balanced else ())
    if getattr(args,'full_only',False):
        report['exact']=evaluate(exact,valid,args.batch_size)
        print('Exact official',report['exact'],flush=True)
        write_json(args.output/'summary.json',report)
    report['training']={
        'train_sha256':sha256(args.train),'development_rows':development.tolist(),
        'arms':{},'balanced_distillation':balanced,
        'development_size':len(development),
        'monitoring_note':'Expanded train monitoring may include samples used by earlier adapters. Official validation is separate.',
        'split_note':'Development from GLUE train. Official validation only used for final metrics.'}
    routes=[
        ('all_lp',set(graph.routes)),
        ('restore_up',{n for n,k in graph.routes.items() if k!='up'}),
    ]
    if getattr(args,'full_only',False):
        routes=routes[:1]
    elif balanced:
        def keep_other(start,end):
            return {n for n in graph.routes
                    if not any(f'/layer.{i}/' in n for i in range(start,end))}
        candidates=[routes[1],('restore_first4',keep_other(0,4)),
                    ('restore_last4',keep_other(8,12))]
        screening={}
        for key,route in candidates:
            out=evaluate(graph.session('lp',route),train_set,args.batch_size,development)
            screening[key]=out
            print('balanced route screening',key,out['accuracy'],out['mcc'],flush=True)
        key,route=max(candidates,key=lambda x:screening[x[0]]['mcc'])
        report['training']['route_screening']=screening
        routes=[routes[0],(key,route)]
    pools={y:training[train_set.labels[training]==y] for y in np.unique(train_set.labels)}
    for label,route in routes:
        model.freeze()
        mutable={classifier}
        if lora_aligned:
            with np.load(init_adapter) as saved:
                mutable.update(n for n in route if graph.initializers[n] in saved.files)
        low_rank=set()
        if lora_rank:
            torch.manual_seed(args.train_seed)
            families={'attention':{'q','k','v','o'},'ffn':{'up','down'},'head':{'pooler','classifier'},
                      'all':{'q','k','v','o','up','down'}}
            lo,hi=args.lora_blocks
            low_rank={n for n,k in graph.routes.items() if k in families[args.lora_family]
                      and (args.lora_family=='head' or lo<=int(re.search(r'/layer\.(\d+)/',n)[1])+1<=hi)}
            if not low_rank:
                raise ValueError('Empty low-rank projection selection')
            mutable.update(low_rank)
        if early_code_layers:
            mutable.update(n for n in route if any(f'/layer.{i}/' in n for i in range(early_code_layers)))
        norms={}
        if norm_only or joint_layers:
            for i,(attn,output) in enumerate(zip(model.attn_norm,model.layer_norm,strict=True)):
                for key,mod in [('attention.output',attn),('output',output)]:
                    prefix=f'bert.encoder.layer.{i}.{key}.LayerNorm'
                    norms[prefix+'.weight']=mod.weight
                    norms[prefix+'.bias']=mod.bias
            if norm_only or (local_distill and (not lora_rank or lora_aligned)):
                for param in norms.values():
                    param.requires_grad_(True)
        projection_biases={}
        for n,proj in model.nodes.items():
            if not joint_layers or n==classifier:
                continue
            name=proj.bias_name
            if name not in graph.tensors:
                raise ValueError(f'Joint training needs an independent projection bias: {name}')
            trainable_bias=(n in low_rank or joint_all_affine) if lora_aligned else (not lora_rank and any(f'/layer.{i}/' in n for i in range(joint_layers)))
            if trainable_bias:
                proj.bias=nn.Parameter(proj.bias.detach().clone())
            projection_biases[name]=proj.bias
        quant_taps={}
        extra_taps=[]
        if lut_kernel is not None:
            producers={o:node for node in graph.base.graph.node for o in node.output}
            for node in graph.base.graph.node:
                if node.name in low_rank:
                    qx,xz=node.input[0],node.input[2]
                    xs=producers[qx].output[1]
                    quant_taps[node.name]=(qx,xs,xz)
                    extra_taps.extend((qx,xs,xz))
        target=graph.session('lp',route,taps=(*graph.hidden,*model.post_attention,
                                            *(p.tap for p in model.nodes.values()),*extra_taps),
                             gain=True,mutable=mutable,parameters={**norms,**projection_biases})
        codes={n:model.nodes[n] for n in sorted(mutable)}
        start_bias=model.head['classifier'].bias.detach().clone()
        saved_scales={}
        if init_adapter:
            with np.load(init_adapter) as saved, torch.no_grad():
                for n in route:
                    name,initial,_=graph.initial_scales[n]
                    saved_scales[n]=saved[name]
                    if not joint_layers:
                        model.nodes[n].log_gain.copy_(torch.from_numpy(np.log(saved[name]/initial)))
                if lora_aligned:
                    for n in route:
                        proj=model.nodes[n]
                        key=graph.initializers[n]
                        q=numpy_helper.to_array(graph.tensors[key]) if key not in saved.files else saved[key]
                        q=torch.as_tensor(q.copy(),device=proj.proxy.device)
                        proj.base_scale.copy_(torch.from_numpy(saved_scales[n]))
                        proj.proxy.copy_((q.float()-proj.zero_point)*proj.base_scale)
                        if n in mutable:
                            proj.enable_weight_training()
                            proj.original_codes.copy_(q)
                            proj.code_delta.zero_()
                start_bias.copy_(torch.from_numpy(saved['classifier.bias']))
                for name,param in {**norms,**projection_biases}.items():
                    if name in saved:
                        param.copy_(torch.from_numpy(saved[name]))
                for n,proj in codes.items():
                    key=graph.initializers[n]
                    if key in saved and not lora_aligned:
                        proj.enable_weight_training()
                        proj.code_delta.copy_(torch.from_numpy(saved[key].astype(np.float32))-proj.original_codes.float().cpu())
        for n,proj in codes.items():
            proj.enable_weight_training()
            if n in low_rank:
                proj.base_scale.copy_(torch.from_numpy(saved_scales[n]))
                if not dense_reconstruct:
                    proj.enable_low_rank(lora_rank)
            proj.code_delta.requires_grad_((dense_reconstruct and n in low_rank) or not (early_alignment or norm_only or joint_layers))
        bias_delta=nn.Parameter(torch.zeros_like(start_bias))
        gain_nodes=[n for n in sorted(route)
                    if not (norm_only or lora_rank) and
                    (not early_alignment or any(f'/layer.{i}/' in n for i in range(2))) and
                    (not joint_layers or any(f'/layer.{i}/' in n for i in range(joint_layers)))]
        if lora_aligned:
            gain_nodes=sorted(route) if joint_all_affine else sorted(low_rank)
        for n in gain_nodes:
            model.nodes[n].log_gain.requires_grad_(True)
        arm=report['training']['arms'][label]={'history':[],'lp_nodes':len(route),'cls_reconstruction':cls_reconstruct,
                                              'sensitivity_reconstruction':sensitivity_reconstruct,'task_candidate_guard':candidate_guard,
                                              'lut_gradient_radius':lut_grad_radius,'joint_all_affine':joint_all_affine,
                                              'code_l2':code_l2,'cosine_lr':cosine_lr,
                                              'code_learning_rate':getattr(args,'code_lr',.06),
                                              'norm_learning_rate':getattr(args,'norm_lr',.00035),
                                              'trainable_integer_weight_nodes':sorted(n for n,p in codes.items() if p.code_delta.requires_grad),
                                              'trainable_scale_nodes':gain_nodes,'trainable_norm_parameters':sorted(k for k,p in norms.items() if p.requires_grad),
                                              'trainable_projection_biases':sorted(k for k,p in projection_biases.items() if p.requires_grad)}
        if lora_rank:
            arm.update(low_rank_rank=lora_rank,low_rank_nodes=sorted(low_rank),
                       aligned_surrogate=lora_aligned,
                       low_rank_parameters=0 if dense_reconstruct else sum(codes[n].lora_a.numel()+codes[n].lora_b.numel() for n in low_rank),
                       dense_block_reconstruction=dense_reconstruct)
        if init_adapter:
            arm['init_adapter_sha256']=sha256(init_adapter)
        trainable=[p for p in model.parameters() if p.requires_grad]+[bias_delta]
        opt=torch.optim.AdamW([
            {'params':[model.nodes[n].log_gain for n in gain_nodes],'lr':joint_lr if joint_layers else (.001 if init_adapter else .002)},
            {'params':[p.code_delta for p in codes.values() if p.code_delta.requires_grad],'lr':getattr(args,'code_lr',.06) if dense_reconstruct else (.08 if init_adapter else .12)},
            {'params':[p for p in norms.values() if p.requires_grad],'lr':getattr(args,'norm_lr',.00035)},
            {'params':[p for p in projection_biases.values() if p.requires_grad],'lr':joint_lr},
            {'params':[p for n in low_rank if not dense_reconstruct for p in (codes[n].lora_a,codes[n].lora_b)],'lr':getattr(args,'lora_lr',.03)},
            {'params':[bias_delta],'lr':joint_lr*2 if joint_layers else (.004 if init_adapter else .012)},
        ],weight_decay=0.)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=train_steps,eta_min=0.) if cosine_lr else None
        rng=np.random.default_rng(getattr(args,'train_seed',20261220))

        def overrides():
            vals={graph.initial_scales[n][0]:((saved_scales[n] if joint_layers else graph.initial_scales[n][1])*
                    model.nodes[n].log_gain.detach().cpu().exp().numpy()) for n in route}
            vals.update({graph.initializers[n]:p.weight_codes().cpu().numpy() for n,p in codes.items()})
            vals.update({n:p.detach().cpu().numpy().copy() for n,p in {**norms,**projection_biases}.items()})
            vals['classifier.bias']=(start_bias+bias_delta.detach()).cpu().numpy()
            return vals

        def rank(metrics):
            if regression:
                return metrics['pearson']+metrics['spearman'],
            if early_alignment or norm_only or joint_layers:
                return metrics['accuracy'],metrics['mcc'],-metrics['mean_nll']
            if balanced:
                return metrics['mcc'],metrics['accuracy'],-metrics['mean_nll']
            main=(metrics['accuracy']+metrics['f1'])/2 if args.task in {'mrpc','qqp'} else metrics['accuracy']
            return main,-metrics['mean_nll']

        actual_baseline=evaluate(target,valid,args.batch_size,overrides=overrides())
        arm['official_before']=actual_baseline
        print('Raw LP official',label,actual_baseline,flush=True)
        write_json(args.output/'summary.json',report)
        arm['development_before']=evaluate(target,train_set,args.batch_size,development,overrides())
        best=rank(arm['development_before'])
        selected=overrides()
        names=tuple(dict.fromkeys(['logits',*graph.hidden,*model.post_attention,
                                   *(p.tap for p in model.nodes.values()),*extra_taps]))
        hard_pools={}
        if hard_distill:
            probe=rng.choice(training,min(1536 if task_focused else 768,len(training)),replace=False)
            errors=[]
            for ids in np.array_split(probe,(len(probe)+args.batch_size-1)//args.batch_size):
                feed=train_set.feed(ids)
                lp_scores=target.forward(feed,overrides=selected)['logits']
                ref_scores=exact.forward(feed)['logits']
                truth=train_set.labels[ids]
                if regression:
                    err=np.abs(lp_scores[:,0]-truth)
                else:
                    margin=(lp_scores[:,1]-lp_scores[:,0])*(2*truth-1)
                    ref_margin=(ref_scores[:,1]-ref_scores[:,0])*(2*truth-1)
                    err=np.maximum(ref_margin,0)/np.maximum(1+margin,1)+np.maximum(-margin,0)
                errors.extend(err)
            errors=np.asarray(errors)
            if regression:
                hard_pools[0]=probe[np.argsort(errors)[-192:]]
            else:
                for category in pools:
                    loc=np.flatnonzero(train_set.labels[probe]==category)
                    order=loc[np.argsort(errors[loc])]
                    hard_pools[category]=probe[order[-96:]]
            arm['task_focused_loss']=task_focused
            arm['hard_mined_counts']={int(k):len(v) for k,v in hard_pools.items()}
            print('Hard-mined training pool',arm['hard_mined_counts'],flush=True)
        seen_training=set()
        audit_ids=training[:min(256,len(training))]
        for step in range(1,train_steps+1):
            if hard_pools:
                groups=hard_pools.items()
                parts=[]
                for category,hard in groups:
                    count=args.batch_size//len(hard_pools)
                    n=count//2
                    local_hard=rng.choice(hard,n,replace=False)
                    pool=training if regression else pools[category]
                    natural=rng.choice(np.setdiff1d(pool,local_hard),count-n,replace=False)
                    parts.extend([local_hard,natural])
                batch=np.concatenate(parts)
                rng.shuffle(batch)
            elif balanced and len(pools)==2:
                batch=np.concatenate([rng.choice(pools[y],count,replace=False)
                                      for y,count in ((0,args.batch_size//2),(1,args.batch_size-args.batch_size//2))])
                rng.shuffle(batch)
            else:
                batch=rng.choice(training,args.batch_size,replace=False)
            seen_training.update(int(i) for i in batch)
            feed=train_set.feed(batch)
            y=torch.as_tensor(train_set.labels[batch],device='cuda')
            true=target.forward(feed,names,overrides())
            trace={k:torch.as_tensor(v,device='cuda') for k,v in true.items()
                   if k not in extra_taps}
            if lut_kernel is not None:
                lut_fn,lut_gpu=lut_kernel
                for n in low_rank:
                    proj=model.nodes[n]
                    qx_n,xs_n,xz_n=quant_taps[n]
                    act_q=torch.as_tensor(true[qx_n],device='cuda').reshape(-1,proj.proxy.shape[0]).contiguous()
                    w_q=proj.weight_codes().contiguous()
                    za_i=int(np.asarray(true[xz_n]).item())
                    zw_i=int(proj.zero_point.item())
                    xs_f=float(np.asarray(true[xs_n]).item())
                    def lut_bw(g,proj=proj,act_q=act_q,w_q=w_q,za_i=za_i,zw_i=zw_i,xs_f=xs_f):
                        k_dim,c_dim=w_q.shape
                        g2=g.reshape(-1,c_dim).contiguous()
                        out=torch.empty((k_dim,c_dim),device='cuda',dtype=torch.float32)
                        rc=lut_fn(act_q.data_ptr(),w_q.data_ptr(),g2.data_ptr(),lut_gpu.data_ptr(),out.data_ptr(),
                                  act_q.shape[0],k_dim,c_dim,za_i,zw_i,xs_f,lut_grad_radius,
                                  torch.cuda.current_stream().cuda_stream)
                        if rc:
                            raise RuntimeError(f'apesm_lp_weight_gradient failed: {rc}')
                        return out/proj.base_scale
                    proj.weight_gradient=lut_bw
            mask=torch.as_tensor(feed['attention_mask'],device='cuda')
            proxy=model(mask,trace,features=balanced)
            logits=proxy[0] if balanced else proxy
            logits=logits+(bias_delta-bias_delta.detach())
            if step==1 and not torch.equal(logits,trace['logits']):
                raise AssertionError('Training proxy changed actual LP logits')
            exact_values=exact.forward(feed,('logits',*hidden_names) if balanced else ('logits',))
            teacher=torch.as_tensor(exact_values['logits'],device='cuda')
            if regression:
                ce=F.mse_loss(logits[:,0],y)
                kd=F.mse_loss(logits,teacher)
            else:
                ce=F.cross_entropy(logits,y)
                kd=4*F.kl_div(F.log_softmax(logits/2,dim=-1),F.softmax(teacher/2,dim=-1),
                              reduction='batchmean')
            if balanced:
                targets=[torch.as_tensor(exact_values[n],device='cuda') for n in hidden_names]
                alignment=[F.mse_loss(student[mask.bool()],want[mask.bool()])
                           for student,want in zip(proxy[1],targets[:-1],strict=True)]
                alignment.append(F.mse_loss(proxy[2],targets[-1]))
                if local_distill:
                    energy=[want[mask.bool()].square().mean().clamp_min(1e-6) for want in targets[:-1]]
                    energy.append(targets[-1].square().mean().clamp_min(1e-6))
                    local=torch.stack([err/ref for err,ref in zip(alignment,energy,strict=True)]).mean()
                    if regression:
                        student_delta=logits[:,0,None]-logits[:,0]
                        teacher_delta=y[:,None]-y
                        kd=kd+.25*F.smooth_l1_loss(student_delta,teacher_delta)
                    if cls_reconstruct:
                        lo,hi=args.lora_blocks
                        terms=[]
                        for student,want in zip(proxy[1][lo-1:hi],targets[lo-1:hi],strict=True):
                            terms.append(F.mse_loss(student[:,0],want[:,0])/
                                         want[:,0].square().mean().clamp_min(1e-6))
                        cls_loss=torch.stack(terms).mean()
                        pooled=1-F.cosine_similarity(proxy[2],targets[-1],dim=-1).mean()
                        diff=y[:,None]-y
                        keep=diff.abs()>.5
                        rank_loss=(F.softplus(-student_delta[keep]*diff[keep].sign()).mean()
                                   if keep.any() else student_delta.sum()*0)
                        loss=.30*ce+.15*kd+.20*rank_loss+.25*cls_loss+.10*pooled
                    elif dense_reconstruct:
                        lo,hi=args.lora_blocks
                        block_terms=[err/ref for err,ref in zip(alignment[lo-1:hi],energy[lo-1:hi],strict=True)]
                        block_loss=torch.stack(block_terms).mean()
                        if sensitivity_reconstruct:
                            chosen_states=proxy[1][lo-1:hi]
                            gradients=torch.autograd.grad(ce,chosen_states,retain_graph=True,allow_unused=True)
                            weighted=[]
                            for student,want,gradient in zip(chosen_states,targets[lo-1:hi],gradients,strict=True):
                                if gradient is None:
                                    raise AssertionError('Task loss did not reach a selected reconstruction block')
                                weights=gradient.detach().square().mean((0,1))
                                weights=(weights/weights.mean().clamp_min(1e-16)).clamp(.1,10)
                                error=(student[mask.bool()]-want[mask.bool()]).square()
                                weighted.append((error*weights).mean()/want[mask.bool()].square().mean().clamp_min(1e-6))
                            block_loss=torch.stack(weighted).mean()
                        if step<=train_steps//2:
                            loss=.70*block_loss+.20*ce+.10*kd
                        else:
                            loss=.35*block_loss+.45*ce+.20*kd
                    elif hard_distill and regression:
                        diff=y[:,None]-y
                        chosen=diff.abs()>=.5
                        ranking=(F.softplus(-student_delta[chosen]*diff[chosen].sign()).mean()
                                 if chosen.any() else student_delta.sum()*0)
                        if task_focused:
                            a=logits[:,0]-logits[:,0].mean()
                            b=y-y.mean()
                            corr=(a*b).sum()/torch.sqrt((a.square().sum()+1e-6)*(b.square().sum()+1e-6))
                            loss=.25*ce+.10*kd+.25*ranking+.25*(1-corr)+.15*local
                        else:
                            loss=.35*ce+.15*kd+.20*ranking+.30*local
                    elif hard_distill:
                        true_margin=teacher[:,1]-teacher[:,0]
                        lp_margin=logits[:,1]-logits[:,0]
                        margin=F.smooth_l1_loss(lp_margin,true_margin.clamp(-5,5))
                        if task_focused:
                            signed=(2*y-1)*(logits[:,1]-logits[:,0])
                            hinge=F.softplus(1-signed).mean()
                            loss=.60*ce+.15*hinge+.10*margin+.05*kd+.10*local
                        else:
                            loss=.50*ce+.15*margin+.10*kd+.25*local
                    else:
                        loss=.45*ce+.20*kd+.35*local
                elif early_alignment:
                    early_error=alignment[0]/targets[0][mask.bool()].square().mean().clamp_min(1e-8)
                    loss=.40*ce+.15*kd+.40*early_error+.05*torch.stack(alignment[1:]).mean()
                else:
                    loss=.60*ce+.20*kd+.20*torch.stack(alignment).mean()
            else:
                loss=.60*ce+.40*kd
            if code_l2>0 and low_rank:
                # Constrain integer code drift to reduce overfitting on the development set.
                reg=torch.stack([codes[n].code_delta.square().mean() for n in low_rank]).mean()
                loss=loss+code_l2*reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if lut_kernel is not None:
                for n in low_rank:
                    model.nodes[n].weight_gradient=None
            norm=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
            if step==1 and not float(norm):
                raise AssertionError('No supervised gradient reached any parameter')
            if candidate_guard:
                previous={n:codes[n].code_delta.detach().clone() for n in low_rank}
                baseline_outputs=trace['logits'].detach()
                def task_loss(outputs):
                    return F.mse_loss(outputs[:,0],y) if regression else F.cross_entropy(outputs,y)
                baseline_task=float(task_loss(baseline_outputs))
            opt.step()
            if scheduler is not None:
                scheduler.step()
            if candidate_guard:
                trial=target.forward(feed,('logits',),overrides())['logits']
                proposed_task=float(task_loss(torch.as_tensor(trial,device='cuda')))
                accept=proposed_task<=baseline_task+1e-7
                if not accept:
                    with torch.no_grad():
                        for n,old in previous.items():
                            codes[n].code_delta.copy_(old)
                arm['candidate_stats']=arm.get('candidate_stats',{'accepted':0,'rejected':0})
                arm['candidate_stats']['accepted' if accept else 'rejected']+=1
            with torch.no_grad():
                for proj in codes.values():
                    if proj.code_delta.requires_grad:
                        proj.code_delta.clamp_(-12,12)
                bias_delta.clamp_(-2,2)
                for n in gain_nodes:
                    model.nodes[n].log_gain.clamp_(-.45,.45)
            if step%20==0:
                print('SFT',label,step,'loss',float(loss.detach()),'grad',float(norm),flush=True)
            if step%getattr(args,'evaluate_every',30)==0 or step==train_steps:
                f=overrides()
                dev=evaluate(target,train_set,args.batch_size,development,f)
                accepted=rank(dev)>best
                if accepted:
                    selected=f
                    best=rank(dev)
                audit=evaluate(target,train_set,args.batch_size,audit_ids,f) if getattr(args,'train_audit',False) else None
                arm['history'].append({'step':step,'accepted':accepted,'unique_train_rows':len(seen_training),
                                       'train_monitor':audit,**dev})
                if accepted:
                    np.savez(args.output/f'{label}-running-best.npz',**selected)
                print('SFT validation',label,step,rank(dev),accepted,flush=True)
                write_json(args.output/'summary.json',report)
        arm['official_after']=evaluate(target,valid,args.batch_size,overrides=selected)
        d=args.output/f'{label}-adapter.npz'
        if lora_rank:
            arm['changed_codes']={}
            with np.load(init_adapter) as initial:
                for n in low_rank:
                    key=graph.initializers[n]
                    before=initial[key] if key in initial.files else numpy_helper.to_array(graph.tensors[key])
                    arm['changed_codes'][n]=int(np.count_nonzero(selected[key]!=before))
        np.savez(d,**selected)
        arm['adapter_sha256']=sha256(d)
        print('SFT official',label,arm['official_after'],flush=True)
        write_json(args.output/'summary.json',report)


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('model','config','tokenizer','validation','train','library','table','output'):
        p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--task',default='mrpc')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--max-length',type=int,default=128)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--balanced',action='store_true')
    p.add_argument('--full-only',action='store_true')
    p.add_argument('--development-size',type=int,default=256)
    p.add_argument('--evaluate-every',type=int,default=30)
    p.add_argument('--train-audit',action='store_true')
    p.add_argument('--steps',type=int,default=120)
    p.add_argument('--init-adapter',type=Path)
    p.add_argument('--early-code-layers',type=int,default=0)
    p.add_argument('--early-alignment',action='store_true')
    p.add_argument('--norm-only',action='store_true')
    p.add_argument('--joint-layers',type=int,default=0)
    p.add_argument('--joint-lr',type=float,default=.00025)
    p.add_argument('--code-lr',type=float,default=.06)
    p.add_argument('--norm-lr',type=float,default=.00035)
    p.add_argument('--sensitivity-reconstruct',action='store_true')
    p.add_argument('--cls-reconstruct',action='store_true')
    p.add_argument('--candidate-guard',action='store_true')
    p.add_argument('--dense-reconstruct',action='store_true')
    p.add_argument('--task-focused',action='store_true')
    p.add_argument('--hard-distill',action='store_true')
    p.add_argument('--local-distill',action='store_true')
    p.add_argument('--lora-aligned',action='store_true')
    p.add_argument('--lora-lr',type=float,default=.03)
    p.add_argument('--lora-rank',type=int,default=0)
    p.add_argument('--lora-family',choices=['attention','ffn','head','all'],default='ffn')
    p.add_argument('--lora-blocks',type=int,nargs=2,default=[1,24])
    p.add_argument('--train-seed',type=int,default=20261220)
    p.add_argument('--joint-all-affine',action='store_true')
    p.add_argument('--lut-grad-library',type=Path)
    p.add_argument('--lut-grad-radius',type=int,default=0)
    p.add_argument('--code-l2',type=float,default=0.)
    p.add_argument('--cosine-lr',action='store_true')
    args=p.parse_args()
    if args.lut_grad_radius<0 or args.lut_grad_radius>16:
        p.error('LUT gradient radius must be between 0 and 16')
    if args.lut_grad_radius and (not args.lut_grad_library or not args.dense_reconstruct):
        p.error('LUT gradient requires --lut-grad-library and --dense-reconstruct')
    if args.development_size<1 or args.evaluate_every<1:
        p.error('Monitoring sizes and interval must be positive')
    if args.lora_aligned and not args.lora_rank:
        p.error('Aligned LoRA requires a low rank')
    if args.lora_rank and not (args.joint_layers and 1<=args.lora_rank<=32
                               and 1<=args.lora_blocks[0]<=args.lora_blocks[1]<=24):
        p.error('Low-rank adaptation requires a joint continuation and valid rank and block bounds')
    if args.candidate_guard and not args.dense_reconstruct:
        p.error('Candidate guard requires dense reconstruction')
    if args.sensitivity_reconstruct and not args.dense_reconstruct:
        p.error('Sensitivity weighting requires dense reconstruction')
    if args.cls_reconstruct and not (args.task=='stsb' and args.dense_reconstruct):
        p.error('CLS reconstruction requires STS-B dense reconstruction')
    if args.dense_reconstruct and not (args.local_distill and args.lora_aligned and args.lora_rank):
        p.error('Dense block reconstruction requires aligned projection adaptation and local distillation')
    if args.task_focused and not args.hard_distill:
        p.error('Task-focused loss requires hard distillation')
    if args.hard_distill and not (args.local_distill and args.task in {'sst2','stsb'} and args.batch_size%2==0):
        p.error('Hard distillation requires SST-2 or STS-B local distillation and an even batch size')
    if args.local_distill and not args.joint_layers:
        p.error('Local distillation requires joint continuation')
    if args.joint_layers and not (args.init_adapter and args.full_only and args.balanced
                                 and not (args.norm_only or args.early_alignment or args.early_code_layers)
                                 and (args.joint_lr>0 or (args.dense_reconstruct and args.joint_lr==0)) and 1<=args.joint_layers<=24):
        p.error('Joint training requires an existing full LP adapter and balanced distillation')
    if args.norm_only and (not args.init_adapter or args.early_alignment or args.early_code_layers
                           or not args.balanced or args.task!='sst2'):
        p.error('Norm-only training requires a balanced SST-2 continuation')
    if args.early_alignment and not (args.task=='sst2' and args.full_only and args.balanced
                                     and args.init_adapter and not args.early_code_layers):
        p.error('Early alignment requires SST-2 full LP continuation with balanced distillation')
    if not args.full_only and (args.init_adapter or args.early_code_layers):
        p.error('Adapter continuation requires --full-only')
    args.output.mkdir(parents=True,exist_ok=False)
    valid=Samples(args.task,args.validation,args.tokenizer,args.max_length)
    report={'status':'running','task':args.task,'model_sha256':sha256(args.model),
            'lp_sha256':sha256(args.table),'official_validation_sha256':sha256(args.validation),
            'batch_size':args.batch_size,'max_length':args.max_length}
    with TemporaryDirectory(dir=args.output) as directory:
        graph=BertGraph(args.model,args.library,args.table,Path(directory),args.threads)
        report.update(integer_matmuls=len(graph.routes),fp32_attention_matmuls=graph.float_count,
                      layers=graph.layers,hidden_size=graph.width)
        if args.full_only:
            fixture=valid.feed(np.arange(4))
            names=['logits',*graph.int_out]
            exact=graph.session(taps=graph.int_out).forward(fixture,names)
            custom=graph.session('exact',taps=graph.int_out).forward(fixture,names)
            for name in names:
                np.testing.assert_array_equal(exact[name],custom[name],err_msg=name)
            report['exact_parity']=True
            print('Bitwise parity passed',len(graph.int_out),flush=True)
        train(graph,valid,args,report)
    report['status']='completed'
    write_json(args.output/'summary.json',report)


if __name__=='__main__':
    main()
