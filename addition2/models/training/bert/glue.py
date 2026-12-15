"""Evaluate GLUE sequence classifiers with bit-exact and APESM-LP integer MACs."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto as T,helper,numpy_helper
import onnxruntime as ort
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from kernels.native import Counter
from run import sha256,write_json

FIELDS={'mrpc':('sentence1','sentence2'),'sst2':('sentence',),'qnli':('question','sentence'),
        'mnli':('premise','hypothesis'),'cola':('sentence',),'qqp':('question1','question2'),
        'rte':('sentence1','sentence2'),'stsb':('sentence1','sentence2')}
HEAD='/bert/pooler/activation/Tanh_output_0'


class Samples:
    def __init__(self,task,path,tokenizer,max_length):
        data=pq.read_table(path,columns=[*FIELDS[task],'label']).to_pydict()
        self.labels=np.asarray(data['label'],dtype=np.float32 if task=='stsb' else np.int64)
        if np.any(self.labels<0):
            raise ValueError('The selected GLUE split has unlabeled inputs')
        tokens=Tokenizer.from_file(str(tokenizer))
        tokens.enable_truncation(max_length=max_length)
        tokens.enable_padding(pad_id=0,pad_token='[PAD]')
        batch=list(zip(*(data[k] for k in FIELDS[task]),strict=True))
        self.rows=tokens.encode_batch([row[0] if len(row)==1 else row for row in batch])
        if not len(self.rows):
            raise ValueError('Empty GLUE split')

    def feed(self,ids):
        picked=[self.rows[int(i)] for i in ids]
        # The shorter examples are padded again only within their original batch.
        max_len=max(sum(t.attention_mask) for t in picked)
        return {name:np.array([getattr(t,field)[:max_len] for t in picked],dtype=np.int64)
                for name,field in (('input_ids','ids'),('attention_mask','attention_mask'),
                                   ('token_type_ids','type_ids'))}

    def batches(self,size,indices=None):
        indices=np.arange(len(self.labels)) if indices is None else indices
        for start in range(0,len(indices),size):
            ids=indices[start:start+size]
            yield self.feed(ids),self.labels[ids]


def node_kind(name):
    kinds=(('/attention/self/query/','q'),('/attention/self/key/','k'),
           ('/attention/self/value/','v'),('/attention/output/dense/','o'),
           ('/intermediate/dense/','up'),('/output/dense/','down'),
           ('/pooler/','pooler'),('/classifier/','classifier'))
    for pattern,kind in kinds:
        if pattern in name:
            return kind
    raise ValueError(f'Unrecognized BERT integer projection {name}')


def restore_float_attention(model):
    """Restore attention MatMuls from the tensors before dynamic quantization."""
    graph = model.graph
    producers = {output: node for node in graph.node for output in node.output if output}
    consumers = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    weights = {tensor.name for tensor in graph.initializer}
    remove = set()
    replacements = {}
    for node in graph.node:
        if node.op_type != 'MatMulInteger' or node.input[1] in weights:
            continue
        left, right = (producers[name] for name in node.input[:2])
        cast, = consumers[node.output[0]]
        scale_out, = consumers[cast.output[0]]
        scale_name, = set(scale_out.input) - {cast.output[0]}
        scale_product = producers[scale_name]
        if (left.op_type != 'DynamicQuantizeLinear' or right.op_type != 'DynamicQuantizeLinear'
                or cast.op_type != 'Cast' or scale_out.op_type != 'Mul'
                or scale_product.op_type != 'Mul'
                or set(scale_product.input) != {left.output[1], right.output[1]}):
            raise ValueError(f'Unexpected attention quantization graph at {node.name}')
        replacements[scale_out.name] = helper.make_node(
            'MatMul', [left.input[0], right.input[0]], list(scale_out.output),
            name=node.name + '_fp32')
        remove.update((node.name, cast.name))
    if not replacements:
        raise ValueError('No quantized dynamic attention MatMuls found')
    nodes = [replacements.get(node.name, node) for node in graph.node if node.name not in remove]
    # Drop the now-unused input quantizers and scale products, retaining shared producers.
    live = {output.name for output in graph.output}
    kept = []
    for node in reversed(nodes):
        if live.intersection(node.output):
            kept.append(node)
            live.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(kept))
    return model


class BertGraph:
    def __init__(self,model,library,table,workspace,threads,sentence_encoder=False,float_attention=False):
        if float_attention and not sentence_encoder:
            raise ValueError('Restoring float attention is supported for the sentence encoder')
        source = onnx.load(model)
        self.base=onnx.shape_inference.infer_shapes(
            restore_float_attention(source) if float_attention else source)
        self.types={x.name:x.type.tensor_type.elem_type for x in
                    (*self.base.graph.value_info,*self.base.graph.input,*self.base.graph.output)}
        self.tensors={x.name:x for x in self.base.graph.initializer}
        self.types.update({x.name:x.data_type for x in self.tensors.values()})
        self.library,self.table,self.workspace,self.threads=library,table,workspace,threads
        self.counter=Counter(library)
        self.routes={}
        self.initializers={}
        self.initial_scales={}
        self.dynamic_routes=set()
        self.sentence_encoder=sentence_encoder
        for n in self.base.graph.node:
            if n.op_type=='MatMulInteger':
                aw=self.types[n.input[0]],self.types[n.input[1]],self.types[n.output[0]]
                if aw!=(T.UINT8,T.UINT8,T.INT32):
                    raise ValueError(f'Unsupported integer operands {n.name}: {aw}')
                if sentence_encoder and n.input[1] not in self.tensors:
                    self.dynamic_routes.add(n.name)
                    continue
                self.routes[n.name]=node_kind(n.name)
                self.initializers[n.name]=n.input[1]
                w=self.tensors[n.input[1]]
                s=self.tensors[w.name.removesuffix('_quantized')+'_scale']
                scales=np.broadcast_to(numpy_helper.to_array(s),(w.dims[1],)).astype(np.float32,copy=True)
                self.initial_scales[n.name]=(s.name,scales,w.dims[1])
        self.float_count=sum(n.op_type=='MatMul' for n in self.base.graph.node)
        self.dynamic_integer_count=len(self.dynamic_routes)
        self.layers=sum(kind=='q' for kind in self.routes.values())
        self.width=next(self.tensors[self.initializers[n]].dims[0]
                        for n,kind in self.routes.items() if kind=='q')
        if sentence_encoder:
            expected = (6*self.layers, 0, 2*self.layers) if float_attention else (6*self.layers, 2*self.layers, 0)
        else:
            expected = (6*self.layers+2, 0, 2*self.layers)
        if (self.layers,self.width) not in {(12,768),(24,1024)} or (
                len(self.routes),self.dynamic_integer_count,self.float_count)!=expected:
            raise ValueError('Unexpected BERT model dimensions or MatMul inventory')
        self.mac_units={n:int(np.prod(self.tensors[w].dims)) for n,w in self.initializers.items()}
        self.int_out=[n.output[0] for n in self.base.graph.node if n.name in self.routes]
        self.dynamic_out=[n.output[0] for n in self.base.graph.node if n.name in self.dynamic_routes]

    @property
    def hidden(self):
        prefix='' if self.sentence_encoder else '/bert'
        outputs=[self.norm_output(f'{prefix}/embeddings/LayerNorm')]
        for i in range(self.layers):
            if self.sentence_encoder and i==self.layers-1:
                outputs.append('last_hidden_state')
            else:
                outputs.append(self.norm_output(f'{prefix}/encoder/layer.{i}/output/LayerNorm'))
        return outputs if self.sentence_encoder else [*outputs,HEAD]

    def norm_output(self,prefix):
        for suffix in ('/LayerNormalization_output_0','/Add_1_output_0'):
            if prefix+suffix in self.types:
                return prefix+suffix
        raise ValueError(f'Cannot find BERT normalization output for {prefix}')

    def session(self,mode='baseline',route=None,taps=(),gain=False,mutable=(),parameters=()):
        g=onnx.ModelProto()
        g.CopyFrom(self.base)
        if route is None:
            route=set(self.routes) if mode!='baseline' else set()
        if mode not in ('exact','lp','baseline') or (mode=='baseline' and route):
            raise ValueError('Invalid BERT arithmetic selection')
        if route:
            g.opset_import.append(helper.make_opsetid('apesm',1))
        for n in g.graph.node:
            if n.name not in route:
                continue
            n.domain,n.op_type='apesm',('AttentionMatMulU8' if n.name in self.dynamic_routes else 'MatMulU8')
            n.attribute.extend([helper.make_attribute('apesm_table',str(self.table) if mode=='lp' else ''),
                                helper.make_attribute('apesm_threads',self.threads)])
            if n.name in self.dynamic_routes:
                continue
            weight=self.tensors[n.input[1]]
            if n.name in mutable:
                g.graph.input.append(helper.make_tensor_value_info(weight.name,T.UINT8,weight.dims))
                n.attribute.append(helper.make_attribute('apesm_mutable_weights',1))
        if gain:
            by_name={t.name:t for t in g.graph.initializer}
            for name in set(route)&self.routes.keys():
                s,initial,width=self.initial_scales[name]
                by_name[s].CopyFrom(numpy_helper.from_array(initial,s))
                g.graph.input.append(helper.make_tensor_value_info(s,T.FLOAT,[width]))
            if 'classifier.bias' in by_name:
                bias=by_name['classifier.bias']
                g.graph.input.append(helper.make_tensor_value_info(bias.name,T.FLOAT,bias.dims))
        for name in parameters:
            tensor=self.tensors[name]
            g.graph.input.append(helper.make_tensor_value_info(name,tensor.data_type,tensor.dims))
        values={x.name:x for x in g.graph.value_info}
        existing={x.name for x in g.graph.output}
        g.graph.output.extend(values[n] for n in sorted(set(taps)-existing))
        path=self.workspace/'graph.onnx'
        onnx.save(g,path)
        so=ort.SessionOptions()
        so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        so.intra_op_num_threads=self.threads
        so.inter_op_num_threads=1
        so.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        so.add_session_config_entry('session.intra_op.allow_spinning','0')
        so.log_severity_level=3
        if route:
            so.register_custom_ops_library(str(self.library))
        runner=ort.InferenceSession(str(path),so,providers=['CPUExecutionProvider'])
        return Route(self,runner,route)


class Route:
    def __init__(self,graph,session,route):
        self.graph,self.session,self.route=graph,session,route
        projections=set(route)&graph.routes.keys()
        self.dynamic_nodes=len(set(route)&graph.dynamic_routes)
        self.enc_units=sum(graph.mac_units[n] for n in projections if graph.routes[n] not in {'pooler','classifier'})
        self.head_units=sum(graph.mac_units[n] for n in projections if graph.routes[n] in {'pooler','classifier'})
        self.macs=0
        self.total=0
        self.float_macs=0

    def forward(self,feeds,outputs=('logits',),overrides=None):
        cnt=self.graph.counter
        cnt.reset()
        values=self.session.run(list(outputs),{**feeds,**(overrides or {})})
        batch,length=feeds['input_ids'].shape
        expected=batch*(length*self.enc_units+self.head_units+self.dynamic_nodes*self.graph.width*length**2)
        if cnt.calls()!=len(self.route) or cnt.multiplies()!=expected:
            raise AssertionError(f'MAC coverage differs: {cnt.calls()} nodes {cnt.multiplies()} MACs vs {expected}')
        self.macs+=expected
        units=self.graph.mac_units
        self.total+=batch*sum(v*(1 if self.graph.routes[k] in {'pooler','classifier'} else length)
                              for k,v in units.items())
        self.float_macs+=batch*self.graph.float_count*self.graph.width*length**2
        return dict(zip(outputs,values,strict=True))


def metrics(labels,logits):
    pred=logits.argmax(axis=1)
    high=logits.max(axis=1)
    nll=np.mean(high+np.log(np.exp(logits-high[:,None]).sum(axis=1))-logits[np.arange(len(labels)),labels])
    out={'samples':len(labels),'accuracy':float(np.mean(pred==labels)),'mean_nll':float(nll),
         'prediction_counts':np.bincount(pred,minlength=logits.shape[1]).tolist()}
    if logits.shape[1]==2:
        tp,tn,fp,fn=[int(np.sum((pred==p)&(labels==a))) for p,a in ((1,1),(0,0),(1,0),(0,1))]
        out['f1']=2*tp/max(2*tp+fp+fn,1)
        denom=((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))**.5
        out['mcc']=(tp*tn-fp*fn)/denom if denom else 0.
        out['confusion']=[[tn,fp],[fn,tp]]
    return out


def evaluate(route,samples,size,indices=None,overrides=None):
    logits,labels=[],[]
    lp0,all0,fp0=route.macs,route.total,route.float_macs
    for feeds,y in samples.batches(size,indices):
        logits.append(route.forward(feeds,overrides=overrides)['logits'])
        labels.append(y)
    lp,total=route.macs-lp0,route.total-all0
    y, out=np.concatenate(labels),np.concatenate(logits)
    if out.shape[1]==1:
        from training.bert.stsb import score
        result=score(y,out[:,0])
    else:
        result=metrics(y,out)
    float_macs=route.float_macs-fp0
    return {**result,'lp_mac_count':lp,'target_mac_count':total,'lp_mac_fraction':lp/total,
            'model_matmul_lp_fraction':lp/(total+float_macs)}


def run(args):
    cfg=json.loads(args.config.read_text())
    if (cfg['model_type'],cfg['num_hidden_layers'],cfg['hidden_size'],cfg['intermediate_size'])!=('bert',12,768,3072):
        raise ValueError('Expected a BERT-base sequence classifier')
    if 'BertForSequenceClassification' not in cfg['architectures']:
        raise ValueError('A pretrained classification head is required')
    if args.task in {'mrpc','sst2','qnli'}:
        print('classification labels',cfg.get('id2label'),flush=True)
    args.output.mkdir(parents=True,exist_ok=args.resume_existing)
    valid=Samples(args.task,args.validation,args.tokenizer,args.max_length)
    report={'status':'running','task':args.task,'model_sha256':sha256(args.model),
            'tokenizer_sha256':sha256(args.tokenizer),'validation_sha256':sha256(args.validation),
            'lp_sha256':sha256(args.table),'batch_size':args.batch_size,'max_length':args.max_length}
    summary=args.output/'summary.json'
    if args.resume_existing:
        saved=json.loads(summary.read_text())
        if any(saved[k]!=report[k] for k in report if k!='status') or set(saved['metrics'])!={'exact','all_lp'}:
            raise ValueError('Saved evaluation does not match this model and validation data')
        report=saved
    with TemporaryDirectory(dir=args.output) as work:
        graph=BertGraph(args.model,args.library,args.table,Path(work),args.threads)
        report['uint8_nodes']=len(graph.routes)
        report['fp32_matmul_nodes']=graph.float_count
        fixture=valid.feed(np.arange(min(4,len(valid.labels))))
        names=['logits',*graph.int_out]
        reference=graph.session(taps=graph.int_out).forward(fixture,names)
        actual=graph.session('exact',taps=graph.int_out).forward(fixture,names)
        for n in names:
            np.testing.assert_array_equal(actual[n],reference[n],err_msg=n)
        report['exact_parity']='all integer outputs and logits bitwise equal'
        with open(summary,'w') as out:
            json.dump(report,out)
        results=report.setdefault('metrics',{})
        if not args.resume_existing:
            for key,mode,route in [('exact','baseline',set()),('all_lp','lp',set(graph.routes))]:
                results[key]=evaluate(graph.session(mode,route),valid,args.batch_size)
                print(args.task,key,results[key],flush=True)
                write_json(summary,report)
        if results['exact']['accuracy']-results['all_lp']['accuracy']>.02:
            diagnose(graph,valid,args,report)
            if args.train:
                from training.bert.adapt import train
                train(graph,valid,args,report)
    report['status']='completed'
    write_json(summary,report)


def diagnose(graph,valid,args,report):
    rng=np.random.default_rng(20261218)
    subset=np.sort(rng.choice(len(valid.labels),min(128,len(valid.labels)),replace=False))
    diagnostics={}
    cases={'exact':set(),'all_lp':set(graph.routes)}
    cases.update({name:{n for n,kind in graph.routes.items() if kind in keep}
                  for name,keep in {'qk':{'q','k'},'qkv':{'q','k','v'},'ffn':{'up','down'},
                                    'up':{'up'},'down':{'down'}, 'head':{'pooler','classifier'}}.items()})
    cases.update({'restore_attention':{n for n,k in graph.routes.items() if k not in {'q','k','v','o'}},
                  'restore_ffn':{n for n,k in graph.routes.items() if k not in {'up','down'}},
                  'restore_head':{n for n,k in graph.routes.items() if k not in {'pooler','classifier'}},
                  'restore_up':{n for n,k in graph.routes.items() if k!='up'},
                  'restore_down':{n for n,k in graph.routes.items() if k!='down'}})
    for name,route in cases.items():
        diagnostics[name]=evaluate(graph.session('lp' if route else 'baseline',route),valid,args.batch_size,subset)
        print('diagnostic',name,diagnostics[name]['accuracy'],flush=True)
    ref=graph.session(taps=graph.hidden).forward(valid.feed(subset[:8]),graph.hidden)
    lp=graph.session('lp',taps=graph.hidden).forward(valid.feed(subset[:8]),graph.hidden)
    report['diagnosis']={'paired_sample_indices':subset.tolist(),'routes':diagnostics,
                        'hidden_relative_rmse':{n:float(np.linalg.norm(lp[n]-ref[n])/max(np.linalg.norm(ref[n]),1e-12))
                                                for n in graph.hidden}}
    write_json(args.output/'summary.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','config','tokenizer','validation','library','table','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--train',type=Path)
    p.add_argument('--balanced',action='store_true')
    p.add_argument('--resume-existing',action='store_true')
    p.add_argument('--task',choices=FIELDS,required=True)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--max-length',type=int,default=128)
    run(p.parse_args())
