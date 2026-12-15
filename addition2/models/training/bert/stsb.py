"""GLUE STS-B sentence-encoder evaluation using frozen UINT8 ONNX weights."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from run import sha256,write_json
from training.bert.glue import BertGraph


def rank(values):
    order=np.argsort(values,kind='stable')
    sorted_values=values[order]
    starts=np.r_[0,np.flatnonzero(sorted_values[1:]!=sorted_values[:-1])+1,len(values)]
    out=np.empty(len(values),np.float64)
    for lo,hi in zip(starts[:-1],starts[1:],strict=True):
        out[order[lo:hi]]=(lo+hi-1)/2.
    return out


def score(gold,pred):
    return {'pairs':len(gold),'pearson':float(np.corrcoef(gold,pred)[0,1]),
            'spearman':float(np.corrcoef(rank(gold),rank(pred))[0,1])}


def run(args):
    meta=json.loads((args.model.parent.parent/'source.json').read_text())
    if sha256(args.model)!=meta['sha256']:
        raise ValueError('STS-B model differs from pinned publisher artifact')
    rows=pq.read_table(args.validation,columns=['sentence1','sentence2','label']).to_pydict()
    labels=np.asarray(rows['label'],dtype=np.float64)
    if len(labels)!=1500 or np.any((labels<0)|(labels>5)):
        raise ValueError('Expected labeled STS-B validation split')
    tokenizer=Tokenizer.from_file(str(args.tokenizer))
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(pad_id=0,pad_token='[PAD]')
    phrasing=[s for pair in zip(rows['sentence1'],rows['sentence2'],strict=True) for s in pair]
    encoded=tokenizer.encode_batch(phrasing)
    def feeds(start,stop):
        x=encoded[2*start:2*stop]
        length=max(sum(t.attention_mask) for t in x)
        return {n:np.array([getattr(t,k)[:length] for t in x],dtype=np.int64)
                for n,k in (('input_ids','ids'),('attention_mask','attention_mask'),
                            ('token_type_ids','type_ids'))}
    args.output.mkdir(parents=True,exist_ok=False)
    report={'status':'running','task':'stsb','model_sha256':meta['sha256'],
            'validation_sha256':sha256(args.validation),'tokenizer_sha256':sha256(args.tokenizer),
            'lp_sha256':sha256(args.table),'pooling':'attention-mask mean, cosine similarity',
            'batch_pairs':args.pairs,'max_length':128,'metrics':{}}
    with TemporaryDirectory(dir=args.output) as work:
        graph=BertGraph(args.model,args.library,args.table,Path(work),args.threads,sentence_encoder=True)
        fixture=feeds(0,2)
        names=['last_hidden_state',*graph.int_out]
        a=graph.session(taps=graph.int_out).forward(fixture,names)
        b=graph.session('exact',taps=graph.int_out).forward(fixture,names)
        for n in names:
            np.testing.assert_array_equal(a[n],b[n],err_msg=n)
        report['bitwise_parity']='All 72 integer outputs and last_hidden_state'
        report['dynamic_attention_uint8_nodes']=graph.dynamic_integer_count
        report['constant_weight_uint8_nodes']=len(graph.routes)
        for label,route in [('exact',set()),('projection_lp',set(graph.routes)),
                            ('restore_up',{n for n,k in graph.routes.items() if k!='up'})]:
            runner=graph.session('lp' if route else 'baseline',route)
            scores=[]
            dynamic=0
            for start in range(0,len(labels),args.pairs):
                f=feeds(start,min(start+args.pairs,len(labels)))
                h=runner.forward(f,('last_hidden_state',))['last_hidden_state'].astype(np.float64)
                mask=f['attention_mask'][:,:,None]
                emb=(h*mask).sum(axis=1)/mask.sum(axis=1)
                euclid=np.linalg.norm(emb,axis=1)
                emb=emb/np.maximum(euclid[:,None],1e-12)
                scores.extend((emb[::2]*emb[1::2]).sum(axis=1))
                b,l=f['input_ids'].shape
                dynamic+=b*graph.dynamic_integer_count*768*l*l
            row=score(labels,np.asarray(scores))
            row.update(lp_nodes=len(route),lp_mac_count=runner.macs,
                       model_matmul_mac_count=runner.total+dynamic,
                       lp_fraction=runner.macs/(runner.total+dynamic))
            report['metrics'][label]=row
            print(label,row,flush=True)
            write_json(args.output/'summary.json',report)
    report['status']='completed'
    write_json(args.output/'summary.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('model','tokenizer','validation','library','table','output'):
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--pairs',type=int,default=8)
    run(p.parse_args())
