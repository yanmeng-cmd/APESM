#!/usr/bin/env python3
"""APESM RTL-oracle accuracy. Metrics match paper names, protocol is explicit."""
from pathlib import Path
import csv,json,hashlib,sys
import numpy as np
E=Path(__file__).resolve().parents[2]
OUTPUT=E/'build/matrix_accuracy';OUTPUT.mkdir(parents=True,exist_ok=True)
SEED=20261205;TILES=32;N=32;K=32
oracles={}
for name in ('HP','LP'):
 p=E/'models/build/lut'/(name.lower()+'.bin')
 v=np.fromfile(p,dtype='<u2').astype(np.int64)
 assert v.size==65536
 oracles[name]=v.reshape(256,256)
rng=np.random.default_rng(SEED)
a_base=rng.normal(size=(TILES,N,K)).astype(np.float32)
b_base=rng.normal(size=(TILES,K,N)).astype(np.float32)
rows=[];checks=[]
for std in (1.0,0.5,0.1):
 a=(a_base*std).astype(np.float32);b=(b_base*std).astype(np.float32)
 sa=np.maximum(np.max(np.abs(a),axis=2)/np.float32(127),np.float32(1e-30))
 sb=np.maximum(np.max(np.abs(b),axis=1)/np.float32(127),np.float32(1e-30))
 qa=np.rint(a/sa[:,:,None]).clip(-127,127).astype(np.int64)
 qb=np.rint(b/sb[:,None,:]).clip(-127,127).astype(np.int64)
 # Accumulation reference follows the existing FP32 baseline convention.
 reference=np.matmul(a,b).astype(np.float64)
 factor=sa.astype(np.float64)[:,:,None]*sb.astype(np.float64)[:,None,:]
 exact=np.matmul(qa,qb).astype(np.float64)*factor
 for name in ('quantized-exact','HP','LP'):
  if name=='quantized-exact':y=exact
  else:
   accumulator=np.zeros((TILES,N,N),dtype=np.int64)
   for t in range(K):
    x=qa[:,:,t,None];w=qb[:,None,t,:]
    products=oracles[name][np.abs(x),np.abs(w)]*np.where((x<0)^(w<0),-1,1)
    accumulator+=products
   assert np.max(np.abs(accumulator))<2**23,'INT24 range exceeded'
   y=accumulator.astype(np.float64)*factor
  error=y-reference
  rows.append(dict(operator='INT8-exact control' if name=='quantized-exact' else 'APESM-'+name,STD=std,MAE=float(np.mean(np.abs(error))),MSE=float(np.mean(error**2)),outputs=TILES*N*N,K=K,source='this work; RTL-oracle software evaluation',reference='pre-quantization FP32 matrix product',input_distribution='zero-mean Gaussian; seed and workload chosen here'))
  print(rows[-1],flush=True)
 checks.append(dict(STD=std,observed_STD_a=float(a.std()),observed_STD_b=float(b.std()),a_sha256=hashlib.sha256(a.tobytes()).hexdigest(),b_sha256=hashlib.sha256(b.tobytes()).hexdigest()))
with (OUTPUT/'accuracy.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
protocol=dict(seed=SEED,tiles=TILES,matrix_size=[N,K,N],STD=[1,.5,.1],input='Gaussian; paper states STD but exact distribution/seed/workload for Table2 not fully specified',quantization='per row of A / column of B maxabs/127, symmetric signed INT8 [-127,127], round-to-nearest-even',arithmetic='original unsigned RTL 65536-entry tables, sign restored outside, exact INT24-safe sum, scales restored in software',MAE='mean(abs(y-y_ref)) over all outputs',MSE='mean((y-y_ref)^2) over all outputs',reference='NumPy float32 matmul; metric reductions float64',interpretation='includes input quantization and APESM arithmetic; INT8 exact control reports quantization contribution',comparison_limit='metric names and STD match paper; author Table2 values are separately sourced and are not rerun on identical vectors',input_checks=checks,oracle_sha256={name:hashlib.sha256((E/'models/build/lut'/(name.lower()+'.bin')).read_bytes()).hexdigest() for name in oracles},code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(OUTPUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
(OUTPUT/'complete.json').write_text(json.dumps({'complete':True,'rows':len(rows),'outputs_per_row':TILES*N*N,'metrics':['MAE','MSE']},indent=2)+'\n')
