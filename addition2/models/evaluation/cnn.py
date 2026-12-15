"""Full-validation CNN evaluation using the included quantized models."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
from dataclasses import replace
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
site=Path(os.environ.get('APESM_ORT123_SITE',str(PROJECT/'build/ort123')))
sys.path.insert(0,str(site))
os.environ['APESM_PROJECT_ROOT']=str(PROJECT)
os.environ.setdefault('OMP_NUM_THREADS','8')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import numpy as np
import torch
from training.mobile.train import context
from training.mobile.model import MobileSSD
from training.mobile.kernels import GpuConvolution
from training.mobile.scale_calibration import evaluate,Postprocess
from drivers import mobilenetv1 as m

from run import Run, sha256, write_json
import onnxruntime as ort
if ort.__version__!='1.23.2':raise RuntimeError('CNN historical replay requires ORT1.23.2; loaded '+ort.__version__+' from '+ort.__file__)
FROZEN=json.loads((PROJECT/'evaluation/cnn.json').read_text())
SCRIPT_SHA256=sha256(Path(__file__))
CONTROL_ONLY=False
MODES=['baseline','hp','lp']
def verify(path,digest):
    if sha256(path)!=digest:raise ValueError('Wrong frozen checkpoint: '+str(path))
def save(out,data):
    import onnxruntime as ort
    data.update(host=os.uname().nodename,python=sys.version,evaluation_script_sha256=SCRIPT_SHA256,
                packages={'numpy':np.__version__,'torch':torch.__version__,'onnxruntime':ort.__version__},
                ort_file=ort.__file__)
    write_json(out/'results.json',data)
def lenet(out):
    from drivers import lenet as driver
    item=next(m for m in json.loads((PROJECT/'models.json').read_text())['models'] if m['name']=='LeNet')
    ctx=Run(item,out,PROJECT/'build/lut',False,8)
    report={'status':'running','images':10000,'metrics':{}}
    for mode in MODES:
        report['metrics'][mode]=driver.evaluate(ctx,mode);save(out,report)
    report['status']='complete';save(out,report)
def resnet(out,start_index=0,end_index=None):
    from training.resnet.scan import inventory,routed,evaluate,open_session,Counter
    from drivers import resnet50
    import onnx
    import shutil
    sys.path.insert(0,str(PROJECT/'tests'))
    from resnet_cuda import conv_library
    manifest=next(m for m in json.loads((PROJECT/'models.json').read_text())['models'] if m['name']=='ResNet-50')
    ctx=Run(manifest,out,PROJECT/'build/lut',False,8)
    rows=resnet50.dataset(ctx,manifest['samples'])
    if len(rows)!=49997:raise ValueError('Expected all 49,997 official face-blurred validation images')
    rows=rows[start_index:end_index]
    if not rows:raise ValueError('Empty ImageNet shard')
    lib=conv_library(out,shutil.which('nvcc') or '/usr/local/cuda/bin/nvcc',os.environ.get('APESM_CUDA_ARCH') or ('sm_%d%d' % torch.cuda.get_device_capability(0)))
    source=ctx.asset('model')
    layers,_=inventory(onnx.load(source));routes=layers['conv1']+sum((layers[s] for s in ['conv2_x','conv3_x','conv4_x','conv5_x']),[])
    report={'status':'running','images':len(rows),'range':[start_index,end_index or 49997],'batch_size':32,'integer_convolutions':len(routes),'metrics':{},'sample_ids':[str(p.relative_to(ctx.asset('dataset'))) for p,_ in rows]}
    for mode,filename in [('baseline',None),('hp','resnet50-all-hp-step900.onnx'),('lp','resnet50-all-lp-step900.onnx')]:
        if mode not in MODES:continue
        model=source if filename is None else PROJECT/'weights'/filename
        verify(model,FROZEN['resnet'][mode])
        path=routed(model,dict.fromkeys(routes,mode!='baseline'),ctx.tables/(mode+'.bin'),8,out/(mode+'.onnx'))
        session=open_session(path,8,lib)
        if mode=='baseline':
            # Same integer arithmetic; independently verify original ORT before accelerating the full set.
            native=open_session(source,8)
            pixels=np.concatenate([resnet50.input_image(p) for p,_ in rows[:8]])
            np.testing.assert_array_equal(native.run([resnet50.OUTPUT],{'data':pixels})[0],session.run([resnet50.OUTPUT],{'data':pixels})[0])
            del native
            report['baseline_GPU_exact_vs_native_ORT']='bit-exact logits on first 8 images; all 53 convolutions exact'
        score=evaluate({mode:session},rows,Counter(lib),{mode:53},32)[mode]
        report['metrics'][mode]=dict(score,model_sha256=sha256(model));save(out,report)
        del session
    report['status']='complete';save(out,report)

def mobile(out):
    ctx=context(8);ctx=replace(ctx,build=out)
    rows=m.records(ctx,5000)
    assert len(rows)==5000
    exact=out/'exact.bin'
    (np.arange(256,dtype=np.uint32)[:,None]*np.arange(256,dtype=np.uint32)[None,:]).astype('<u2').tofile(exact)
    report={'status':'running','images':5000,'batch_size':4,'metrics':{},'controls':{}}
    for mode,path in [('baseline',ctx.asset('model')),('hp',PROJECT/'weights/mobilenetv1-hp-sft-all47.tflite'),('lp',PROJECT/'weights/mobilenetv1-lp-perchannel.pt')]:
        if mode not in MODES:continue
        verify(path,FROZEN['mobile'][mode])
        if mode=='lp':
            from training.mobile.perchannel import load, check
            c=replace(context(8),build=out)
            kernel=GpuConvolution(c.tables/'lp.bin',torch.device('cuda'))
            model=load(path,c.asset('model'),kernel,torch.device('cuda'))
            image=torch.from_numpy(m.inputs(c,rows[0]).copy()).to('cuda')
            report['controls'][mode]=check(model,kernel,image,c.tables/'lp.bin')
            if not CONTROL_ONLY:
                result=evaluate(c,rows,{mode:model},{},kernel,torch.device('cuda'),verify_delegate=False,details=True)
                report['metrics'][mode]=dict(result['results'][mode],model_sha256=sha256(path),all_replaced_convolutions=47,weight_quantization='per-channel')
                report['sample_ids']=result['sample_ids']
                (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
                print('COCO',mode,report['metrics'][mode],flush=True)
            del model,kernel
            torch.cuda.empty_cache()
            continue
        c=replace(context(8,path),build=out)
        model=MobileSSD(path).to('cuda');assert len(model.layers)==47
        kernel=GpuConvolution(exact if mode=='baseline' else c.tables/(mode+'.bin'),torch.device('cuda'))
        post=Postprocess(model)
        verified=0
        for control_index,row in enumerate(rows[:2]):
            trace=out/('%s-control%d.trace'%(mode,control_index))
            runtime,counter=m.interpreter(c,mode,trace)
            image=m.inputs(c,row);reference=m.invoke(runtime,image)
            with torch.inference_mode():values=model(torch.from_numpy(image.copy()).to('cuda'),kernel,lp=True,capture=True)
            expected=m.read_trace(trace) if counter else {layer.output:runtime.get_tensor(layer.output).ravel() for layer in model.layers}
            for layer in model.layers:np.testing.assert_array_equal(values[layer.output].cpu().numpy().ravel(),expected[layer.output])
            actual=post(values[model.box_id].cpu().numpy(),values[model.logit_id].cpu().numpy())
            for x,y in zip(actual,reference,strict=True):np.testing.assert_array_equal(x,y)
            verified+=47
            del runtime,counter
        report['controls'][mode]=dict(verified_convolution_tensors=verified,postprocessing_bit_exact=True)
        if CONTROL_ONLY:
            del model,kernel;torch.cuda.empty_cache()
            continue
        result=evaluate(c,rows,{mode:model},{mode:path},kernel,torch.device('cuda'),verify_delegate=False,details=True)
        report['metrics'][mode]=dict(result['results'][mode],model_sha256=sha256(path),all_replaced_convolutions=0 if mode=='baseline' else 47)
        report['sample_ids']=result['sample_ids']
        (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
        print('COCO',mode,report['metrics'][mode],flush=True)
        del model,kernel;torch.cuda.empty_cache()
    if CONTROL_ONLY:
        report.update(status='controls_complete',images=2,available_validation_images=len(rows),metrics={})
    else:report['status']='complete'
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')

def main():
    global CONTROL_ONLY, MODES
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=['lenet','resnet','mobile'])
    parser.add_argument('--output-root',type=Path,default=PROJECT/'results/accuracy')
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--end',type=int)
    parser.add_argument('--mode',choices=['baseline','hp','lp'])
    parser.add_argument('--control-only',action='store_true',help='MobileNet CPU/CUDA equivalence only; does not report full AP')
    args=parser.parse_args()
    CONTROL_ONLY=args.control_only
    if args.mode:MODES=[args.mode]
    torch.set_num_threads(8);torch.set_num_interop_threads(1)
    if args.task!='lenet':
        torch.cuda.set_per_process_memory_fraction(min(.9,12*2**30/torch.cuda.get_device_properties(0).total_memory))
    out=args.output_root/args.task
    if args.end is not None:out=out/('part-%d-%d'%(args.start,args.end))
    out.mkdir(parents=True,exist_ok=True)
    if args.task=='resnet':resnet(out,args.start,args.end)
    elif args.task=='mobile':mobile(out)
    else:lenet(out)
    result=json.loads((out/'results.json').read_text());save(out,result)
if __name__=='__main__':main()
