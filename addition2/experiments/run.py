#!/usr/bin/env python3
"""Portable Vivado entry points for the frozen rebuttal configurations."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n')


def execute(command, cwd, name):
    env = {k:v for k,v in os.environ.items() if k not in {'PYTHONPATH','PYTHONHOME','LD_LIBRARY_PATH'}}
    start = time.time()
    with (cwd/name).open('w') as stream:
        status = subprocess.run(list(map(str,command)),cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT).returncode
    write(cwd/(name+'.status.json'),dict(command=list(map(str,command)),exit_code=status,seconds=time.time()-start))
    if status:
        raise RuntimeError(f'{cwd/name}: command exited {status}')


def sources(case):
    paths = [ROOT/p for p in case['sources']]
    if not all(p.is_file() for p in paths):
        raise FileNotFoundError('Missing source in configuration')
    return paths


def report(path, field):
    match=re.search(r'^\|\s*'+re.escape(field)+r'\s*\*?\s*\|\s*([\d,.]+)',path.read_text(),re.M)
    if not match:raise ValueError(f'Missing {field} in {path}')
    return float(match[1].replace(',',''))


def hardware(name, case, out, vivado):
    out.mkdir(parents=True,exist_ok=True)
    files=sources(case)+[ROOT/p for p in case.get('hardware_extra_sources',[])]
    config='set part {xc7vx330tffg1157-1}\nset top {'+case.get('hardware_top',case['top'])+'}\n'
    config+='set sources [list '+' '.join('{'+str(p)+'}' for p in files)+']\n'
    config+='set generics [list '+' '.join('{'+k+'='+str(v)+'}' for k,v in case['generics'].items())+']\n'
    (out/'config.tcl').write_text(config)
    execute([vivado,'-mode','batch','-nojournal','-nolog','-source',ROOT/'experiments/integer/hardware.tcl','-tclargs',out/'config.tcl',case['threads']],out,'hardware.log')
    data=dict(csv.reader((out/'metrics.tsv').open(),delimiter='\t'))
    lut=report(out/'utilization_routed.rpt','Slice LUTs')
    power=1000*report(out/'power_default.rpt','Slice Logic')
    delay=float(data['delay_ns'])
    write(out/'results.json',dict(case=name,part=data['part'],tool=data['tool'],LUT=lut,
          FF=int(data['ff']),DSP=int(data['dsp']),delay_ns=delay,logic_power_mW=power,
          PDAP_scaled_1e5=power*delay*lut*1e-5,power_method='Vivado default vectorless',
          boundary='full I/O combinational; not OOC; no clock',source_sha256={str(p.relative_to(ROOT)):sha(p) for p in files}))


def precision(name,case,out,vivado):
    if case['signed']:
        print(name+': native signed precision is outside the unsigned SV protocol',flush=True)
        return
    out.mkdir(parents=True,exist_ok=True)
    kind='8bit' if case['bits']==8 else '10M' if name in {'APESM-HHHH','APESM-LLLL'} else '1M'
    bench_name={'8bit':'tb_multiplier8','1M':'tb_multiplier16','10M':'tb_multiplier16_convergence'}[kind]
    original=ROOT/'tb'/(bench_name+'.sv');text=original.read_text()
    active={'8bit':'top_multiplier8_hp','1M':'multiplier16_llll','10M':'multiplier16_hhhh'}[kind]
    text,count=re.subn(r'(?m)^(\s*)'+active+r' dut',r'\1release_dut dut',text)
    if count!=1:raise ValueError('Original SV DUT selection changed')
    # Redirect output paths only; retain sampling and all original statistics.
    text=re.sub(r'"/home/[^"\n]+/convergence_[^"\n]+\.txt"','"'+str(out/'convergence.txt')+'"',text)
    (out/'original_tb.sv').write_text(text)
    n=case['bits'];params=' #('+','.join('.'+k+'('+str(v)+')' for k,v in case['generics'].items())+')' if case['generics'] else ''
    ports=','.join('.'+p+'('+x+')' for p,x in zip(case['ports'],['A_multiplicand','B_multiplier','final_product']))
    (out/'ports.v').write_text(f'module release_dut(input [{n-1}:0] A_multiplicand,B_multiplier,output [{2*n-1}:0] final_product);\n'+case['top']+params+' core('+ports+');\nendmodule\n')
    observer='module observer; final begin $display("ORIGINAL_SV_RESULT samples=%0d error_sum=%0d MED=%.12f MRED_pct=%.12f NMED_pct=%.12f",'+bench_name+'.total_cases,'+bench_name+'.error_sum,'+bench_name+'.MED,'+bench_name+'.MRED*100.0,'+bench_name+'.NMED*100.0);end endmodule\n'
    (out/'observer.sv').write_text(observer)
    files=sources(case);bins=vivado.parent;vhdl=[p for p in files if p.suffix in {'.vhd','.vhdl'}]
    if vhdl:execute([bins/'xvhdl',*vhdl],out,'vhdl.log')
    execute([bins/'xvlog','--sv',out/'original_tb.sv',out/'ports.v',out/'observer.sv',bins.parent/'data/verilog/src/glbl.v',*[p for p in files if p not in vhdl]],out,'compile.log')
    execute([bins/'xelab','--relax','--mt','2','-L','unisim','-L','unisims_ver',bench_name,'observer','glbl','-s','precision'],out,'elaborate.log')
    (out/'run.tcl').write_text('run all\nquit\n')
    execute([bins/'xsim','precision','-tclbatch',out/'run.tcl'],out,'simulation.log')
    m=re.search(r'ORIGINAL_SV_RESULT samples=(\d+) error_sum=(\d+) MED=(\S+) MRED_pct=(\S+) NMED_pct=(\S+)',(out/'simulation.log').read_text())
    if not m:raise ValueError('Original SV statistics not found')
    write(out/'results.json',dict(case=name,samples=int(m[1]),error_sum=int(m[2]),MED=float(m[3]),MRED_percent=float(m[4]),NMED_percent=float(m[5]),original_tb_sha256=sha(original),statistics_logic_changed=False,method='original SV + full core RTL on XSim'))


def mx(name,case,out,vivado):
    out.mkdir(parents=True,exist_ok=True)
    config='set root {'+str(ROOT)+'}\nset job '+name+'\nset top '+case['top']+'\nset part '+case['part']+'\nset generics {'+case['generics']+'}\n'
    for p in sources(case):config+=('read_verilog -sv ' if p.suffix=='.sv' else 'read_verilog ')+'{'+str(p)+'}\n'
    (out/'sources.tcl').write_text(config)
    clk='i_clk' if name.startswith('apesm') or case['group']=='multiplier' else 'clk'
    (out/'clock.xdc').write_text('create_clock -period 10.0 -name clk -add [get_ports '+clk+']\n')
    execute([vivado,'-mode','batch','-nojournal','-nolog','-source',ROOT/'experiments/mx/trial.tcl','-tclargs',out/'sources.tcl','10.0'],out,'trial.log')
    selected=out
    if case['group']=='array':
        selected=out/'final';selected.mkdir(exist_ok=True)
        execute([vivado,'-mode','batch','-nojournal','-nolog','-source',ROOT/'experiments/mx/implement.tcl','-tclargs',out/'synthesized.dcp',case['period_ns']],selected,'implementation.log')
    power=selected/('power_vectorless.rpt' if case['group']=='array' else 'power_default_activity.rpt')
    metrics=next(csv.DictReader((selected/('trial.tsv' if case['group']=='array' else 'metrics.tsv')).open(),delimiter='\t'))
    row=dict(case=name,part=case['part'],LUT=report(selected/'utilization.rpt','CLB LUTs'),FF=report(selected/'utilization.rpt','CLB Registers'),DSP=report(selected/'utilization.rpt','DSPs'),period_ns=case['period_ns'],frequency_MHz=1000/case['period_ns'],total_power_W=report(power,'Total On-Chip Power (W)'),setup_WNS_ns=float(metrics['wns_ns']),internal_hold_ns=float(metrics['internal_whs_ns']),power_method='Vivado default vectorless',frequency_claim='replay selected point; not a new Fmax search')
    if case['group']=='array':
        row['logic_power_mW']=1000*report(power,'CLB Logic')
        row['GMAC_per_s']=64/case['period_ns'];row['GMAC_per_s_per_W']=row['GMAC_per_s']/row['total_power_W']
        cones=selected/'cones';cones.mkdir(exist_ok=True)
        execute([vivado,'-mode','batch','-nojournal','-nolog','-source',ROOT/'experiments/mx/inspect_cones.tcl','-tclargs',selected/'routed.dcp',cones],selected,'cones.log')
        row['LUT_breakdown']=breakdown(cones,int(row['LUT']))
    else:row['delay_ns']=float(metrics['datapath_ns'])
    write(out/'results.json',row)
    if row['setup_WNS_ns']<0 or row['internal_hold_ns']<0:raise RuntimeError('Timing failed; reports preserved')


def breakdown(folder,total):
    def key(row):return row['loc']+'/'+row['bel'].split('/')[-1].split('.')[-1][0]
    all_luts={key(r) for r in csv.DictReader((folder/'primitive_cells.tsv').open(),delimiter='\t') if r['ref_name'].startswith('LUT')}
    membership=defaultdict(set)
    for r in csv.DictReader((folder/'logic_cones.tsv').open(),delimiter='\t'):
        membership[key(r)].add('output' if r['group']=='output_ports' else r['group'])
    c=Counter()
    for k in all_luts:
        groups=membership[k];c[next(iter(groups)) if len(groups)==1 else 'shared' if groups else 'unclassified']+=1
    assert len(all_luts)==total and sum(c.values())==total
    return dict(total=total,multiplication=c['product']+c['alignment'],accumulation=c['accumulation'],output_and_other=c['output']+c['shared']+c['unclassified'],raw=dict(c))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['hardware','precision','mx','list'])
    p.add_argument('--cases',nargs='+');p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--vivado',default=os.environ.get('VIVADO','vivado'))
    p.add_argument('--output',type=Path,default=ROOT/'build');p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();catalog=json.loads((ROOT/'configs'/('mx.json' if a.action=='mx' else 'integer.json')).read_text())
    names=a.cases or list(catalog)
    if any(n not in catalog for n in names):raise ValueError('Unknown case; use make list')
    if a.action=='list' or a.dry_run:
        for name in names:print(name,json.dumps(catalog[name]))
        return
    found=shutil.which(a.vivado)
    if not found and not Path(a.vivado).is_file():raise SystemExit('Vivado not found; source settings64.sh or set VIVADO=/path/to/vivado')
    vivado=Path(found or a.vivado).resolve()
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futures=[pool.submit({'hardware':hardware,'precision':precision,'mx':mx}[a.action],n,catalog[n],(a.output/a.action/n).resolve(),vivado) for n in names]
        for f in futures:f.result()


if __name__=='__main__':main()
