#!/usr/bin/env python3
"""Collect newly measured table values without silently substituting references."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def write(path,rows):
    if not rows:return
    columns=list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)


def rounded(value):
    return str(Decimal(str(value)).quantize(Decimal('.001'),rounding=ROUND_HALF_UP))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=ROOT/'build')
    p.add_argument('--models',type=Path,default=ROOT/'models/results/accuracy')
    p.add_argument('--output',type=Path,default=ROOT/'build/report')
    p.add_argument('--use-paper-fabm',action='store_true',help='Explicitly retain cited signed FABM precision in Table II')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    configs=json.loads((ROOT/'configs/integer.json').read_text())
    measured={}
    for path in (a.runs/'hardware').glob('*/results.json'):
        hardware=json.loads(path.read_text());name=hardware['case'];precision_path=a.runs/'precision'/name/'results.json'
        precision=json.loads(precision_path.read_text()) if precision_path.is_file() else {}
        power=Decimal(str(hardware['logic_power_mW'])).quantize(Decimal('1'),rounding=ROUND_HALF_UP)
        pdap=power*Decimal(str(hardware['delay_ns']))*Decimal(str(hardware['LUT']))*Decimal('.00001')
        measured[name]=dict(Logic_power_mW=str(power),Latency_ns=rounded(hardware['delay_ns']),LUTs=int(hardware['LUT']),
                           MRED_percent=rounded(precision['MRED_percent']) if precision else '',
                           NMED_percent=rounded(precision['NMED_percent']) if precision else '',PDAP_scaled_1e5=rounded(pdap))
    completeness={}
    for bits in [8,16]:
        with (ROOT/'data'/f'mul{bits}.csv').open() as f:reference=list(csv.DictReader(f))
        rows=[];selected_count=0
        for ref in reference:
            label=ref['Design'];case={'Default exact':'Default-exact','ApproxFPGA-5N2':'FPGA-5N2','ApproxFPGA-5KN':'FPGA-5KN','FABM (f=18)':'FABM-18','FABM (f=20)':'FABM-20'}.get(label,label)
            if case not in configs:continue
            selected_count+=1
            if case not in measured:continue
            row=dict(Design=label,**measured[case])
            if case.startswith('FABM') and a.use_paper_fabm:
                row.update(MRED_percent=ref['MRED_percent'],NMED_percent=ref['NMED_percent'],Accuracy_source='original paper; native signed domain')
            if case=='Default-exact':row.update(MRED_percent='',NMED_percent='')
            rows.append(row)
        write(a.output/f'mul{bits}.csv',rows);completeness[f'table_ii_{bits}bit']=[len(rows),selected_count]
        completeness[f'table_ii_{bits}bit_reference_rows']=len(reference)
    ab=[]
    for name,key in [('APESM-HP','baseline'),('APESM-A','remove_a'),('APESM-B','remove_b'),('APESM-C','remove_c'),('APESM-BC','remove_bc')]:
        if name not in measured:continue
        v=measured[name]
        if not v['NMED_percent']:continue
        ab.append(dict(design=key,lut_routed=v['LUTs'],logic_power_mw=v['Logic_power_mW'],delay_ns=v['Latency_ns'],
                       mred_percent=v['MRED_percent'],nmed_percent=v['NMED_percent'],pdap_paper_scaled=v['PDAP_scaled_1e5']))
    write(a.output/'ablation.csv',ab);completeness['table_iii']=[len(ab),5]
    multiplier=[];arrays=[];breakdowns=[]
    for path in (a.runs/'mx').glob('*/results.json'):
        row=json.loads(path.read_text());name=row['case']
        if 'delay_ns' in row:
            multiplier.append(dict(Design=name,Bits=6 if 'e3m2' in name else 8,LUTs=int(row['LUT']),FFs=int(row['FF']),Delay_ns=row['delay_ns']))
        else:
            arrays.append(dict(Design=name,kLUTs=row['LUT']/1000,kFFs=row['FF']/1000,Frequency_MHz=row['frequency_MHz'],
                               Peak_GMAC_s=row['GMAC_per_s'],Total_power_W=row['total_power_W'],Logic_power_mW=row['logic_power_mW'],
                               GMAC_s_per_W=row['GMAC_per_s_per_W'],Timing_passed=row['setup_WNS_ns']>=0 and row['internal_hold_ns']>=0))
            breakdowns.append(dict(Design=name,**row.get('LUT_breakdown',{})))
    for name,rows in [('mx_mul',multiplier),('mx_array',arrays),('mx_lut',breakdowns)]:write(a.output/(name+'.csv'),rows)
    models=[]
    for path in a.models.glob('*/results.json'):
        data=json.loads(path.read_text())
        if data.get('status')!='complete':continue
        task=path.parent.name
        if task in ['mobile','resnet','lenet']:
            required={'mobile':5000,'resnet':49997,'lenet':10000}[task]
            if data.get('images')!=required:continue
            metric='coco_ap' if task=='mobile' else 'top1'
            for mode,score in data['metrics'].items():models.append(dict(Task=task,Mode=mode,Metric=metric,Value=score[metric],Samples=required))
        else:
            for mode,result in data.get('cases',{}).items():
                metric=result['metric'];models.append(dict(Task=task,Mode=mode,Metric=metric,Value=result['metrics'][metric],Batch=result['batch_size'],ORT=result['ort_version']))
    write(a.output/'models.csv',models)
    matrix=a.runs/'matrix_accuracy/accuracy.csv'
    if matrix.exists():
        with matrix.open() as f:values=list(csv.DictReader(f))
        controls=[v for v in values if not v['operator'].startswith('APESM')]
        matrix_rows=[dict(Design=v['operator'],STD=v['STD'],MAE=v['MAE'],MSE=v['MSE'],Source='new RTL lookup-table evaluation') for v in values if v['operator'].startswith('APESM')]
        with (ROOT/'data/accuracy.csv').open() as f:
            cited=[v for v in csv.DictReader(f) if v['Design'].startswith('MX')]
        write(a.output/'accuracy.csv',matrix_rows+cited)
        write(a.output/'accuracy_control.csv',controls)
        completeness['table_viii_measured_APESM']=[len(matrix_rows),6]
        completeness['table_viii_cited_MX']=len(cited)
    completeness.update(table_v=[len(multiplier),5],table_vi=[len(arrays),8],table_vii=[len(breakdowns),8],table_iv=[len(models),21])
    (a.output/'coverage.json').write_text(json.dumps(completeness,indent=2)+'\n')
    print(json.dumps(completeness,indent=2))


if __name__=='__main__':main()
