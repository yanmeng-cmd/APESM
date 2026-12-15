#!/usr/bin/env python3
"""Render the accepted paper layouts from explicit table CSV inputs."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def write(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'data')
    p.add_argument('--output',type=Path,default=ROOT/'build/plots')
    p.add_argument('--figure',choices=['all','pareto','ablation'],default='all')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    inputs=a.output/'inputs';inputs.mkdir(exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'apesm-paper-mpl'))
    q=lambda value:Decimal(str(value)).quantize(Decimal('.001'),rounding=ROUND_HALF_UP)
    tables={bits:read(a.input/f'mul{bits}.csv') for bits in ([8,16] if a.figure in ['all','pareto'] else [8])}
    for bits,rows in tables.items():
        if len(rows)!=(14 if bits==8 else 11):
            raise ValueError(f'Table II {bits}-bit input is incomplete; use data/ or finish the measured table first.')
    if a.figure in ['all','pareto']:
        spec=importlib.util.spec_from_file_location('accepted_pareto_style',ROOT/'plots/pareto_style.py')
        style=importlib.util.module_from_spec(spec);spec.loader.exec_module(style);style.ROOT=a.output
        def values(rows):
            return [(r['Design'],float(r['Logic_power_mW']),float(r['Latency_ns']),int(r['LUTs']),
                     float(r['MRED_percent']) if r['MRED_percent'] else None,
                     float(r['NMED_percent']) if r['NMED_percent'] else None,
                     float(r['PDAP_scaled_1e5'])) for r in rows]
        ticks=style.np.arange(0,3.01,.5)
        style.plot(values(tables[8]),8,style.styles8,ticks,None,[f'{x:g}' for x in ticks],(0,8),style.np.arange(0,9,1))
        selection=[0,4,5,6,7,8,9,10,12,13,14]
        style.plot(values(tables[16]),16,[style.styles16[i] for i in selection],ticks,None,[f'{x:g}' for x in ticks],(0,180),style.np.arange(0,181,30))
    if a.figure in ['all','ablation']:
        shutil.copy2(a.input/'mul8.csv',inputs/'data_8bit.csv')
        shutil.copy2(a.input/'ablation.csv',inputs/'data_ablation_raw.csv')
        rows=read(a.input/'ablation.csv')
        names=['APESM-HP','APESM-A','APESM-B','APESM-C','APESM-BC']
        colors=['#9C3A38','#286678','#e46c0a','#5ea35c','#9362aa']
        points=[dict(label=name,group='APESM',marker='star',color=color,nmed_percent=str(q(row['nmed_percent'])),
                     pdap_paper_scaled=str(q(row['pdap_paper_scaled'])),source='explicit Table III input',source_label=name)
                for name,color,row in zip(names,colors,rows)]
        write(inputs/'data_ablation.csv',points)
        subprocess.run([sys.executable,'-B',str(ROOT/'plots/ablation.py'),'--data-dir',str(inputs),'--output',str(a.output),'--figure','all'],check=True)
        baseline=points[0];relative=[]
        for point in points[1:]:
            for key in ['nmed_percent','pdap_paper_scaled']:
                value=(Decimal(point[key])/Decimal(baseline[key])-1)*100
                relative.append(dict(Design=point['label'],Metric=key,Value=point[key],Baseline=baseline[key],Relative_percent=str(value.quantize(Decimal('.01'),rounding=ROUND_HALF_UP))))
        write(a.output/'ablation_relative_changes.csv',relative)
    provenance={str(path.name):hashlib.sha256(path.read_bytes()).hexdigest()
                for path in a.input.glob('*.csv')}
    (a.output/'plot_inputs.json').write_text(json.dumps(dict(input_directory=str(a.input.resolve()),input_sha256=provenance,
          relative_change_protocol='Table III values rounded to three decimals; relative percentages rounded to two decimals',
          axes='linear uniformly spaced',pareto_canvas_inches=[7.1,4.65]),indent=2)+'\n')
    print(a.output)


if __name__=='__main__':main()
