#!/usr/bin/env python3
"""Readable revisions; source measurements and original figures remain unchanged."""
import csv
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

parser=argparse.ArgumentParser()
parser.add_argument('--figure',choices=['all','bars','tradeoffs'],default='all')
parser.add_argument('--data-dir',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
ROOT = args.data_dir.resolve()
OUT = args.output.resolve()
OUT.mkdir(exist_ok=True)
for name in ('times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf'):
    font_path=Path('/usr/share/fonts/truetype/msttcorefonts')/name
    if font_path.exists():font_manager.fontManager.addfont(str(font_path))
plt.rcParams.update({'font.family':['Times New Roman','DejaVu Serif'], 'font.size':16,
    'axes.labelweight':'bold', 'axes.linewidth':1.5, 'xtick.major.width':1.5,
    'ytick.major.width':1.5, 'pdf.fonttype':42, 'ps.fonttype':42,
    'savefig.dpi':600, 'mathtext.fontset':'stix'})
with (ROOT/'data_ablation_raw.csv').open() as f:
    rows = {r['design']:r for r in csv.DictReader(f)}
order = ['baseline','remove_a','remove_b','remove_c','remove_bc']
labels = ['APESM-HP','APESM-A','APESM-B','APESM-C','APESM-BC']
colors = ['#9C3A38','#286678','#e46c0a','#5ea35c','#9362aa']

def finish(fig, name):
    for ax in fig.axes:
        ax.tick_params(labelsize=16, length=5.5, pad=5)
        for t in ax.get_xticklabels()+ax.get_yticklabels():
            t.set_fontweight('bold')
    for ext in ('png','pdf','svg'):
        fig.savefig(OUT/(name+'.'+ext))  # Fixed canvas; no content-dependent crop.
    plt.close(fig)

if args.figure in ('all','bars'):
    # Four zero-based linear bar charts in a balanced 2-by-2 grid.
    fig,axes=plt.subplots(2,2,figsize=(8.8,10.2))
    axes=axes.ravel()
    fig.subplots_adjust(left=.095,right=.98,bottom=.135,top=.945,wspace=.29,hspace=.60)
    settings=[('lut_routed','LUTs',90,np.arange(0,91,15),'.0f'),
     ('logic_power_mw','Power (mW)',750,np.arange(0,751,150),'.0f'),
     ('delay_ns','Delay (ns)',12,np.arange(0,13,3),'.3f'),
     ('mred_percent','MRED (%)',5.3,np.arange(0,6,1),'.3f')]
    for i,(ax,(key,title,ymax,ticks,fmt)) in enumerate(zip(axes,settings)):
        values=[float(rows[k][key]) for k in order]
        ax.set_axisbelow(True)
        ax.grid(axis='y',linestyle='--',color='#d5d5d5',linewidth=1)
        ax.bar(np.arange(5),values,width=.55,color=colors,edgecolor='#333333',linewidth=.6,zorder=3)
        ax.axhline(values[0],color=colors[0],linestyle='--',linewidth=1.5,label='APESM-HP',zorder=4)
        for j,v in enumerate(values):
            ax.text(j,v+ymax*.025,format(v,fmt),ha='center',va='bottom',fontsize=14,fontweight='bold')
        ax.set_xticks(np.arange(5),labels,rotation=45,ha='right',rotation_mode='anchor')
        ax.set_ylim(0,ymax); ax.set_yticks(ticks); ax.set_xlim(-.6,4.6)
        ax.set_title(title,fontsize=21,fontweight='bold',pad=12)
        leg=ax.legend(loc='upper right',fontsize=12,framealpha=1,fancybox=False,edgecolor='#bcbcbc',handlelength=1.3,borderpad=.3)
        ax.text(.5,-.37,f'({chr(97+i)})',transform=ax.transAxes,ha='center',fontsize=20,fontweight='bold')
    finish(fig,'ablation_results')

if args.figure in ('all','tradeoffs'):
    # Paired scatter / relative-change figure; no point jitter or modified measurements.
    fig,(ax,bx)=plt.subplots(1,2,figsize=(14.2,5.9),gridspec_kw={'width_ratios':[1,1]})
    fig.subplots_adjust(left=.075,right=.98,bottom=.19,top=.96,wspace=.27)
    # Match comparison designs to the selected 8-bit table; retain measured ablation data.
    reference_path=ROOT/'data_8bit.csv'
    with reference_path.open() as f:
        references=[r for r in csv.DictReader(f) if r['NMED_percent']!='']
    with (ROOT/'data_ablation.csv').open() as f:
        previous=list(csv.DictReader(f))
    internal_labels=['APESM-HP','APESM-A','APESM-B','APESM-C','APESM-BC']
    points=[next(p for p in previous if p['label']==label) for label in internal_labels]
    # Both panels derive from precisely the same Table III values.
    from decimal import Decimal, ROUND_HALF_UP
    canonical = {}
    for ident, label in zip(order, labels):
        canonical[label] = {key: str(Decimal(rows[ident][key]).quantize(Decimal('.001'), rounding=ROUND_HALF_UP))
                            for key in ('nmed_percent', 'pdap_paper_scaled')}
    for point in points:
        point.update(canonical[point['label']])

    reference_styles={
     'APESM-LP':('star','#F59595'),
     'LM-1':('circle','#E69F00'),'LM-2':('circle','#008500'),
     'ACCA-1111':('triangle','#E69F00'),'NCCA-1134':('triangle','#1747e8'),
     'FPGA-AC1':('square','#1747e8'),'FPGA-AC2':('square','#008500'),
     'Cc':('hexagon','#E69F00'),'EVO-GJM':('thin_diamond','#1747e8'),
     'SMA-DACC':('diamond','#008500'),
     'LHAM1':('triangle_down','#8d52a2'),'LHAM2':('triangle_down','#b65f27')}
    for r in references:
        name=r['Design']
        if name=='APESM-HP':continue  # Internal baseline must stay paired with the measured b-panel.
        shape,color=reference_styles[name]
        points.append({'label':name,'group':'APESM' if name.startswith('APESM') else 'Prior work',
            'marker':shape,'color':color,'nmed_percent':r['NMED_percent'],
            'pdap_paper_scaled':r['PDAP_scaled_1e5'],
            'source':'mul8.csv','source_label':name})
    assert {p['label'] for p in points}=={r['Design'] for r in references}|set(internal_labels)
    assert len(points)==17
    assert all(all(p[k]==canonical[p['label']][k] for k in canonical[p['label']]) for p in points if p['label'] in internal_labels)
    with (OUT/'data_ablation.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(previous[0]));writer.writeheader();writer.writerows(points)
    audit={'data':str(reference_path),'reference_sha256':hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        'reference_points':len(references),'ablation_only_points':4,'total_points':len(points),
        'excluded_table_row':'Default exact: no NMED in the source table',
        'comparison_labels':[r['Design'] for r in references],
        'ablation_values_preserved':True,'right_panel_preserved':True,
        'removed_non_table_labels':['Ca','MODA-1334'],'normalized_label':'SMA-dacc -> SMA-DACC',
        'note':'Reference designs use selected 8-bit table values. APESM-HP remains the measured ablation baseline, not replaced by the original-paper value.'}
    (OUT/'alignment_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
    markers={'star':'*','circle':'o','triangle':'^','square':'s','hexagon':'h','thin_diamond':'d','diamond':'D','triangle_down':'v'}
    for p in points:
        star=p['marker']=='star'
        ax.scatter(float(p['nmed_percent']),float(p['pdap_paper_scaled']),
            marker=markers[p['marker']],s=175 if star else 95,
            facecolors=p['color'] if star else 'white',edgecolors='#333333' if star else p['color'],
            linewidths=1.3 if star else 1.7,label=p['label'],zorder=4)
    ax.set_xscale('linear');ax.set_yscale('linear')
    ax.set_xlim(-.075,3);ax.set_ylim(0,8)
    ax.set_xticks(np.arange(0,3.01,.5));ax.set_yticks(np.arange(0,9,1))
    ax.set_xlabel('NMED (%)',fontsize=21,labelpad=12)
    ax.set_ylabel(r'PDAP (ns·mW·LUTs·$\mathbf{10^{-5}}$)',fontsize=20,labelpad=10)
    ax.grid(linestyle='--',color='#d5d5d5',linewidth=1)
    ax.legend(loc='upper right',ncol=3,fontsize=11.5,framealpha=1,fancybox=False,
        edgecolor='#bcbcbc',handlelength=1.2,handletextpad=.35,columnspacing=.7,
        borderpad=.45,labelspacing=.45)
    from decimal import Decimal, ROUND_HALF_UP
    relative_rows = {k: dict(v) for k, v in rows.items()}
    for value in relative_rows.values():
        for key in ('nmed_percent', 'pdap_paper_scaled'):
            value[key] = str(Decimal(str(value[key])).quantize(Decimal('.001'), rounding=ROUND_HALF_UP))
    base=relative_rows['baseline']
    y=np.arange(4)
    for key,dy,color,label in [('nmed_percent',-.17,'#9C3A38','NMED'),('pdap_paper_scaled',.17,'#31859c','PDAP')]:
        vals=[(float(relative_rows[k][key])/float(base[key])-1)*100 for k in order[1:]]
        bx.barh(y+dy,vals,height=.28,color=color,label=label,zorder=3)
        for yi,v in zip(y+dy,vals):
            bx.text(v+(4 if v>=0 else -4),yi,f'{v:+.2f}%',ha='left' if v>=0 else 'right',va='center',fontsize=17,fontweight='bold')
    bx.axvline(0,color='#666666',linestyle='--',linewidth=1.4)
    bx.set_yticks(y,labels[1:]);bx.invert_yaxis()
    bx.set_xlim(-115,310);bx.set_xticks(np.arange(-100,301,50))
    bx.set_ylim(3.65,-.95)
    bx.grid(axis='x',linestyle='--',color='#d5d5d5',linewidth=1)
    bx.set_axisbelow(True)
    bx.set_xlabel('Relative change from APESM-HP (%)',fontsize=18,labelpad=12)
    bx.legend(loc='upper right',ncol=2,fontsize=15,framealpha=1,fancybox=False,edgecolor='#bcbcbc')
    bx.text(0,-.60,'APESM-HP',ha='center',fontsize=15,fontweight='bold')
    for i,a in enumerate((ax,bx)):
        a.text(.5,-.23,f'({chr(97+i)})',transform=a.transAxes,ha='center',fontsize=20,fontweight='bold')
    fig.align_xlabels((ax,bx))
    # Confirm the paired plot frames are equal and all bar-value labels fit inside.
    fig.canvas.draw()
    assert np.allclose(ax.get_position().bounds[1:], bx.get_position().bounds[1:])
    renderer=fig.canvas.get_renderer()
    frame=bx.get_window_extent(renderer)
    for t in bx.texts:
        if t.get_text().endswith('%'):
            box=t.get_window_extent(renderer)
            assert box.x0 >= frame.x0+2 and box.x1 <= frame.x1-2, t.get_text()
    finish(fig,'ablation_tradeoffs')
print(OUT)
