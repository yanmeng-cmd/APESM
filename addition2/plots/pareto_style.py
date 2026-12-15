#!/usr/bin/env python3
"""Accepted Pareto plotting style; numerical inputs are supplied by plot.py."""
from pathlib import Path
import os,csv,json
os.environ.setdefault('MPLCONFIGDIR','/tmp/apesm-mpl-revision')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parent
for fn in ['times.ttf','timesbd.ttf','timesi.ttf','timesbi.ttf']:
 font_path=Path('/usr/share/fonts/truetype/msttcorefonts')/fn
 if font_path.exists():font_manager.fontManager.addfont(str(font_path))
plt.rcParams.update({'font.family':['Times New Roman','DejaVu Serif'],'font.size':13,'axes.labelweight':'bold','axes.labelsize':18,'xtick.labelsize':13,'ytick.labelsize':14,'pdf.fonttype':42,'ps.fonttype':42,'mathtext.fontset':'stix','axes.linewidth':1.1,'savefig.facecolor':'white'})
# name, logic power, latency, LUTs, MRED percent, NMED percent, scaled PDAP
styles8=[('*','#d62728'),('*','#f59595'),('o','#E69F00'),('o','#008500'),('^','#E69F00'),('^','#1747e8'),('s','#1747e8'),('s','#008500'),('h','#E69F00'),('d','#1747e8'),('D','#008500'),('v','#8d52a2'),('v','#b65f27')]
styles16=[('*','#bf1717'),('*','#e03a22'),('*','#ed6548'),('*','#f28a73'),('*','#f3aaa1'),('d','#1747e8'),('^','#008500'),('P','#7d4399'),('X','#b46dbd'),('h','#E69F00'),('p','#1747e8'),('<','#c66b10'),('>','#328746'),('s','#d37312'),('s','#9055a5')]
def export_csv(data,path):
 with path.open('w') as f:
  w=csv.writer(f);w.writerow(['Design','Logic_power_mW','Latency_ns','LUTs','MRED_percent','NMED_percent','PDAP_scaled_1e5']);w.writerows(data)
def plot(data,bits,styles,knots,pos,xticklabels,ylim,yticks,stem=None,yknots=None,ypos=None,legend_fontsize=None):
 rows=[r for r in data if r[5] is not None]
 fig,ax=plt.subplots(figsize=(7.1,4.65),dpi=180)
 ax.set_xscale('linear');ax.set_yscale('linear')
 for row,(marker,color) in zip(rows,styles):
  name,*_=row
  star=marker=='*'
  label=name
  if name.startswith('FABM'):label=name.replace('(f=','($f=').replace(')','$)')
  ax.scatter(row[5],row[6],s=210 if star else 117,marker=marker,
    facecolors=color if star else 'none',edgecolors='#292929' if star else color,
    linewidths=.85 if star else 1.75,label=label,zorder=5 if star else 4)
 ax.set_xlim(knots[0]-.025*(knots[-1]-knots[0]),knots[-1]);ax.set_ylim(*ylim)
 ax.set_xticks(knots);ax.set_xticklabels(xticklabels)
 ax.set_yticks(yticks)
 for t in ax.get_xticklabels()+ax.get_yticklabels():t.set_fontweight('bold')
 ax.grid(True,linestyle='--',color='#d4d4d4',linewidth=.85,zorder=0)
 ax.set_axisbelow(True);ax.tick_params(direction='out',length=4,width=1,pad=4)
 ax.set_xlabel('NMED (%)',labelpad=8)
 ax.set_ylabel(r'PDAP (ns·mW·LUTs·$\mathbf{10^{-5}}$)',labelpad=8)
 lg=ax.legend(loc='upper right',bbox_to_anchor=(1,1),ncol=2,fontsize=legend_fontsize if legend_fontsize is not None else (10.1 if bits==8 else 9.6),
  frameon=True,fancybox=False,framealpha=1,edgecolor='#bcbcbc',borderpad=.6,
  labelspacing=.46,columnspacing=1.05,handlelength=1.25,handletextpad=.55,
  markerscale=.88,borderaxespad=.45)
 lg.get_frame().set_linewidth(.8)
 if bits==16 and len([r for r in rows if r[0].startswith('APESM')])>2:
  iz=ax.inset_axes([.69,.25,.275,.285])
  for row,(_,color) in zip(rows[:5],styles[:5]):
   iz.scatter(row[5],row[6],s=48,marker='*',facecolor=color,edgecolor='#292929',linewidth=.6,zorder=4)
  iz.set_xlim(.378,.575);iz.set_ylim(35.5,45.1)
  iz.set_xticks([.389,.555]);iz.set_xticklabels(['0.389','0.555'])
  iz.set_yticks([36,40,44]);iz.tick_params(labelsize=9,length=2,pad=2)
  iz.grid(True,ls='--',color='#dddddd',lw=.55);iz.set_facecolor('white')
  iz.set_title('APESM',fontsize=10,pad=3)
  for sp in iz.spines.values():sp.set_edgecolor('#999999');sp.set_linewidth(.7)
 # Fixed canvas and identical axes/label geometry for side-by-side manuscript placement.
 fig.subplots_adjust(left=.14,right=.985,bottom=.16,top=.965)
 ax.xaxis.set_label_coords(.5,-.14)
 ax.yaxis.set_label_coords(-.105,.5)
 for ext in ['png','pdf','svg']:
  fig.savefig(ROOT/f'{stem or f"apesm_{bits}bit_pdap_nmed"}.{ext}',dpi=600)
 # Verify all plotted values are within the mapping range and all points retained.
 assert len(rows)==len(styles)
 assert all(knots[0]<=r[5]<=knots[-1] and ylim[0]<r[6]<ylim[1] for r in rows)
 plt.close(fig)
