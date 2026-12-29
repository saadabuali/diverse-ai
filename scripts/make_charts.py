#!/usr/bin/env python3
"""Generate README figures from audited CSVs. No training or fabricated values."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]; E=ROOT/'experiments'; OUT=ROOT/'docs'/'figures'; OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#334155','xtick.color':'#334155','ytick.color':'#334155','text.color':'#172b42','axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
TEAL='#087f8c'; BLUE='#526d91'; GRAY='#94a3b8'; AMBER='#b76a22'
def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=170,bbox_inches='tight',pad_inches=.2);plt.close(fig)
def bars(labels,values,title,subtitle,name,limit=100,unit='%',colors=None):
    fig,ax=plt.subplots(figsize=(9,4.1));pos=np.arange(len(labels));ax.barh(pos,values,color=colors or [TEAL]*len(labels),height=.55);ax.set_yticks(pos,labels);ax.invert_yaxis();ax.set_xlim(0,limit);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True);ax.spines['left'].set_visible(False);ax.set_xlabel('Coverage (%)' if unit=='%' else unit)
    for y,v in zip(pos,values):ax.text(v+limit*.015,y,f'{v:.2f}{unit if unit=="%" else ""}',va='center',fontsize=10)
    fig.text(.02,.98,title,ha='left',va='top',fontsize=16,weight='bold');fig.text(.02,.89,subtitle,va='top',fontsize=10,color='#475569');fig.tight_layout(rect=[0,0,1,.83]);finish(fig,name)

d=pd.read_csv(E/'exp012'/'validation_results.csv');s=d[d.decoder=='stream'];p=s.groupby(['task','model']).b8_cov.mean().unstack();order=['factorial','entangled','interaction','routes'];labels=['Compositional','Entangled','Interactions','Route planning'];x=np.arange(4);fig,ax=plt.subplots(figsize=(9,4.8));w=.25
for i,(m,label,color) in enumerate([('dense_matched','Full-size dense',BLUE),('fused_orthinit','Full-size SCN',TEAL),('compact_orthinit','Compact SCN',GRAY)]):
    vals=p.loc[order,m];rect=ax.bar(x+(i-1)*w,vals,w*.94,color=color,label=label);ax.bar_label(rect,fmt='%.1f',fontsize=8,padding=2)
ax.set_xticks(x,labels);ax.set_ylim(0,108);ax.set_ylabel('Distinct reference coverage (%)');ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);fig.legend(loc='lower center',bbox_to_anchor=(.5,.015),ncol=3,frameon=False);fig.text(.02,.98,'Experiment 012 | Coverage with the same streaming decoder',ha='left',va='top',fontsize=15,weight='bold');fig.text(.02,.90,'10 fresh seeds • 800 ms training / 8 ms inference allowances • 256 contexts per batch',va='top',fontsize=10,color='#475569');fig.tight_layout(rect=[0,.09,1,.85]);finish(fig,'coverage_by_task')
a=d[d.model=='fused_orthinit'].groupby('decoder').mean(numeric_only=True);order=['iid','stratified','structured','stream'];bars(['IID random','Stratified random','Structured bank','Streaming Gray'],a.loc[order,'b8_cov'].tolist(),'Experiment 012 | Decoder comparison','Same trained SCN • 8 ms allowance • streaming is capped at 256 proposals','decoder_coverage',limit=106,colors=[GRAY,GRAY,BLUE,TEAL]);
fig,axes=plt.subplots(1,2,figsize=(9,3.8));order=['iid','stream'];
for ax,col,label,scale in [(axes[0],'b8_ms','Actual inference CPU (ms)',1),(axes[1],'peak_tensor_bytes','Peak additional tensors (KiB)',1024)]:
    vals=a.loc[order,col]/scale;rect=ax.bar(['IID random','Streaming'],vals,color=[GRAY,TEAL],width=.55);ax.bar_label(rect,fmt='%.2f',padding=3);ax.set_ylim(0,max(vals)*1.25);ax.set_ylabel(label);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.text(.02,.98,'Experiment 012 | Decoder resource measurements',ha='left',va='top',fontsize=15,weight='bold');fig.text(.02,.88,'CPU: deadline trials. Memory: fixed 32-attempt profiler subset; not process RAM.',va='top',fontsize=10,color='#475569');fig.tight_layout(rect=[0,0,1,.82]);finish(fig,'decoder_resources')
d=pd.read_csv(E/'exp016'/'validation.csv').groupby('model').mean(numeric_only=True);order=['direct','marginal','sampled','mode50','direct_total','full_total'];bars(['Compact direct','Marginal KD','Sampled KD','Mode KD','Compact direct (total CPU)','Full-size direct (total CPU)'],d.loc[order,'f256_cov'].tolist(),'Experiment 016 | Teacher cost changes the verdict','10 fresh seeds • 5 tasks • exactly 256 proposals • total CPU controls include teacher cost','distillation',limit=105,colors=[GRAY,GRAY,GRAY,TEAL,BLUE,BLUE]);
