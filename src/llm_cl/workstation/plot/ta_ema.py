import csv
from pathlib import Path
FIGURES = Path(__file__).resolve().parents[4] / "output" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
data_dir = Path(__file__).resolve().parents[4] / "output" / "merge" / "ta_ema_figure"
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
with open(data_dir/'model_merge_all.csv') as f:
 data={(r['source'],r['method']):float(r['ACC']) if r['ACC'] else np.nan for r in csv.DictReader(f) if r['model']=='llama3b' and r['source'] in ['cl_full','cl_lora']}
ts=['ta0.1','soup','ta0.25','ta0.5','ta0.75','ta1']
X=np.array([.1,1/6,.25,.5,.75,1.])
seq=data['cl_full','seq']
seq_lora=data['cl_lora','seq']
ink='#172b43'; blue='#1c628e'; rust='#bf512b'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#64798e','axes.linewidth':.85,'xtick.color':ink,'ytick.color':ink,'text.color':ink,'axes.labelcolor':ink,'pdf.fonttype':42,'mathtext.fontset':'dejavusans'})
for compact in (True,):
 w,h=(3.32,1.65) if compact else (6.75,2.38)
 fig,axs=plt.subplots(1,2,figsize=(w,h),sharey=True,gridspec_kw={'width_ratios':[5,6]})
 fig.subplots_adjust(left=.117 if compact else .077,right=.995 if compact else .986,bottom=.256 if compact else .205,top=.956 if compact else .86,wspace=.096 if compact else .08)
 ticksize=6.5 if compact else 8.4
 fs=7.3 if compact else 9.4
 lw=1.15 if compact else 1.6
 for i,ax in enumerate(axs):
  tags=ts[:4] if i==0 else ['ema_b'+v for v in ('0.5','0.8','0.9','0.95','0.99','1')]
  labels=['0.1','1/6','0.25','0.5'] if i==0 else ['0.5','0.8','0.9','0.95','0.99','1']
  x=np.arange(len(tags))
  ax.set_xlim(-.39,len(x)-.61);ax.set_ylim(25,50)
  ax.set_yticks(range(25,51,5));ax.set_xticks(x,labels)
  ax.tick_params(length=2,width=.65,pad=2.4,labelsize=ticksize)
  ax.set_axisbelow(True)
  for tick in [35,40,50]: ax.axhline(tick,ls=(0,(3,2)),color='#d9e1e9',lw=.57,zorder=0)
  ax.set_xlabel(([r'(a) TA $\lambda$',r'(b) EMA $\beta$'] if compact else [r'(a) Task arithmetic $\lambda$',r'(b) Trajectory EMA $\beta$'])[i],labelpad=3.1,fontsize=fs,weight='bold')
  if i==0: ax.set_ylabel('ACC (%)',fontsize=fs,labelpad=2.1,weight='bold')
  else:ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False)
  ax.axhline(seq_lora,color='#505e71',ls=(0,(4,2)),lw=lw*.77,zorder=1)
  if i==0:
   ax.annotate(f'SeqLoRA {seq_lora:.2f}',xy=(.045,seq_lora),xycoords=('axes fraction','data'),xytext=(0,2.1),textcoords='offset points',ha='left',va='bottom',color='#505e71',weight='bold',fontsize=6.7)
  ax.axhline(seq,color='#505e71',ls=(0,(4,2)),lw=lw*.77,zorder=1)
  if i==0:
   ax.annotate(f'SeqFull {seq:.2f}',xy=(.045,seq),xycoords=('axes fraction','data'),xytext=(0,2.1),textcoords='offset points',ha='left',va='bottom',color='#505e71',weight='bold',fontsize=6.7)
  for s,label,color,marker in [('cl_full','Full',blue,'o'),('cl_lora','LoRA',rust,'s')]:
   y=np.array([data[s,t] for t in tags])
   ix=np.nanargmax(y)
   assert ix==(2 if not i else (1 if s=='cl_full' else 3))
   ax.plot(x,y,marker=marker,ms=lw*2.9 if marker=='o' else lw*2.45,lw=lw,color=color,mfc='white' if marker=='s' else color,mec=color,mew=lw*.66 if marker=='s' else .5,label=label,zorder=3)
   if not i and s=='cl_lora':ax.plot(0,data['cl_full','ta0.1'],'o',ms=lw*1.32,mew=0,color=blue,zorder=4)
   dx,dy=({(0,'cl_full'):(0,3.8),(0,'cl_lora'):(-10,-5.1),(1,'cl_full'):(0,3.7),(1,'cl_lora'):(0,-5.1)}[i,s])
   if not compact:dy*=1.33
   ax.annotate(f'{y[ix]:.2f}',(ix,y[ix]),xytext=(dx,dy),textcoords='offset points',ha='center',va='bottom' if dy>0 else 'top',fontsize=ticksize,color=color,weight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=.18))
 hh,ll=axs[0].get_legend_handles_labels()
 opts=dict(frameon=False,fontsize=6.7,handlelength=1.52,handletextpad=.43,borderaxespad=0,borderpad=0,loc='center')
 axs[1].legend(hh,ll,bbox_to_anchor=(.635,.099),ncol=2,columnspacing=1.1,**opts)
 for ext in ('pdf','png'):fig.savefig(FIGURES / f'llama3b_ta_ema.{ext}',dpi=360)
