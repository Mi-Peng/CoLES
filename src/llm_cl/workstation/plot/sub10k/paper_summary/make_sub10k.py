from pathlib import Path
FIGURES = Path(__file__).resolve().parents[6] / "output/figures/sub10k/paper_summary"
FIGURES.mkdir(parents=True, exist_ok=True)

RESULT_DIR = Path(__file__).resolve().parents[6] / 'output/sub10k/paper_summary'

import numpy as np,runpy,csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
p=Path('/scratch/pawsey1015/pmi/llm_cl/output')
m=runpy.run_path(str(p.parent/'src/llm_cl/workstation/metrics/cl_matrix.py'))
score,tasks=m['score'],m['ORDER']
models=['llama1b','llama3b','qwen1.7b','qwen4b']
names=['Llama-3.2-1B','Llama-3.2-3B','Qwen3-1.7B','Qwen3-4B']
labels=['Safety','Math','Func.','Trans.','Plan','Code']
mpl.rcParams.update({'font.family':'DejaVu Serif','pdf.fonttype':42,'font.size':7})
fig,axes=plt.subplots(2,2,figsize=(6.75,4.55))
fig.subplots_adjust(left=.088,right=.995,top=.895,bottom=.12,wspace=.245,hspace=.42)
cmap=mpl.colors.ListedColormap(plt.cm.coolwarm(np.linspace(.08,.92,256)))
rows=[]; detail=[]; stages_csv=[]; paths=[]
for k,(model,name,ax) in enumerate(zip(models,names,axes.flat)):
 [d]=(p/'sub10k/cl_cosine').glob(model+'_20*')
 stages=[p/'pretrain'/model]+[d/f'{i:02}_{t}' for i,t in enumerate(tasks,1)]
 A=np.array([[score(s,t) for t in tasks] for s in stages],float)
 R=A[1:]
 single=[]
 for t in tasks:
  [s]=(p/'sub10k/sft_full_cosine').glob(f'{model}_{t}_20*')
  single.append(score(s,t));paths.append(str(s))
 paths.extend(map(str,stages))
 sft=np.array(single,float)
 assert np.isfinite(A).all() and np.isfinite(sft).all(),(name,A,sft)
 diag=R.diagonal()
 delta=(R[-1]-diag)[:-1]; rel=100*delta/diag[:-1]
 print(name,sft.round(2),R[-1].round(2),R[-1].mean(),delta.mean(),rel.mean())
 for i,t in enumerate(tasks):
  detail.append([name,t,sft[i],diag[i],R[-1,i],delta[i] if i<5 else '',rel[i] if i<5 else ''])
 for t,v in zip(['Base']+tasks,A): stages_csv.append([name,t,*v])
 for method,v,end in [('SFT',sft,'-- & --'),(r'\textit{seq}Full',R[-1],'$%+.2f$ & $%+.2f$'%(delta.mean(),rel.mean()))]:
  prefix=r'\multirow{2}{*}{'+name+'}' if method=='SFT' else ''
  rows.append(' & '.join([prefix,method,*[f'{x:.2f}' for x in v],f'{v.mean():.2f}',end])+r' \\')
 if k<3:rows.append(r'\midrule')
 ax.set(xlim=(0,6),ylim=(7.2,0));ax.axis('off')
 ax.text(3,-1.01,'('+chr(97+k)+') '+name,ha='center',va='center',fontsize=9,weight='bold')
 for j,l in enumerate(labels):ax.text(j+.5,-.36,l,ha='center',va='center',weight='bold',fontsize=6.9)
 for i,l in enumerate(['Base']+labels):
  y=i+(.2 if i else 0)
  ax.text(-.13,y+.5,l,va='center',ha='right',weight='bold' if i in [0,6] else 'normal')
  for j,val in enumerate(A[i]):
   color=cmap(val/A[:,j].max())
   ax.add_patch(Rectangle((j,y),1,1,fc=color,ec='white',lw=.65))
   if i==j+1:ax.add_patch(Rectangle((j+.02,y+.025),.96,.95,fc='none',ec='black',lw=.92,zorder=4))
   ax.text(j+.5,y+.5,f'{val:.2f}',va='center',ha='center',weight='bold' if i==j+1 else 'normal',color='white' if np.dot(color[:3],[.21,.72,.07])<.49 else '#111827')
fig.text(.45,.043,'Score / column peak',ha='right',va='center')
cb=fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap),cax=fig.add_axes([.48,.033,.23,.021]),orientation='horizontal',ticks=[0,.5,1])
cb.ax.tick_params(length=1,pad=1,labelsize=6.5);cb.outline.set_visible(False)
fig.savefig(FIGURES / ('stage_heatmap_sub10k.pdf'))
fig.savefig(FIGURES / ('stage_heatmap_sub10k.png'),dpi=240)
for f,h,data in [('stages',['model','after_task',*tasks],stages_csv),('tasks',['model','task','SFT','seq_diagonal','seq_final','BWT','rBWT_percent'],detail)]:
 with open(RESULT_DIR / ('sub10k_'+f+'.csv'),'w') as fp:
  w=csv.writer(fp);w.writerow(h);w.writerows(data)
(RESULT_DIR / 'runs.txt').write_text('\n'.join(paths))
(RESULT_DIR / 'table_sub10k.tex').write_text(r'''\begin{table*}[t]
\centering
\caption{CoLES with 10K training examples per task. SFT reports independent single-task runs and \textit{seq}Full reports scores after the final stage. ACC averages all six scores (BLEU for Translation and percentages for the other tasks). BWT and rBWT average absolute and relative changes from each task's own stage to the final stage over the first five tasks.}
\label{tab:sub10k}
\footnotesize
\setlength{\tabcolsep}{2pt}
\renewcommand{\arraystretch}{1.12}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrrrr@{}}
\toprule
Model & Method & Safety & Math & Func. & Trans. & Plan & Code & ACC & BWT & rBWT (\%) \\
\midrule
'''+'\n'.join(rows)+r'''
\bottomrule
\end{tabular*}
\end{table*}
''')
