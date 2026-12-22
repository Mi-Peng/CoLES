from pathlib import Path
FIGURES = Path(__file__).resolve().parents[5] / "output/figures/qwen17b_bwt_lnp"
FIGURES.mkdir(parents=True, exist_ok=True)

RESULT_DIR = Path(__file__).resolve().parents[5] / 'output/qwen17b_bwt_lnp'

import runpy
_config = runpy.run_path(str(RESULT_DIR / 'config_runs.py'))
root, out, here, runs = (_config[k] for k in ('root', 'out', 'here', 'runs'))
import csv,json,runpy,numpy as np
ws=runpy.run_path(str(root/'src/llm_cl/workstation/plot/plot_all_models_plasticity_1x6.py'))
ts=ws['ORDER']
base=out/'pretrain/qwen1.7b'
lnp=ws['read_grad_sq']
b=np.array([lnp(base,t) for t in ts])
assert np.all(np.isfinite(b)&(b>0))
rows=[]
for name,d in runs.items():
 final=d/'06_code'
 diag=np.array([ws['read_score'](d/s,t) for t,s in zip(ts,ws['STAGES'])])
 scores=np.array([ws['read_score'](final,t) for t in ts])
 bwt=np.mean((scores-diag)[:-1])
 assert np.isfinite(bwt)
 vals=[]
 for t in ts:
  p=final/'ablation'/('grad_norm_'+t+'.summary.json')
  if not p.exists():
   vals.append(None);continue
  info=json.loads(p.read_text())
  ref=json.loads((base/'ablation'/p.name).read_text())
  assert all(info[k]==ref[k] for k in ['task','max_seq_length','dtype','max_samples_per_benchmark','num_samples']), (name,t)
  val=lnp(final,t)
  assert np.isfinite(val) and val>0
  vals.append(val)
 y=100*np.mean(np.array(vals)/b) if None not in vals else None
 print(name,'ACC %.2f BWT %+.2f'%(scores.mean(),bwt),'LNP',y, 'probes',6-vals.count(None))
 rows.append([name,bwt,y,scores.mean(),*vals,str(d)])
with open(here/'methods.csv','w') as f:
 w=csv.writer(f);w.writerow(['method','BWT','relative_plasticity_percent','ACC',*['LNP_x1e6_'+t for t in ts],'run']);w.writerows(rows)
if any(r[2] is None for r in rows):
 print('Incomplete. Missing values left blank.')
 raise SystemExit(2)
import matplotlib.pyplot as plt
plt.rcParams.update(ws['RC'])
plt.rcParams.update({'font.size':9,'text.color':'#19283D','axes.labelcolor':'#19283D','xtick.color':'#334155','ytick.color':'#334155'})
colors=['#2354AB','#C34F12','#00836A','#823F9C','#B17B08']
fig,ax=plt.subplots(figsize=(5.6,3.65))
fig.subplots_adjust(left=.145,right=.96,bottom=.17,top=.90)
ys=[r[2] for r in rows]
span=max(12,max(ys)-min(ys))
xs=[0]+[r[1] for r in rows]
pad=.20*max(2,max(xs)-min(xs))
ax.set(xlim=(min(xs)-pad,max(xs)+pad),ylim=(min(ys)-.22*span,max(ys)+.25*span))
ax.grid(color='#E1E7EF',lw=.55)
ax.set_axisbelow(True)
ax.axvline(0,color='#7B889B',ls=(0,(3,3)),lw=.9)
ax.set_xlabel('Backward transfer (BWT, score points)',labelpad=5)
ax.set_ylabel('Mean relative plasticity (% of Base)',labelpad=5)
ax.set_title('Qwen3-1.7B  ·  After stage 6',fontsize=10.5,weight='bold',pad=7)
fig.canvas.draw()
renderer=fig.canvas.get_renderer()
points=ax.transData.transform([(r[1],r[2]) for r in rows])
from matplotlib.transforms import Bbox
boxes=[Bbox.from_bounds(a-8,b-8,16,16) for a,b in points]
for i,(name,x,y,*_) in enumerate(rows):
 i=['SeqFull','SeqLoRA','Replay','O-LoRA','Muon'].index(name)
 ax.scatter(x,y,s=69,marker=['o','s','D','^','P'][i],color=colors[i],edgecolor='white',linewidth=.8,zorder=4)
 preferred=[(0,11),(0,11),(0,-14),(0,12),(0,12)][i]
 for dx,dy in [preferred,(0,11),(0,-14),(10,0),(-10,0),(-8,10),(-8,-12),(8,10),(8,-12),(0,22),(0,-24)]:
  label=ax.annotate(name,(x,y),xytext=(dx,dy),textcoords='offset points',ha='center' if dx==0 else ('right' if dx<0 else 'left'),va='center',fontsize=9,weight='bold',color=colors[i])
  box=label.get_window_extent(renderer).padded(2)
  if all(ax.bbox.contains(*q) for q in box.get_points()) and not any(box.overlaps(b) for b in boxes):
   boxes.append(box);break
  label.remove()
 else:raise ValueError('Check label positions: '+name)
fig.savefig(FIGURES / 'qwen17b_bwt_plasticity.pdf')
fig.savefig(FIGURES / 'qwen17b_bwt_plasticity.png',dpi=300)
plt.close(fig)
