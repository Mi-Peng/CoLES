from pathlib import Path
FIGURES = Path(__file__).resolve().parents[5] / "output/figures/acc_replay_1pct"
FIGURES.mkdir(parents=True, exist_ok=True)

RESULT_DIR = Path(__file__).resolve().parents[5] / 'output/acc_replay_1pct'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
out=RESULT_DIR.parent
plt.rcParams.update({'pdf.fonttype':42,'font.size':8.5,'text.color':'#172942','axes.labelcolor':'#172942','xtick.color':'#344560','ytick.color':'#344560'})
def read(folder):
 return list(csv.DictReader(open(out/folder/'methods.csv')))
def style(a):
 a.set_axisbelow(True);a.grid(color='#dee6ef',lw=.45,ls='--')
 for s in ['right','top']:a.spines[s].set_visible(False)
 for s in ['left','bottom']:a.spines[s].set_color('#99aabd')
 a.set_xlabel('Final ACC (%)',weight='bold',labelpad=1)
def save(fig,n):
 fig.savefig(FIGURES / (n+'.pdf'),bbox_inches='tight',pad_inches=.015);fig.savefig(FIGURES / (n+'.png'),dpi=300,bbox_inches='tight',pad_inches=.015)
from matplotlib.lines import Line2D
fig,a=plt.subplots(figsize=(3.62,2.18))
style(a)
fig.subplots_adjust(left=.11,right=.99,bottom=.16,top=.975)
a.tick_params(pad=1.5,length=2.5)
a.set(xlim=(27,68),ylim=(19,106),xticks=range(30,71,10),yticks=range(20,101,10))
a.set_ylabel('Mean relative LNP (%)',weight='bold',labelpad=1)
colors={'Llama-3.2-3B':'#2458c9','Qwen3-1.7B':'#c74b16','Qwen3-4B':'#007969'}

order=['SeqLoRA','Muon','SeqFull','Replay']
import sys, math
count=3 if '--three' in sys.argv else 4
rows=list(csv.DictReader(open(RESULT_DIR / f'results_{count}.csv')))
if count==4:
 colors['Llama-3.2-1B']='#8345af'
 a.set_xticks(range(20,71,10))
 a.set_xlim(18,72)
else:a.set_xlim(27,70)
ys=[float(r['relative_LNP_pct']) for r in rows]
lo=12;hi=136
step=20
a.set_yticks(range(math.ceil(lo/step)*step,int(hi)+1,step))
a.set_ylim(lo,hi)
offsets=[[[-7, 0], [-7, 14], [-7, 0], [-8, 0]], [[7, 15], [0, -10], [-7, -12], [-5, 10]], [[7, 10], [7, 3], [1, -10], [7, 1]], [[7, 6], [0, 12], [-7, -4], [8, 0]]]
for (model,c),offs in zip(colors.items(),offsets):
 pts={r['method']:(float(r['ACC']),float(r['relative_LNP_pct'])) for r in rows if r['model']==model and r['method'] in order}
 assert len(pts)==4
 a.plot(*zip(*(pts[m] for m in order[:3])),color=c,ls=(0,(4,2.6)),lw=1.6,alpha=.8,zorder=2)
 for m,(dx,dy) in zip(order,offs):
  x,y=pts[m]
  a.scatter(x,y,s=116 if m=='Replay' else 45,c=c,marker='*' if m=='Replay' else 'o',edgecolors='white',linewidths=.65,zorder=4)
  a.annotate(m,xy=(x,y),xytext=(dx,dy),textcoords='offset points',ha='left' if dx>=7 else 'right' if dx<=-7 else 'center',va='center',color=c,fontsize=8.5,weight='medium')
legend=a.legend(handles=[Line2D([],[],ls=(0,(4,2.6)),lw=1.6,marker='o',color=c,label=m.replace("Llama-3.2-","Llama").replace("Qwen3-","Qwen")) for m,c in sorted(colors.items())],loc='upper right',borderaxespad=.18,fontsize=8.5,labelspacing=.14,handletextpad=.32,borderpad=.12,ncol=1,frameon=True,framealpha=.94,edgecolor='none',handlelength=.92)
fig.canvas.draw()
box=legend.get_window_extent().padded(2)
if any(box.contains(*a.transData.transform((float(r['ACC']),float(r['relative_LNP_pct'])))) for r in rows):
 hi=lo+(hi-lo)*1.4
 a.set_yticks(range(math.ceil(lo/step)*step,int(hi)+1,step))
 a.set_ylim(lo,hi)
save(fig,'compact_mid')
