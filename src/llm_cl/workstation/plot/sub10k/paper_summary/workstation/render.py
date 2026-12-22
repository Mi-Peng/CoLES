from pathlib import Path
FIGURES = Path(__file__).resolve().parents[7] / "output/figures/sub10k/paper_summary/workstation"
FIGURES.mkdir(parents=True, exist_ok=True)
import csv, numpy as np
src = Path(__file__).resolve().parents[3] / 'plot_muon_stage_heatmaps.py'
result_dir = Path(__file__).resolve().parents[7] / 'output/sub10k/paper_summary/workstation'
# Keep the workstation renderer. Adjust page dimensions for one method row.
ns=dict(__file__=str(src),__name__='workstation_plot')
source=src.read_text().replace('(6.75, 6.85)','(6.75, 2.52)').replace('top=0.955','top=0.895').replace('bottom=0.062','bottom=0.155').replace('x_center, 0.014','x_center, 0.02')
exec(compile(source,str(src),'exec'),ns)
ns['METHODS']=[(r'$\boldsymbol{seq}$Full','sub10k/cl_cosine')]
data={k:ns['load_all_model_data'](k) for k,_ in ns['MODELS']}
with open(result_dir / 'sub10k_stages.csv') as f:
 values=np.array([r[2:] for r in list(csv.reader(f))[1:]],float).reshape(4,7,6)
for expected,(base,mats,_) in zip(values,data.values()):
 np.testing.assert_allclose(expected,np.vstack([base,*mats.values()]))
ns['plot_muon_4x4'](data,(FIGURES / 'stage_heatmap_sub10k.pdf'),(FIGURES / 'stage_heatmap_sub10k.png'))
