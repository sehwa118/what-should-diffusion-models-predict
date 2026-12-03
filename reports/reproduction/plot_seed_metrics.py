"""Plot all saved per-seed scalar results; no training or sampling."""
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

source=Path('reports/uniform-seed-results.csv')
rows=list(csv.DictReader(source.open()))
settings=[(2,256),(8,256),(16,256),(512,256),(512,1024)]
fig,axes=plt.subplots(1,2,figsize=(13,5))
for ax,key,title in zip(axes,('sliced_wasserstein_2d','off_subspace_rms'),('Projected sliced W1','Off-subspace vector RMS')):
    for ti,target in enumerate(('x','epsilon','v')):
        for ci,(d,w) in enumerate(settings):
            group=[r for r in rows if (int(r['D']),int(r['width']),r['target'])==(d,w,target)]
            assert {int(r['seed']) for r in group}=={0,1,2}
            for r in group:
                ax.scatter(ci+(ti-1)*.22+(int(r['seed'])-1)*.045,float(r[key]),s=30,color=f'C{ti}',marker=('o','s','^')[int(r['seed'])],alpha=.8)
    ax.set_xticks(range(5),['D2','D8','D16','D512\nw256','D512\nw1024'])
    ax.set_yscale('symlog',linthresh=.001);ax.set_ylim(0,max(float(r[key]) for r in rows)*2)
    ax.set_title(title);ax.grid(alpha=.2)
handles=[Line2D([],[],marker='o',linestyle='',color=f'C{i}',label=t) for i,t in enumerate(('x','epsilon','v'))]
handles += [Line2D([],[],marker=m,linestyle='',color='gray',label=f'seed{s}') for s,m in enumerate(('o','s','^'))]
fig.legend(handles=handles,loc='lower center',ncol=6,bbox_to_anchor=(.5,0))
fig.suptitle('Uniform: all training seeds 0, 1, 2; raw full-D evaluation')
fig.tight_layout(rect=(0,.075,1,.96));fig.savefig('reports/uniform-seed-metrics.png',dpi=180);fig.savefig('reports/uniform-seed-metrics.pdf');plt.close(fig)
Path('reports/uniform-seed-metrics.provenance.json').write_text(json.dumps({'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'seeds':[0,1,2],'models':45,'scale':'nonnegative symlog; linear threshold .001'},indent=2)+'\n')
