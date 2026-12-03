import csv,hashlib,json,math,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.export_web import write_json

root=Path('artifacts/experiments-20261127');out=root/'final-evaluation';reports=Path('reports');reports.mkdir(exist_ok=True)
rows=[json.loads(p.read_text()) for p in (out/'results').glob('*.evaluation.json')]
rows.sort(key=lambda r:(r['width'],r['D'],['x','epsilon','v'].index(r['target'])))
assert len(rows)==15
protocol_sha=hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest();manifest={'schema_version':1,'runs':[]};webs={}
for r in rows:
    assert r['metrics']['sample_count']==10000 and r['provenance']['checkpoint_step']==50000
    assert r['provenance']['protocol_sha256']==protocol_sha
    checkpoint=root/r['run_id']/'last.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==r['provenance']['checkpoint_sha256']
    w=json.loads((out/'web'/f"{r['run_id']}.json").read_text());webs[r['run_id']]=w
    assert len(w['times'])==len(w['frames'])==101 and all(len(frame)==1000 for frame in w['frames'])
    assert w['metadata']['steps']==800 and w['metadata']['nfe']==1600
    descriptor={k:w[k] for k in ('run_id','D','width','target','seed')};descriptor['url']=r['run_id']+'.json';manifest['runs'].append(descriptor)
for D in (2,8,16,512):
    selected=[webs[r['run_id']] for r in rows if r['D']==D]
    assert all(w['times']==selected[0]['times'] and w['frames'][0]==selected[0]['frames'][0] and w['reference']==selected[0]['reference'] for w in selected)
write_json(out/'web/manifest.json',manifest)
write_json(reports/'evaluation-results.json',{'protocol':json.loads((out/'protocol.json').read_text()),'runs':rows})
flat=[]
for r in rows:
    m=r['metrics'];flat.append({'run_id':r['run_id'],'D':r['D'],'width':r['width'],'target':r['target'],'seed':r['seed'],
                              **{k:v for k,v in m.items() if isinstance(v,(int,float)) or v is None},
                              'parameters':r['provenance']['parameters'],'training_seconds':r['provenance']['training_elapsed_seconds'],'evaluation_seconds':r['evaluation_seconds']})
with (reports/'evaluation-results.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
(reports/'reproduction').mkdir(exist_ok=True)
for script in ('test_worker.py','validate_protocol.py'):
    shutil.copy2(out/script,reports/'reproduction'/script)
shutil.copy2(out/'protocol.json',reports/'evaluation-protocol.json')

colors={'x':'#2060c8','epsilon':'#d47b11','v':'#15836d'};targets=['x','epsilon','v'];settings=[(D,256) for D in [2,8,16,512]]+[(512,1024)]
fig,axes=plt.subplots(5,4,figsize=(14,17))
for i,(D,width) in enumerate(settings):
    for j,t in enumerate(targets):
        r=next(r for r in rows if r['D']==D and r['width']==width and r['target']==t);w=webs[r['run_id']];m=r['metrics']
        a=axes[i,j];points=np.asarray(w['frames'][-1],dtype=float);a.scatter(points[:,0],points[:,1],s=3,alpha=.55,c=colors[t],rasterized=True)
        a.set(xlim=(-4,4),ylim=(-4,4),aspect='equal',title=f'D={D}, width={width}: {t}')
        a.text(.03,.97,f"SWD={m['sliced_wasserstein_2d']:.3g}\nPerp RMS={m['off_subspace_rms']:.3g}\nDiverged={m['diverged_fraction']:.2%}",transform=a.transAxes,va='top',fontsize=9,bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'})
        if j==0:
            a=axes[i,3];ref=np.asarray(w['reference']);a.scatter(ref[:,0],ref[:,1],s=3,alpha=.55,c='#40566c',rasterized=True);a.set(xlim=(-4,4),ylim=(-4,4),aspect='equal',title='Clean reference, t=1')
fig.suptitle('Final test: 10,000 samples/model; first 1,000 shown, fixed axes\nFull-D Heun: 800 steps / 1,600 NFE, delta=0.001, seed=0',fontsize=13)
fig.tight_layout(rect=(0,0,1,.96));fig.savefig(reports/'evaluation-scatter.png',dpi=150);fig.savefig(reports/'evaluation-scatter.pdf');plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(12,9))
for t in targets:
    selected=[next(r for r in rows if r['D']==D and r['width']==256 and r['target']==t) for D in [2,8,16,512]]
    axes[0,0].plot(range(4),[r['metrics']['sliced_wasserstein_2d'] for r in selected],marker='o',label=t,color=colors[t])
    axes[0,1].plot(range(3),[r['metrics']['off_subspace_rms'] for r in selected[1:]],marker='o',label=t,color=colors[t])
axes[0,0].axhline(rows[0]['metrics']['clean_reference_swd_sampling_baseline'],ls=':',color='gray',label='Clean sampling baseline')
axes[0,0].set(xticks=range(4),xticklabels=[2,8,16,512],yscale='log',xlabel='Observation dimension D',ylabel='Projected sliced W1',title='Width 256: distribution error');axes[0,0].legend()
axes[0,1].plot(range(3),[.001*math.sqrt(D-2) for D in [8,16,512]],ls=':',color='gray',label='Finite-time reference RMS')
axes[0,1].set(xticks=range(3),xticklabels=[8,16,512],yscale='log',xlabel='Observation dimension D',ylabel='Off-subspace vector RMS',title='Width 256: full-D residual');axes[0,1].legend()
for ax,metric,title in [(axes[1,0],'sliced_wasserstein_2d','D=512: projected distribution'),(axes[1,1],'off_subspace_rms','D=512: full-D residual')]:
    for k,width in enumerate([256,1024]):
        vals=[next(r for r in rows if r['D']==512 and r['width']==width and r['target']==t)['metrics'][metric] for t in targets]
        ax.bar(np.arange(3)+(k-.5)*.32,vals,width=.32,label=f'Width {width}',alpha=.8 if k==0 else .45,color=['#365d8d' if k==0 else '#ba5a31']*3)
    ax.set(xticks=range(3),xticklabels=targets,yscale='log',title=title,ylabel=metric.replace('_',' '));ax.legend()
fig.suptitle('All metrics use raw full-D final states; one training seed, fixed test samples',fontsize=12);fig.tight_layout(rect=(0,0,1,.96));fig.savefig(reports/'evaluation-metrics.png',dpi=160);fig.savefig(reports/'evaluation-metrics.pdf');plt.close(fig)

report=['# Final evaluation: What Should Diffusion Models Predict?','',
'All 15 final 50,000-step checkpoints were evaluated on 10,000 test samples each (150,000 generated endpoints). No additional training seed, retraining, checkpoint selection or test-driven tuning was performed.','',
'The principal finding is a tradeoff: x prediction preserves the data subspace much better as D increases, while v often has better projected distribution/occupancy scores. A narrow D512 epsilon model catastrophically diverges. Increasing width improves epsilon/v perpendicular errors but does not eliminate the generation failure. These are observations for this specific spiral, network, loss and seed, not a universal target ranking.','',
'## Protocol','',
'- Direct outputs x/epsilon/v; common velocity MSE training; unchanged five-layer ReLU MLP.',
'- Exactly training seed 0 per condition; matched initial noise and reference points. All 10,000 rows are included in failure-rate denominators.',
'- FP32, full-D uniform-time Heun, 800 steps / 1,600 network evaluations. Gaussian initial state approximates the marginal at delta=.001; raw final state at t=.999. No denoising replacement or final subspace projection.',
'- Protocol was frozen using pilot/main/capacity validation diagnostics before the final test was inspected. The capacity validation metric changes between 400 and 800 steps were within max(.005, 5% of the 800-step value); this is a practical stability check, not exact-ODE certification.',
'- Batch 2,500 is a processing unit only. Full initial-noise tensors are generated before chunking. First 1,000 samples are retained for display at 101 actual solver times; all reported metrics use 10,000.',
'- Projected sliced Wasserstein is sliced W1 over 128 fixed directions. Curve distance and 20-bin occupancy use 4,096 uniform-theta curve nodes. Quality metrics condition on finite samples, including finite divergent ones; none of the 150,000 endpoints was nonfinite.',
'- Diverged fraction means full-state norm>100 or nonfinite. Offscreen means projected coordinates outside fixed axes ±4 or nonfinite. These thresholds were part of the existing evaluator, not tuned to test results.',
'- Independent clean-reference sliced W1 baseline is about 0.01636, illustrating empirical sampling differences. It is not a training-seed confidence interval. Mean clean-reference nearest-curve distance is about 0.01814, reflecting intrinsic thickness and curve discretization.',
'- For D512 the expected finite-time perpendicular RMS is .001*sqrt(510)=0.02258 (clean data have zero true perpendicular residual). D2 has no perpendicular space; its perpendicular per-coordinate MSE is N/A.','',
'## Main matrix (width 256)','',
'Lower is better for these metrics. Divergence must be read alongside the continuous scores.','',
'| D | Target | Projected SWD | Off-subspace vector RMS | Curve distance mean | Occupancy TV | Diverged |','| --- | --- | --- | --- | --- | --- | --- |']
for r in rows:
    if r['width']!=256:continue
    m=r['metrics'];report.append(f"| {r['D']} | {r['target']} | {m['sliced_wasserstein_2d']:.6g} | {m['off_subspace_rms']:.6g} | {m['curve_distance_mean']:.6g} | {m['occupancy_total_variation']:.4f} | {m['diverged_fraction']:.2%} |")
report+=['','## Capacity control (D=512)','','| Width | Target | Projected SWD | Off-subspace vector RMS | Curve distance mean | Occupancy TV | Diverged |','| --- | --- | --- | --- | --- | --- | --- |']
for width in [256,1024]:
    for t in targets:
        r=next(r for r in rows if r['D']==512 and r['width']==width and r['target']==t);m=r['metrics']
        report.append(f"| {width} | {t} | {m['sliced_wasserstein_2d']:.6g} | {m['off_subspace_rms']:.6g} | {m['curve_distance_mean']:.6g} | {m['occupancy_total_variation']:.4f} | {m['diverged_fraction']:.2%} |")
lookup={(r['D'],r['width'],r['target']):r for r in rows}
eps_small=lookup[512,256,'epsilon']['metrics'];eps_large=lookup[512,1024,'epsilon']['metrics'];v_small=lookup[512,256,'v']['metrics'];v_large=lookup[512,1024,'v']['metrics']
report+=['',f"Epsilon perpendicular RMS falls by approximately {eps_small['off_subspace_rms']/eps_large['off_subspace_rms']:.2f}× and v by {v_small['off_subspace_rms']/v_large['off_subspace_rms']:.2f}× when width increases. However, epsilon still diverges for 9,999/10,000 samples, and v residual RMS remains approximately {v_large['off_subspace_rms']:.3g}, far above the finite-time reference RMS.",
'', 'The wider x model improves curve sharpness and projected SWD but occupancy TV becomes slightly worse. The wider v model improves perpendicular error but its projected SWD becomes worse. Thus capacity improvement is neither complete nor uniform across quality measures.','',
'## Interpretation and limits','',
'- Projected SWD alone favors v at D2/8/16/512 for width256 (D16 x/v are almost tied). x has lower nearest-curve distances and much lower perpendicular residuals for D>2, but stronger uneven coverage in the occupancy metric. No model fully matches the thin spiral distribution.',
'- At D512 width256, v projected SWD≈0.134 can look reasonable while the full-D residual RMS≈17.6 exposes a major failure. Epsilon residual RMS≈17,396 and SWD≈787 are consistent with catastrophic generation despite finite arithmetic.',
'- The pre-agreed width1024 control supports a capacity/optimization contribution to the epsilon/v failures. It does not isolate a unique cause or prove a bottleneck theorem: width changes both representational capacity and optimization/computation costs.',
'- Signal energy is fixed at 2 while Gaussian noise energy grows with D. Dimensional changes therefore alter global SNR as well as the network bottleneck.',
'- This is a single training seed with custom Figure-2-inspired spiral settings. There are no training-seed error bars, no favorable-seed selection, and no claim of exact replication of the paper toy experiment.',
'- The original 512-sample validation diagnostics sometimes ranked targets differently than the 10,000-sample test, e.g. at D2. The final test was not used to change checkpoints, budget, endpoint or solver.','',
'## Computation','','| Width | Target | Parameters | Linear forward FLOPs/sample (estimate) | Observed training seconds |','| --- | --- | --- | --- | --- |']
for width in [256,1024]:
    for t in targets:
        r=lookup[512,width,t];flops=2*((512+32)*width+3*width*width+width*512)
        report.append(f"| {width} | {t} | {r['provenance']['parameters']:,} | {flops:,} | {r['provenance']['training_elapsed_seconds']:.1f} |")
report+=['','FLOP estimates count linear multiply-add as two operations, excluding biases, activations, time features, backward and optimizer. Elapsed training time includes validation/logging/checkpoint overhead under concurrent GPU jobs; it is not a standalone kernel benchmark.',
'',f"Final evaluation summed process time: {sum(r['evaluation_seconds'] for r in rows):.1f} seconds across jobs; peak allocated GPU memory per process ≤{max(r['peak_gpu_allocated_bytes'] for r in rows)/1e9:.3f} GB. No full-D trajectories are stored.",
'', '## Files and reproduction','',
'- [All metrics CSV](evaluation-results.csv), [complete metrics/provenance JSON](evaluation-results.json), [frozen protocol](evaluation-protocol.json).',
'- [Fixed-axis sample plots](evaluation-scatter.png), [metric comparison](evaluation-metrics.png). PDF versions accompany both plots.',
'- Exact test worker and validation diagnostic scripts are retained under reports/reproduction/; the experiment output also contains the originally executed scripts and per-run hashes.',
'- Built-in metric reproduction: `PYTHONPATH=. .venv/bin/python -m scripts.export_web artifacts/experiments-20261127/RUN_ID/last.pt --samples 10000 --steps 800 --batch-size 2500 --output artifacts/reproduce`. The final worker additionally computes the independent clean-reference baseline and reduces display frames.',
'- Final compact web data live in artifacts/experiments-20261127/final-evaluation/web/. They have not been connected to the public website or deployed.',
'- Remaining work: website result integration and presentation. Additional training/seed decisions require review.']
(reports/'EVALUATION_RESULTS.md').write_text('\n'.join(report)+'\n')
print('Aggregated',len(rows),'runs; paired data and all checkpoint/protocol hashes verified.')
