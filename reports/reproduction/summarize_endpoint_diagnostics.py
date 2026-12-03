import csv,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('artifacts/experiments-20261127');out=root/'endpoint-diagnostics';reports=Path('reports')
rows=[json.loads(p.read_text()) for p in out.glob('*-s0.json')];tails=[json.loads(p.read_text()) for p in out.glob('*.tail.json')];replay=json.loads((out/'time-stream-replay.json').read_text())
assert len(rows)==15 and len(tails)==12 and replay['generator_end_state_matches_checkpoint']
lookup={(r['D'],r['width'],r['target']):r for r in rows};tail_lookup={r['run_id']:r for r in tails}
for r in rows:
    original=json.loads((root/'final-evaluation/results'/f"{r['run_id']}.evaluation.json").read_text())
    assert r['checkpoint_sha256']==original['provenance']['checkpoint_sha256']
    assert len(r['times'])==23 and all(v['velocity_error_nonfinite_fraction']==0 for v in r['times'])
    for v in r['times']:
        if r['D']>2:
            a=v['perpendicular_velocity_oracle_error']['perpendicular_coordinate_mse'];b=v['velocity_error']['perpendicular_coordinate_mse']
            assert abs(a-b)<max(1e-7,1e-4*b),(r['run_id'],v['t'],a,b)
flat=[]
for r in rows:
    for v in r['times']:
        m={'run_id':r['run_id'],'D':r['D'],'width':r['width'],'target':r['target'],'t':v['t'],'N':r['sample_count']}
        for prefix in ['direct_error','velocity_error','implied_epsilon_error']:
            m.update({prefix+'_'+k:value for k,value in v[prefix].items()})
        for key in ['amplification_absolute','conversion_identity_residual_coordinate_rmse','perfect_pair_conversion_roundoff_rmse','velocity_perpendicular_radial_gain','ideal_velocity_perpendicular_gain']:
            m[key]=v[key]
        flat.append(m)
with (reports/'endpoint-diagnostics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
(reports/'endpoint-diagnostics.json').write_text(json.dumps({'fixed_time_diagnostics':rows,'tail_transports':tails,'time_rng_replay':replay},indent=2)+'\n')
colors={'x':'#2060c8','epsilon':'#d47b11','v':'#15836d'}
fig,axes=plt.subplots(2,3,figsize=(15,9))
for i,D in enumerate([8,16]):
    for target in ['x','epsilon','v']:
        r=lookup[D,256,target];early=[v for v in r['times'] if v['t']<=.1];late=[v for v in r['times'] if v['t']>=.9]
        axes[i,0].plot([v['t'] for v in early],[v['implied_epsilon_error']['coordinate_rmse'] for v in early],marker='.',c=colors[target],label=target)
        axes[i,1].plot([v['t'] for v in early],[math.sqrt(v['perpendicular_velocity_oracle_error']['perpendicular_coordinate_mse']) for v in early],marker='.',c=colors[target],label=target)
        axes[i,2].plot([1-v['t'] for v in late],[math.sqrt(v['perpendicular_velocity_oracle_error']['perpendicular_coordinate_mse']) for v in late],marker='.',c=colors[target],label=target)
    for j in range(3):
        a=axes[i,j];a.set(xscale='log',yscale='log');a.grid(alpha=.15);a.legend(title='Direct output')
        a.axvspan(.001,replay['min_time'] if j<2 else 1-replay['max_time'],color='gray',alpha=.12)
    axes[i,0].set(title=f'D={D}: implied epsilon paired error',xlabel='t (start)',ylabel='Coordinate RMSE')
    axes[i,1].set(title=f'D={D}: start, exact perpendicular field error',xlabel='t (start)',ylabel='Perpendicular coordinate RMSE')
    axes[i,2].set(title=f'D={D}: end, exact perpendicular field error',xlabel='1 - t (distance to endpoint)',ylabel='Perpendicular coordinate RMSE')
fig.suptitle('10,000 held-out pairs/time; gray regions had zero training-time observations\nImplied epsilon pair error includes conditional uncertainty; perpendicular velocity has an exact target.',fontsize=12)
fig.tight_layout(rect=(0,0,1,.94));fig.savefig(reports/'endpoint-errors.png',dpi=160);fig.savefig(reports/'endpoint-errors.pdf');plt.close(fig)

results=json.loads((reports/'evaluation-results.json').read_text())['runs'];fig,axes=plt.subplots(1,2,figsize=(13,5))
actual=[];bounds=[]
for target in ['x','epsilon','v']:
    r=lookup[512,256,target];bounds.append(r['first_layer_nullspace']['population_off_subspace_rms_lower_bound'])
    actual.append(next(x['metrics']['off_subspace_rms'] for x in results if x['D']==512 and x['width']==256 and x['target']==target))
axes[0].bar(np.arange(3)-.17,bounds,width=.34,label='Population lower bound',color='#7186a4');axes[0].bar(np.arange(3)+.17,actual,width=.34,label='Observed final test RMS',color='#ba5a31');axes[0].set(xticks=range(3),xticklabels=['x','epsilon','v'],yscale='log',ylabel='Off-subspace vector RMS',title='D=512, width256: 254 invisible data-normal directions');axes[0].legend()
ts=np.linspace(.001,.999,500)
for target,values in [('x',-1/(1-ts)),('epsilon',1/ts),('v',np.zeros_like(ts))]:
    axes[1].plot(ts,values,c=colors[target],label=target)
    probes=lookup[512,256,target]['first_layer_nullspace']['perturbation_probes'];axes[1].scatter([p['t'] for p in probes],[p['velocity_directional_gain'] for p in probes],c=colors[target],s=25)
axes[1].set(xscale='logit',yscale='symlog',xlabel='t',ylabel='Velocity difference / input perturbation',title='Measured null-direction gains and exact formulas');axes[1].legend();axes[1].grid(alpha=.15)
fig.tight_layout();fig.savefig(reports/'endpoint-nullspace.png',dpi=160);fig.savefig(reports/'endpoint-nullspace.pdf');plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(12,5))
for ax,D in zip(axes,[8,16]):
    initial=[];final=[];ref=[]
    for t in ['x','epsilon','v']:
        row=next(r for r in tail_lookup[lookup[D,256,t]['run_id']]['rows'] if r['start']==.99)
        initial.append(row['initial_perpendicular_rms']);final.append(row['model_end_perpendicular_rms']);ref.append(row['reference_end_perpendicular_rms'])
    ax.bar(np.arange(3)-.18,initial,width=.36,label='True marginal at .99',color='#9ba6b6');ax.bar(np.arange(3)+.18,final,width=.36,label='Model at .999',color=[colors[t] for t in ['x','epsilon','v']]);ax.axhline(ref[0],ls=':',c='black',label='Exact target at .999')
    ax.set(xticks=range(3),xticklabels=['x','epsilon','v'],ylabel='Off-subspace vector RMS',title=f'D={D}: only integrate .99 to .999');ax.legend()
fig.suptitle('2,048 matched true-marginal starts; 400 Heun steps; no final correction',fontsize=12);fig.tight_layout(rect=(0,0,1,.94));fig.savefig(reports/'endpoint-tail-transports.png',dpi=160);fig.savefig(reports/'endpoint-tail-transports.pdf');plt.close(fig)

report=['# Endpoint diagnostics on existing checkpoints','',
'All 15 final checkpoints were held fixed. No training, new training seed, checkpoint selection, parameter change, or replacement of the published final test protocol was performed. Full data are in endpoint-diagnostics.json / CSV.','',
'## Coverage reconstructed from the exact training time stream','',
f"Replayed the original sample_times call shape (50,000 × 1,024) with the original time generator. Its final RNG state matches every one of the 15 final checkpoints. Actual training times ranged from {replay['min_time']:.10f} to {replay['max_time']:.10f}; sampling uses .001 to .999. Counts below describe the reconstructed seed0 stream, not estimates from the time density.",'',
'| Time interval | Actual training pairs |','| --- | --- |']
for row in replay['coverage']:report.append(f"| [{row['left']:.3f}, {row['right']:.3f}) | {row['observed_count']:,} |")
report+=['','There were no training observations below .005 or above .99. Both inference endpoints are therefore outside the observed training-time range. The same issue must be checked for x near t=1, not just epsilon near t=0. This does not prove that resampling time will fix generation.','',
'## Fixed-time paired and exact perpendicular errors','',
'At each of 23 fixed times, use 10,000 held-out pairs with fixed diagnostic seeds 61000/61001, shared within D across targets/widths. Models receive only full-D FP32 state and time. Geometry is orthonormalized from the saved P in float64 for diagnostics; no generated state is corrected.','',
'For epsilon, velocity error equals minus epsilon error divided by t in exact arithmetic; for x it equals x error divided by 1-t. Paired parallel error contains irreducible conditional uncertainty. In contrast, the true perpendicular field is exactly Qv=-Qz/(1-t), so its error is an actual model-field error, independent of conditional ambiguity. Paired-Q and exact-Q errors agree numerically.','',
'| D | Width | Epsilon-output coordinate RMSE at .001 | Velocity coordinate RMSE at .001 | Perpendicular velocity coordinate RMSE |','| --- | --- | --- | --- | --- |']
for D,width in [(2,256),(8,256),(16,256),(512,256),(512,1024)]:
    r=lookup[D,width,'epsilon'];v=r['times'][0];q=v['velocity_error']['perpendicular_coordinate_mse'];report.append(f"| {D} | {width} | {v['direct_error']['coordinate_rmse']:.7g} | {v['velocity_error']['coordinate_rmse']:.7g} | {math.sqrt(q):.7g} |" if q is not None else f"| {D} | {width} | {v['direct_error']['coordinate_rmse']:.7g} | {v['velocity_error']['coordinate_rmse']:.7g} | N/A |")
report+=['','D8/16 have no forced first-layer nullspace because width256 exceeds D. Their initial epsilon errors are nevertheless amplified by 1,000. D2 also has a large startup epsilon-converted error, despite qualitatively much better generation; an endpoint spike alone does not prove final-sample failure.','',
'## FP32 controls','',
'Perfect paired outputs through the production FP32 conversion give approximately 3.8e-5 coordinate RMSE near the epsilon start. Casting the same stored network weights to float64 and reevaluating matched 1,024-sample subsets leaves the large model errors intact. The following compares FP32 and FP64 on the same subset; it is not a separately trained double-precision model.','',
'| D | Width | FP32–FP64 velocity difference RMSE at .001 | FP64 velocity paired RMSE |','| --- | --- | --- | --- |']
for D,width in [(8,256),(16,256),(512,256),(512,1024)]:
    p=next(a for a in lookup[D,width,'epsilon']['precision_control'] if a['t']==.001);report.append(f"| {D} | {width} | {p['velocity_fp32_fp64_difference_rmse']:.6g} | {p['fp64_velocity_pair_error_rmse']:.6g} |")
report+=['','Thus FP32 division/roundoff is not the primary source of the observed large errors. The amplifier magnifies learned prediction error; it is not simply numerical noise. x has the symmetric amplification near the terminal endpoint and is not perfectly accurate there.','',
'## Late-only transport from a correct starting distribution','',
'Start each fixed model from the true noisy-data marginal at .9, .98 or .99 and integrate only to .999 (2,048 matched starts, 400 Heun steps). This removes accumulated startup error from the diagnostic. The exact perpendicular transport is Qz_end=(1-t_end)/(1-t_start) Qz_start; no intrinsic posterior approximation is needed.','',
'| D | Width | Target | Initial Q RMS at .99 | Exact Q RMS at .999 | Model Q RMS at .999 |','| --- | --- | --- | --- | --- | --- |']
for D,width in [(8,256),(16,256),(512,256),(512,1024)]:
    for target in ['x','epsilon','v']:
        a=next(a for a in tail_lookup[lookup[D,width,target]['run_id']]['rows'] if a['start']==.99)
        report.append(f"| {D} | {width} | {target} | {a['initial_perpendicular_rms']:.6g} | {a['reference_end_perpendicular_rms']:.6g} | {a['model_end_perpendicular_rms']:.6g} |")
report+=['','Epsilon/v remove little of the perpendicular noise in this last interval, even when started from the correct marginal. x contracts substantially more but still exceeds the exact reference. The known-field solver control has perpendicular endpoint error below 5e-7. This is a field/extrapolation diagnostic, not a repaired generator or a new final test.', '',
'## A stronger structural obstruction at D512, width256','',
'Write A for the first layer weights multiplying z (time columns excluded). The network is exactly invariant to any input perturbation h in ker(A). Restrict to h also perpendicular to the data: S=ker(A) ∩ ker(P^T). The measured dimension of S is 254 for each width256 D512 model, with float64 constraint residuals near machine precision; the corresponding dimensions are zero for D8/16 and width1024.','',
'For h in S, f(z+a h,t)=f(z,t). The velocity differences are therefore +a h/t for epsilon, zero for direct v, and -a h/(1-t) for x. Starting from .001 and ending at .999, these input differences are scaled by 999, 1 and 1/999 respectively. The same scalings hold for the discrete Heun update in exact arithmetic, so merely refining solver steps cannot remove this obstruction. Small finite perturbation probes reproduce these gains.','',
'With a standard Gaussian initial state, initial S coordinates are independent of everything the network can observe. Their conditional variance cannot be cancelled. Hence the population off-subspace RMS is at least |alpha| sqrt(254), with the target-specific scale alpha above. This is a population lower bound, not a strict lower bound on each finite sample or finite-sample RMS estimate.','',
'| Direct output | Population Q RMS lower bound | Observed final-test Q RMS |','| --- | --- | --- |']
for t in ['x','epsilon','v']:
    r=lookup[512,256,t];obs=next(a['metrics']['off_subspace_rms'] for a in results if a['D']==512 and a['width']==256 and a['target']==t)
    report.append(f"| {t} | {r['first_layer_nullspace']['population_off_subspace_rms_lower_bound']:.7g} | {obs:.7g} |")
report+=['','Consequently a new seed or learning-rate tuning cannot make the narrow D512 epsilon/v baselines generate the correct data subspace under this architecture, finite interval and Gaussian start. Changing width or adding a bypass changes this obstruction; no such change was made here. The width1024 models have no forced nullspace, so their remaining failures need optimization/time-conditioning explanations rather than this hard rank argument alone.','',
'## What this supports next','',
'- Preserve the published seed0 baseline and final-test results unchanged.',
'- For D8/16, a controlled common time-coverage ablation has a concrete rationale: both unobserved endpoints and late perpendicular contraction fail. Apply it to all three direct targets at matched budget, and treat the changed time weighting as a separate experiment.',
'- Do not expect extra seeds or a learning-rate sweep to remove the proved D512 width256 obstruction.',
'- Coverage causality is not established by these frozen-checkpoint tests. Only retraining under a predeclared common alternative can test whether better endpoint coverage improves generation. Seed robustness should be evaluated after the experimental protocol is fixed.',
'- No follow-up training or extra seed was launched.','',
'Artifacts: [endpoint error plots](endpoint-errors.png), [nullspace analysis](endpoint-nullspace.png), [late-only transport](endpoint-tail-transports.png), [all diagnostic CSV](endpoint-diagnostics.csv), [all JSON/provenance](endpoint-diagnostics.json). Scripts are in reports/reproduction/. Tests cover decomposition, tail probabilities, invariant network directions and exact Heun scaling.']
(reports/'ENDPOINT_DIAGNOSTICS.md').write_text('\n'.join(report)+'\n')
print('Endpoint diagnostics summarized:',len(rows),'models,',sum(len(r['times']) for r in rows),'fixed-time rows,',len(tails),'tail transport models.')
