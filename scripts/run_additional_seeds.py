"""Fixed uniform replications; explicit seed IDs, paired audits and seed-level aggregation."""
import argparse
import copy
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import time

import torch
from scripts.export_web import write_json, checkpoint_hash
from scripts.run_uniform_experiment import all_runs

BASE = Path('artifacts/experiments-uniform-20261127')
METRICS = ('sliced_wasserstein_2d','off_subspace_rms','curve_distance_mean',
           'occupancy_total_variation','diverged_fraction','nonfinite_fraction','offscreen_fraction')


def audit(root, seed):
    records=[]
    for phase, dims, width in [('main',(2,8,16,512),256),('capacity',(512,),1024)]:
        for d in dims:
            states=[torch.load(root/f'uniform-{phase}-D{d}-w{width}-{t}-s{seed}'/'last.pt',map_location='cpu',weights_only=False) for t in ('x','epsilon','v')]
            first=states[0]
            baseline=torch.load(BASE/f'uniform-{phase}-D{d}-w{width}-x-s0'/'last.pt',map_location='cpu',weights_only=False)
            for state in states:
                assert state['step']==50000
                expected=copy.deepcopy(baseline['config']);expected.update(seed=seed,target=state['config']['target'],run_id=state['config']['run_id'])
                assert state['config']==expected, 'Scientific settings changed'
                assert torch.equal(state['projection'],baseline['projection'])
                for stream in ('data','noise','time'):
                    assert torch.equal(state['rng'][stream],first['rng'][stream])
                history=[json.loads(line) for line in (root/state['config']['run_id']/'history.jsonl').read_text().splitlines()]
                assert len(history)==50000 and [r['step'] for r in history]==list(range(1,50001))
                assert all(math.isfinite(r['coordinate_mse']) for r in history)
                records.append({'run_id':state['config']['run_id'],'step':state['step'],'geometry_fixed':True,'paired_rng':True,'settings_match_seed0':True,'finite_training':True,'checkpoint_sha256':checkpoint_hash(root/state['config']['run_id']/'last.pt')})
    write_json(root/'paired-training-audit.json',records)


def sync(root, seed):
    import wandb
    records=[]
    for name in all_runs(seed):
        result=json.loads((root/'final-evaluation/results'/f'{name}.evaluation.json').read_text())
        info=json.loads((root/name/'wandb.json').read_text())
        api=wandb.Api(overrides={'base_url':info['base_url']},timeout=30)
        remote=api.run(f"{info['entity']}/{info['project']}/{info['id']}")
        values={f'evaluation/test/{k}':v for k,v in result['metrics'].items() if isinstance(v,(int,float))}
        values.update({'evaluation/test/samples':10000,'evaluation/test/steps':800,'evaluation/test/nfe':1600,'time_distribution':'uniform'})
        remote.summary.update(values)
        # The backend summary index can lag a successful mutation. Always read
        # through a fresh client; retry reads without altering scientific results.
        for attempt in range(24):
            remote=wandb.Api(overrides={'base_url':info['base_url']},timeout=30).run(f"{info['entity']}/{info['project']}/{info['id']}")
            actual=dict(remote.summary)
            matches=remote.state=='finished' and all(
                key in actual and (math.isclose(actual[key],value,rel_tol=1e-6,abs_tol=1e-9)
                if isinstance(value,(int,float)) else actual[key]==value)
                for key,value in values.items())
            if matches:break
            time.sleep(5)
        assert matches, f'W&B remote readback mismatch: {name}'
        records.append({'run_id':name,'state':remote.state,'metrics_verified':True,'url':info['url']})
        write_json(root/'final-evaluation/wandb-readback.json',records)


def aggregate(root, seeds):
    results=[]
    for seed in [0]+seeds:
        source=BASE if seed==0 else root/f'seed{seed}'
        for name in all_runs(seed):
            r=json.loads((source/'final-evaluation/results'/f'{name}.evaluation.json').read_text())
            r['source_result']=str(source/'final-evaluation/results'/f'{name}.evaluation.json')
            results.append(r)
    rows=[{**{k:r[k] for k in ('run_id','D','width','target','seed')},**{k:r['metrics'][k] for k in METRICS}} for r in results]
    summaries=[]
    for d,w in [(2,256),(8,256),(16,256),(512,256),(512,1024)]:
        for target in ('x','epsilon','v'):
            group=[r for r in rows if (r['D'],r['width'],r['target'])==(d,w,target)]
            assert len(group)==len(seeds)+1
            s={'D':d,'width':w,'target':target,'training_seeds':[0]+seeds,'n':len(group)}
            for key in METRICS:
                vals=[r[key] for r in group]
                assert all(v is not None and math.isfinite(v) for v in vals), 'Nonfinite metric requires explicit reporting'
                s[key]={'mean':statistics.mean(vals),'sd':statistics.stdev(vals),'min':min(vals),'max':max(vals)}
            summaries.append(s)
    write_json(root/'seed-results.json',results);write_json(root/'seed-summary.json',summaries)
    for name,data in [('uniform-seed-results',rows),('uniform-seed-summary',[{**{k:s[k] for k in ('D','width','target','n')},**{f'{k}_{stat}':s[k][stat] for k in METRICS for stat in ('mean','sd','min','max')}} for s in summaries])]:
        with Path(f'reports/{name}.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    lines=['# Uniform training-seed results','',f'Training seeds: {[0]+seeds}. All 15 fixed conditions per seed; 50,000-step final checkpoints, full-D Heun800 / 1,600 NFE, 10,000 test samples per model. No failures or divergent samples excluded.','',
           'Mean ± sample standard deviation across training seeds (ddof=1). Evaluation draws also vary by seed; these are combined training/evaluation replicates, not an isolated estimate of initialization variance. Three seeds offer limited evidence and no universal ranking. Perpendicular RMS is a vector norm; D2 has no perpendicular dimensions.','',
           '| D | Width | Target | Projected SWD | Perp RMS | Diverged fraction |','| --- | --- | --- | --- | --- | --- |']
    for s in summaries:
        cells=[f"{s[k]['mean']:.6g} ± {s[k]['sd']:.3g}" for k in ('sliced_wasserstein_2d','off_subspace_rms','diverged_fraction')]
        lines.append(f"| {s['D']} | {s['width']} | {s['target']} | "+' | '.join(cells)+' |')
    lines+=['','All per-seed metrics are in uniform-seed-results.csv; ranges and all aggregate metrics are in uniform-seed-summary.csv. Source result paths, checkpoint/protocol hashes and full provenance are retained in '+str(root/'seed-results.json')+'.', '', 'The Gaussian start at t=.001 approximates the true marginal; outputs are raw full-D states at t=.999. No final projection or output replacement is applied. Uniform is the selected common recipe, not a claim that it universally outperforms logit-normal.']
    Path('reports/UNIFORM_SEEDS.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,key,title in zip(axes,('sliced_wasserstein_2d','off_subspace_rms'),('Projected sliced W1','Off-subspace vector RMS')):
        for ti,target in enumerate(('x','epsilon','v')):
            for ci,(d,w) in enumerate([(2,256),(8,256),(16,256),(512,256),(512,1024)]):
                values=[r[key] for r in rows if (r['D'],r['width'],r['target'])==(d,w,target)]
                ax.scatter([ci+(ti-1)*.2]*len(values),values,s=22,color=f'C{ti}',label=target if ci==0 else None,alpha=.8)
        ax.set_xticks(range(5),['D2','D8','D16','D512\nw256','D512\nw1024']);ax.set_yscale('symlog',linthresh=.001);ax.set_title(title);ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Uniform: individual training seeds 0, 1, 2 (all results retained)');fig.tight_layout();fig.savefig('reports/uniform-seed-metrics.png',dpi=180);plt.close(fig)


def execute(args):
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    lock=(root/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','PYTHONUNBUFFERED':'1','PYTHONPATH':str(Path.cwd())}
    status={'state':'running','seeds':args.seeds,'runs':15*len(args.seeds),'pid':os.getpid()}
    def stage(name):
        status['stage']=name;write_json(root/'pipeline-status.json',status);print(name,flush=True)
    snapshot=root/f"source-snapshot-{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}.tar.gz"
    if not snapshot.exists():
        with tarfile.open(snapshot,'w:gz') as archive:
            for folder in ('src','scripts','configs'):
                for path in sorted(Path(folder).rglob('*')):
                    if path.is_file() and '__pycache__' not in path.parts:archive.add(path)
            for name in ('requirements.lock','pyproject.toml'):archive.add(name)
    try:
        for seed in args.seeds:
            dest=root/f'seed{seed}';dest.mkdir(exist_ok=True)
            config=json.loads(Path('configs/uniform.json').read_text());config['seed']=seed
            frozen=dest/'frozen-uniform-config.json'
            if frozen.exists():assert json.loads(frozen.read_text())==config
            else:write_json(frozen,config)
            out=dest/'final-evaluation';out.mkdir(exist_ok=True)
            protocol=json.loads((BASE/'final-evaluation/protocol.json').read_text())
            protocol.update(seed=seed,initial_noise_seed=51001+seed,reference_seed=51000+seed,independent_reference_seed=51003+seed)
            write_json(out/'protocol.json',protocol)
            worker=(BASE/'final-evaluation/test_worker.py').read_text().replace("root=Path('artifacts/experiments-uniform-20261127')",f'root=Path({str(dest)!r})')
            (out/'test_worker.py').write_text(worker)
            for phase in ('main','capacity'):
                stage(f'seed{seed}_training_{phase}')
                cmd=[sys.executable,'-m','scripts.run_matrix','--phase',phase,'--seed',str(seed),'--execute','--config',str(frozen),'--out',str(dest),'--gpus',args.gpus,'--run-prefix','uniform-']
                if args.resume:cmd.append('--resume')
                with (dest/f'{phase}-queue.log').open('a') as log:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            stage(f'seed{seed}_audit');audit(dest,seed)
            stage(f'seed{seed}_evaluation')
            active=[]
            gpus=args.gpus.split(',')
            for i,gpu in enumerate(gpus):
                log=(out/f'gpu{gpu}.log').open('a')
                proc=subprocess.Popen([sys.executable,str(out/'test_worker.py'),*all_runs(seed)[i::len(gpus)]],env={**env,'CUDA_VISIBLE_DEVICES':gpu},stdout=log,stderr=subprocess.STDOUT)
                active.append((proc,log))
            codes=[]
            for proc,log in active:codes.append(proc.wait());log.close()
            assert not any(codes),codes
            # Verify paired evaluation draws and exact metric/export consistency.
            for phase,dims,w in [('main',(2,8,16,512),256),('capacity',(512,),1024)]:
                for d in dims:
                    webs=[json.loads((out/'web'/f'uniform-{phase}-D{d}-w{w}-{t}-s{seed}.json').read_text()) for t in ('x','epsilon','v')]
                    for web in webs:
                        assert web['times']==webs[0]['times'] and web['reference']==webs[0]['reference'] and web['frames'][0]==webs[0]['frames'][0]
                        assert web['metadata']['initial_conditions_seed']==51001+seed
            stage(f'seed{seed}_wandb_readback');sync(dest,seed)
        stage('aggregation');aggregate(root,args.seeds)
        status.update(state='complete',stage='complete');write_json(root/'pipeline-status.json',status)
    except BaseException as exc:
        status.update(state='failed',error=repr(exc));write_json(root/'pipeline-status.json',status);raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--out',default='artifacts/experiments-uniform-seeds-20261127');p.add_argument('--gpus',default='0,1,2,3')
    p.add_argument('--execute',action='store_true');p.add_argument('--resume',action='store_true');args=p.parse_args()
    if len(set(args.seeds))!=len(args.seeds) or any(s<=0 for s in args.seeds):p.error('Unique positive additional seeds required')
    if args.execute:execute(args)
    else:print(json.dumps({'seeds':args.seeds,'runs':{s:all_runs(s) for s in args.seeds},'out':args.out},indent=2))

if __name__=='__main__':main()
