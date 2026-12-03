"""Run the authorized uniform-only 15-condition replication, then fixed evaluation.

Default is a dry run. The orchestrator is persistent, keeps a lock/status file,
and never modifies learning settings in response to failures or test results.
"""
import argparse
import copy
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

import torch
from scripts.run_matrix import conditions
from scripts.export_web import write_json,checkpoint_hash


def assert_only_time_law_changed(new,old):
    expected_time={**old['time'],'distribution':'uniform'}
    assert new['time']==expected_time, 'Training time parameters differ beyond uniform selector'
    expected_validation={**old.get('validation_time',old['time']),'distribution':'logit_normal'}
    assert new.get('validation_time')==expected_validation, 'Held-out time law changed'
    drop={'time','validation_time','run_id'}
    assert {k:v for k,v in new.items() if k not in drop}=={k:v for k,v in old.items() if k not in drop}, 'Other training/config settings changed'


def run_name(phase,condition):
    return f"uniform-{phase}-D{condition['dimension']}-w{condition['width']}-{condition['target']}-s{condition['seed']}"


def all_runs(seed=0):
    return [run_name(phase,c) for phase in ('main','capacity') for c in conditions(phase,seed)]


def audit_checkpoints(root,baseline):
    audit=[]
    for name in all_runs():
        old_name=name.removeprefix('uniform-')
        new=torch.load(root/name/'last.pt',map_location='cpu',weights_only=False)
        old=torch.load(baseline/old_name/'last.pt',map_location='cpu',weights_only=False)
        assert_only_time_law_changed(new['config'],old['config'])
        assert new['step']==old['step']==50000
        assert torch.equal(new['projection'],old['projection'])
        for stream in ('data','noise'):
            assert torch.equal(new['rng'][stream],old['rng'][stream]),(name,stream)
        audit.append({'run_id':name,'baseline_run_id':old_name,'projection_identical':True,
                      'data_rng_end_state_identical':True,'noise_rng_end_state_identical':True,
                      'only_training_time_law_changed':True,'checkpoint_sha256':checkpoint_hash(root/name/'last.pt'),
                      'baseline_checkpoint_sha256':checkpoint_hash(baseline/old_name/'last.pt')})
    write_json(root/'paired-training-audit.json',audit)
    return audit


def aggregate(root,baseline):
    out=root/'final-evaluation';results=[];manifest={'schema_version':1,'runs':[]};comparison=[]
    for name in all_runs():
        result=json.loads((out/'results'/f'{name}.evaluation.json').read_text())
        old=json.loads((baseline/'final-evaluation/results'/f'{name.removeprefix("uniform-")}.evaluation.json').read_text())
        web=json.loads((out/'web'/f'{name}.json').read_text())
        old_web=json.loads((baseline/'final-evaluation/web'/f'{name.removeprefix("uniform-")}.json').read_text())
        assert result['provenance']['protocol_sha256']==old['provenance']['protocol_sha256']
        for key in ('times','reference'):assert web[key]==old_web[key],(name,key)
        assert web['frames'][0]==old_web['frames'][0],name
        descriptor={k:web[k] for k in ('run_id','D','width','target','seed')};descriptor['url']=name+'.json';manifest['runs'].append(descriptor)
        results.append(result)
        row={'run_id':name,'D':result['D'],'width':result['width'],'target':result['target'],'seed':result['seed']}
        for key in ('sliced_wasserstein_2d','off_subspace_rms','curve_distance_mean','occupancy_total_variation','diverged_fraction','nonfinite_fraction','offscreen_fraction'):
            row['logit_normal_'+key]=old['metrics'][key];row['uniform_'+key]=result['metrics'][key]
        comparison.append(row)
    write_json(out/'web/manifest.json',manifest)
    write_json(root/'uniform-results.json',results)
    write_json(root/'time-sampling-comparison.json',comparison)
    with (root/'time-sampling-comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(comparison[0]));writer.writeheader();writer.writerows(comparison)
    lines=['# Uniform-only replication results','',
           'All 15 conditions repeat the original seed0, 50,000-step recipe. Only the training time law changes to Uniform[.001,.999]; validation probes and final 10,000-sample test protocol remain fixed. Paired initialization policy, data/noise RNG end states, embedding and test/reference draws are audited.','',
           '| D | Width | Target | SWD logit-normal | SWD uniform | Perp RMS logit-normal | Perp RMS uniform | Uniform divergence |',
           '| --- | --- | --- | --- | --- | --- | --- | --- |']
    fmt=lambda value:'N/A' if value is None else f'{value:.6g}'
    for r in comparison:
        lines.append(f"| {r['D']} | {r['width']} | {r['target']} | {fmt(r['logit_normal_sliced_wasserstein_2d'])} | {fmt(r['uniform_sliced_wasserstein_2d'])} | {fmt(r['logit_normal_off_subspace_rms'])} | {fmt(r['uniform_off_subspace_rms'])} | {r['uniform_diverged_fraction']:.2%} |")
    lines+=['','Failures are retained. Changing the unweighted time sampler changes time weighting of the training objective; train losses under different time laws are not directly comparable. Fixed held-out and test metrics are comparable. This is one training seed, not a seed-variability estimate.','',
            'Full results, paired audit, original checkpoint hashes and web-ready projected frames are stored alongside this report. No final correction, projection, extra seed, learning-rate change or checkpoint selection was applied.']
    (root/'UNIFORM_RESULTS.md').write_text('\n'.join(lines)+'\n')
    shutil.copy2(root/'UNIFORM_RESULTS.md','reports/UNIFORM_COMPARISON.md')
    shutil.copy2(root/'time-sampling-comparison.csv','reports/uniform-comparison.csv')
    shutil.copy2(root/'time-sampling-comparison.json','reports/uniform-comparison.json')
    return comparison


def sync_wandb(root):
    import wandb
    out=root/'final-evaluation';states=[]
    for name in all_runs():
        result=json.loads((out/'results'/f'{name}.evaluation.json').read_text());info=json.loads((root/name/'wandb.json').read_text())
        try:
            api=wandb.Api(overrides={'base_url':info['base_url']},timeout=20)
            remote=api.run(f"{info['entity']}/{info['project']}/{info['id']}")
            values={f'evaluation/test/{k}':v for k,v in result['metrics'].items() if isinstance(v,(int,float))}
            values.update({'evaluation/test/samples':10000,'evaluation/test/steps':800,'evaluation/test/nfe':1600,'time_distribution':'uniform'})
            remote.summary.update(values);states.append({'run_id':name,'state':'uploaded','url':info['url']})
        except Exception as exc:states.append({'run_id':name,'state':'failed','error':str(exc)})
        write_json(out/'wandb-sync.json',states)
    return states


def execute(args):
    root=Path(args.out);baseline=Path(args.baseline);root.mkdir(parents=True,exist_ok=True)
    lock=(root/'pipeline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config=json.loads(Path(args.config).read_text());old=json.loads((baseline/'frozen-main-config.json').read_text())
    assert_only_time_law_changed(config,old)
    frozen=root/'frozen-uniform-config.json'
    if frozen.exists():assert json.loads(frozen.read_text())==config,'Frozen config cannot change'
    else:write_json(frozen,config)
    out=root/'final-evaluation';out.mkdir(exist_ok=True)
    # Exactly the baseline test protocol, including random streams and 800-step solver.
    shutil.copy2(baseline/'final-evaluation/protocol.json',out/'protocol.json')
    worker_source=(baseline/'final-evaluation/test_worker.py').read_text()
    worker_source=worker_source.replace("root=Path('artifacts/experiments-20261127')",f'root=Path({str(root)!r})')
    worker_source=worker_source.replace('from scripts.export_web import write_json,checkpoint_hash','from scripts.export_web import write_json,checkpoint_hash,json_safe')
    worker_source=worker_source.replace('json.dumps(metrics,allow_nan=False)','json.dumps(json_safe(metrics),allow_nan=False)')
    (out/'test_worker.py').write_text(worker_source)
    env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','PYTHONUNBUFFERED':'1','PYTHONPATH':str(Path.cwd())}
    status={'state':'running','stage':'preflight','pid':os.getpid(),'runs':15,'seed':0,'training_steps':50000,'time_distribution':'uniform'}
    write_json(root/'pipeline-status.json',status)
    def stage(name):
        status.update(stage=name);write_json(root/'pipeline-status.json',status);print('STAGE',name,flush=True)
    try:
        # Code snapshot is frozen before the first condition starts.
        with tarfile.open(root/'source-snapshot.tar.gz','w:gz') as archive:
            for folder in ('src','scripts','configs'):
                for p in sorted(Path(folder).rglob('*')):
                    if p.is_file() and '__pycache__' not in p.parts:archive.add(p)
            for p in ('requirements.lock','pyproject.toml'):archive.add(p)
        training_failures=[]
        for phase in ('main','capacity'):
            stage('training_'+phase)
            cmd=[sys.executable,'-m','scripts.run_matrix','--phase',phase,'--execute','--config',str(frozen),'--out',str(root),'--gpus',args.gpus,'--run-prefix','uniform-']
            if args.resume:cmd.append('--resume')
            with (root/f'{phase}-queue.log').open('a') as log:
                code=subprocess.call(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
            if code:
                q=root/f'{phase}-queue-status.json'
                training_failures.extend(json.loads(q.read_text())['failures'] if q.exists() else [{'phase':phase,'exit_code':code}])
        if training_failures:
            write_json(root/'decision-needed.json',{'reason':'Some fixed-setting training conditions failed; no settings were changed.','failures':training_failures})
            raise RuntimeError('Training failures; inspect decision-needed.json before any further action')
        stage('paired_training_audit');audit_checkpoints(root,baseline)
        stage('fixed_test_evaluation')
        gpus=[s.strip() for s in args.gpus.split(',')];runs=all_runs();active=[]
        for index,gpu in enumerate(gpus):
            group=runs[index::len(gpus)]
            handle=(out/f'gpu{gpu}.log').open('a')
            proc=subprocess.Popen([sys.executable,str(out/'test_worker.py'),*group],stdout=handle,stderr=subprocess.STDOUT,env={**env,'CUDA_VISIBLE_DEVICES':gpu})
            active.append((proc,handle,gpu))
        evaluation_failures=[]
        for proc,handle,gpu in active:
            code=proc.wait();handle.close()
            if code:evaluation_failures.append({'gpu':gpu,'exit_code':code})
        if evaluation_failures:raise RuntimeError(f'Evaluation failures: {evaluation_failures}')
        stage('comparison');aggregate(root,baseline)
        stage('wandb_evaluation_sync');sync_wandb(root)
        status.update(state='complete',stage='complete');write_json(root/'pipeline-status.json',status)
        print('UNIFORM_EXPERIMENT_COMPLETE',root,flush=True)
    except BaseException as exc:
        status.update(state='failed',error=repr(exc));write_json(root/'pipeline-status.json',status);raise
    finally:lock.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/uniform.json');p.add_argument('--baseline',default='artifacts/experiments-20261127')
    p.add_argument('--out',default='artifacts/experiments-uniform-20261127');p.add_argument('--gpus',default='0,1,2,3')
    p.add_argument('--execute',action='store_true');p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if not args.execute:
        print(json.dumps({'runs':all_runs(),'config':args.config,'baseline':args.baseline,'output':args.out,'execution':'disabled; add --execute'},indent=2));return
    execute(args)

if __name__=='__main__':main()
