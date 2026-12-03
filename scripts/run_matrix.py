"""Seed-aware GPU queue with one live tqdm bar per active training run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tqdm.auto import tqdm
from src.train import read_config


def conditions(phase, seed=0):
    dims = [512] if phase == 'capacity' else [2,512] if phase == 'pilot' else [2,8,16,512]
    return [{'dimension': d, 'width': 1024 if phase=='capacity' else 256, 'target': target, 'seed': seed}
            for d in dims for target in ['x','epsilon','v']]


def refresh_bar(bar, out):
    path = out/'progress.json'
    if not path.exists():
        return
    snapshot = json.loads(path.read_text())
    bar.total = snapshot['total']
    bar.update(max(0, snapshot['step']-bar.n))
    postfix = {'loss': f"{snapshot['coordinate_mse']:.5g}"}
    if 'validation_coordinate_mse' in snapshot:
        bar.last_validation = snapshot['validation_coordinate_mse']
    if getattr(bar, 'last_validation', None) is not None:
        postfix['val'] = f'{bar.last_validation:.5g}'
    bar.set_postfix(postfix, refresh=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['pilot','main','capacity'], default='main')
    p.add_argument('--gpus', default='0,1,2,3'); p.add_argument('--execute', action='store_true')
    p.add_argument('--out', default='artifacts'); p.add_argument('--resume', action='store_true')
    p.add_argument('--config', default='configs/uniform.json')
    p.add_argument('--run-prefix', default='', help='Distinct cohort prefix for run directories and W&B names')
    p.add_argument('--wandb-mode', choices=['online','offline','disabled'])
    p.add_argument('--wandb-project'); p.add_argument('--wandb-entity')
    p.add_argument('--log-every', type=int); p.add_argument('--no-progress', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args(); jobs = conditions(args.phase, args.seed)
    if any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_prefix):
        p.error('run-prefix may contain only letters, digits, underscore and hyphen')
    config = read_config(args.config)
    if not args.execute:
        print(json.dumps({'phase':args.phase,'jobs':jobs,'logging':config['logging'],'time':config['time'],'run_prefix':args.run_prefix,
                          'execution':'disabled; requires --execute after user review'}, indent=2)); return
    gpus = [int(s) for s in args.gpus.split(',')]
    if not gpus or len(set(gpus)) != len(gpus): p.error('GPU IDs must be unique and nonempty')
    query = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'], text=True)
    available = {int(row.split(',')[0]) for row in query.splitlines() if all(int(s.strip())==0 for s in row.split(',')[1:])}
    if not set(gpus) <= available: p.error(f'Selected GPUs are absent or busy. Idle GPUs: {sorted(available)}')
    total = 5000 if args.phase == 'pilot' else config['steps']
    active = {}; failures = []
    root = Path(args.out); root.mkdir(parents=True, exist_ok=True)
    try:
        while jobs or active:
            for gpu in gpus:
                if gpu in active or not jobs: continue
                c = jobs.pop(0); run_id = f"{args.run_prefix}{args.phase}-D{c['dimension']}-w{c['width']}-{c['target']}-s{c['seed']}"
                out = root/run_id
                status = out/'status.json'
                if status.exists() and json.loads(status.read_text()).get('state') == 'complete':
                    tqdm.write('Already complete: '+run_id); continue
                cmd = [sys.executable,'-m','src.train','--config',args.config,'--out',str(out),'--device','cuda:0',
                       '--phase',args.phase,'--allow-training','--no-progress']
                for key in ['dimension','width','target','seed']: cmd += ['--'+key,str(c[key])]
                for key in ['wandb_mode','wandb_project','wandb_entity','log_every']:
                    value = getattr(args,key)
                    if value is not None: cmd += ['--'+key.replace('_','-'),str(value)]
                if args.resume and (out/'last.pt').exists(): cmd += ['--resume']
                out.mkdir(parents=True,exist_ok=True)
                handle = (out/'process.log').open('a')
                proc = subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu)},stdout=handle,stderr=subprocess.STDOUT)
                bar = tqdm(total=total,desc=f'GPU {gpu} {run_id}',unit='step',position=gpus.index(gpu),
                           dynamic_ncols=True,mininterval=.5,leave=False,disable=args.no_progress)
                active[gpu] = (proc,handle,run_id,out,bar)
            for gpu,(proc,handle,run_id,out,bar) in list(active.items()):
                refresh_bar(bar,out)
                code = proc.poll()
                if code is not None:
                    handle.close(); bar.close(); del active[gpu]
                    if code: failures.append({'run_id':run_id,'exit_code':code})
                    tqdm.write(run_id+(' failed; see '+str(out/'process.log') if code else ' complete'))
            if active: time.sleep(.5)
    finally:
        # Avoid orphan jobs if the foreground queue is interrupted.
        for proc,handle,run_id,out,bar in active.values():
            if proc.poll() is None: proc.terminate()
        for proc,handle,run_id,out,bar in active.values():
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
            handle.close(); bar.close()
    (root/f'{args.phase}-queue-status.json').write_text(json.dumps({'failures':failures},indent=2))
    if failures: raise SystemExit(1)

if __name__ == '__main__': main()
