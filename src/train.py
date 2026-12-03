"""Paired-stream FP32 training. CLI defaults to a short smoke run; main runs opt in."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from tqdm.auto import tqdm
from .tracking import WandbTracker, write_json
from .data import Spiral, SpiralConfig, RNGStreams, embedding, sample_times
from .models import PredictionMLP
from .parameterization import interpolate, to_velocity


def read_config(path='configs/uniform.json'):
    return json.loads(Path(path).read_text())


def validate_config(c):
    if c['time'].get('distribution', 'logit_normal') not in ('logit_normal', 'uniform'):
        raise ValueError('Unsupported training time distribution')
    logging = c.get('logging', {})
    if logging.get('every', 0) < 1 or logging.get('wandb', {}).get('mode') not in ('online', 'offline', 'disabled'):
        raise ValueError('Require logging.every >= 1 and online/offline/disabled W&B mode')
    if c['dimension'] not in (2, 8, 16, 512) or c['target'] not in ('x', 'epsilon', 'v'):
        raise ValueError('Unsupported experiment condition')
    if type(c['seed']) is not int or not 0 <= c['seed'] < 2**32 - 100000:
        raise ValueError('Seed must be a nonnegative integer below 2**32 - 100000')
    if c['depth'] != 5 or c['activation'] != 'ReLU' or c['precision'] != 'float32':
        raise ValueError('Baseline architecture/precision must stay fixed')
    if not 0 < c['time']['delta'] < .5 or c['steps'] < 1 or c['batch_size'] < 1:
        raise ValueError('Invalid time interval or budget')
    if c['width'] not in (256, 1024) or (c['width'] == 1024 and c['dimension'] != 512):
        raise ValueError('Unsupported capacity control')


def make_model(c, device):
    return PredictionMLP(c['dimension'], width=c['width'], time_dim=c['time_dim'],
                         depth=c['depth'], seed=c['seed'], time_max_period=c['time_max_period']).to(device)


def metadata():
    def git(*args):
        return subprocess.check_output(['git', *args], text=True).strip()
    try:
        commit, dirty = git('rev-parse', 'HEAD'), bool(git('status', '--porcelain'))
        # Hash tracked source plus new implementation files, excluding artifacts/dependencies.
        names = sorted({str(p) for root in ('src', 'scripts', 'configs') for p in Path(root).rglob('*') if p.is_file() and '__pycache__' not in str(p)} | {str(p) for p in (Path('requirements.lock'), Path('pyproject.toml')) if p.exists()})
        digest = hashlib.sha256()
        for name in names:
            p = Path(name)
            if p.is_file():
                digest.update(name.encode()); digest.update(p.read_bytes())
        source_hash = digest.hexdigest()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit, dirty, source_hash = None, True, None
    return {'python': platform.python_version(), 'torch': torch.__version__,
            'cuda': torch.version.cuda, 'cuda_arch_list': torch.cuda.get_arch_list(),
            'commit': commit, 'dirty': dirty, 'source_sha256': source_hash,
            'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}


def make_batch(c, spiral, P, rng, n=None):
    n = n or c['batch_size']; device = P.device
    u = spiral.sample(n, rng['data'], device=device)
    x = u @ P.T
    noise = torch.randn(x.shape, generator=rng['noise'], device=device)
    t = sample_times(n, rng['time'], device=device, **c['time'])
    return x, noise, t


@torch.no_grad()
def validation(c, model, spiral, P):
    """Fresh fixed held-out streams; does not consume any training RNG."""
    rng = RNGStreams(c['seed'] + 100000, device=P.device)
    validation_config = {**c, 'time': c.get('validation_time', c['time'])}
    x, noise, t = make_batch(validation_config, spiral, P, rng, c['validation_samples'])
    z = interpolate(x, noise, t)
    error = to_velocity(model(z, t), z, t, c['target']) - (x-noise)
    parallel = error @ P
    perp = error - parallel @ P.T
    rows = []
    for low, high in zip(torch.linspace(0, 1, c['validation_bins']+1)[:-1], torch.linspace(0, 1, c['validation_bins']+1)[1:]):
        mask = (t[:, 0] >= low.to(t.device)) & (t[:, 0] < high.to(t.device))
        count = int(mask.sum())
        rows.append({'t_low': float(low), 't_high': float(high), 'count': count,
                     'coordinate_mse': float(error[mask].square().mean()) if count else None,
                     'parallel_vector_mse': float(parallel[mask].square().sum(1).mean()) if count else None,
                     'perpendicular_coordinate_mse': float(perp[mask].square().sum(1).mean()/(c['dimension']-2)) if count and c['dimension']>2 else None})
    return {'coordinate_mse': float(error.square().mean()), 'vector_mse': float(error.square().sum(1).mean()), 'bins': rows}


def atomic_save(payload, path):
    path = Path(path); temp = path.with_suffix('.tmp')
    torch.save(payload, temp); os.replace(temp, path)


def load_run(path, device='cpu'):
    state = torch.load(path, map_location=device, weights_only=False)
    c = state['config']; model = make_model(c, device)
    model.load_state_dict(state['model']); model.eval()
    return c, model, Spiral(SpiralConfig(**c['spiral'])), state['projection'].to(device)


def train(c, out, device='cpu', resume=False, stop_after=None):
    validate_config(c)
    torch.use_deterministic_algorithms(True)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    checkpoint = out/'last.pt'
    if checkpoint.exists() and not resume:
        raise FileExistsError(f'{checkpoint} already exists; use --resume')
    model = make_model(c, device); spiral = Spiral(SpiralConfig(**c['spiral']))
    P = embedding(c['dimension'], seed=c['projection_seed'], device=device)
    rng = RNGStreams(c['seed'], device=device)
    opt = torch.optim.Adam(model.parameters(), **{**c['optimizer'], 'betas': tuple(c['optimizer']['betas'])})
    start, elapsed = 0, 0.
    env = metadata()
    if resume:
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        if state['config'] != c:
            raise ValueError('Resume requires exactly the saved configuration')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        rng.load_state_dict(state['rng']); P = state['projection'].to(device)
        start, elapsed = state['step'], state['elapsed_seconds']
        if state.get('environment', {}).get('source_sha256') != env['source_sha256']:
            raise ValueError('Source changed since checkpoint; refusing an unrecorded resume')
        # Discard log records beyond the committed checkpoint after interrupted writes.
        log = out/'history.jsonl'
        if log.exists():
            records = [json.loads(s) for s in log.read_text().splitlines() if s.strip()]
            log.write_text(''.join(json.dumps(r)+'\n' for r in records if r['step'] <= start))
    (out/'config.json').write_text(json.dumps(c, indent=2))
    (out/'environment.json').write_text(json.dumps(env, indent=2))
    (out/'data.json').write_text(json.dumps(spiral.metadata(), indent=2))
    start_time = time.monotonic()
    status = {'state': 'running', 'phase': c['phase'], 'step': start}
    (out/'status.json').write_text(json.dumps(status))
    end = min(c['steps'], stop_after) if stop_after is not None else c['steps']
    tracker = None
    completed = start
    try:
        tracker = WandbTracker(c, out, env, sum(p.numel() for p in model.parameters()), resume=resume, checkpoint_step=start)
        start_time = time.monotonic()  # Exclude authentication/service startup from training throughput.
        with (out/'history.jsonl').open('a') as log, tqdm(total=c['steps'], initial=start,
                desc=c.get('run_id', out.name), unit='step', dynamic_ncols=True, mininterval=.5,
                disable=not c['logging']['progress']) as progress:
            last_validation = None
            for step in range(start+1, end+1):
                model.train(); x, noise, t = make_batch(c, spiral, P, rng)
                z = interpolate(x, noise, t)
                err = to_velocity(model(z, t), z, t, c['target']) - (x-noise)
                loss = err.square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite loss at step {step}')
                opt.zero_grad(set_to_none=True); loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError(f'Nonfinite gradient at step {step}')
                opt.step()
                record = {'step': step, 'coordinate_mse': float(loss.detach()), 'vector_mse': float(loss.detach())*c['dimension']}
                if step % c['validation_every'] == 0 or step == end:
                    model.eval(); record['validation'] = validation(c, model, spiral, P)
                log.write(json.dumps(record, allow_nan=False)+'\n'); log.flush()
                completed = step
                status['step'] = step
                progress.update(1)
                postfix = {'loss': f"{record['coordinate_mse']:.5g}"}
                if 'validation' in record:
                    last_validation = record['validation']['coordinate_mse']
                if last_validation is not None:
                    postfix['val'] = f"{last_validation:.5g}"
                progress.set_postfix(postfix, refresh=False)
                if step % c['logging']['every'] == 0 or 'validation' in record or step == end:
                    duration = time.monotonic()-start_time
                    snapshot = {'step':step,'total':c['steps'],'coordinate_mse':record['coordinate_mse'],
                                'elapsed_seconds':elapsed+duration,'steps_per_second':(step-start)/max(duration,1e-9)}
                    if 'validation' in record:
                        snapshot['validation_coordinate_mse'] = record['validation']['coordinate_mse']
                    write_json(out/'progress.json', snapshot)
                    tracker.log(record, opt.param_groups[0]['lr'], elapsed+duration, snapshot['steps_per_second'])
                if step % c['checkpoint_every'] == 0 or step == end:
                    atomic_save({'config': c, 'model': model.state_dict(), 'optimizer': opt.state_dict(),
                                 'projection': P, 'rng': rng.state_dict(), 'step': step,
                                 'elapsed_seconds': elapsed+time.monotonic()-start_time,
                                 'environment': env, 'parameters': sum(p.numel() for p in model.parameters())}, checkpoint)
                    tracker.checkpoint(step)
        status.update(state='complete' if end == c['steps'] else 'interrupted', step=end)
    except BaseException as exc:
        status.update(state='failed', step=completed, error=repr(exc)); raise
    finally:
        write_json(out/'status.json', status)
        if tracker is not None:
            try:
                tracker.finish(status)
            except Exception as exc:
                status.update(state='failed', logging_error=repr(exc))
                write_json(out/'status.json', status)
                raise
    return checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/uniform.json'); p.add_argument('--out', required=True)
    p.add_argument('--device', default='cpu'); p.add_argument('--target', choices=['x','epsilon','v'])
    p.add_argument('--seed', type=int); p.add_argument('--dimension', type=int); p.add_argument('--width', type=int)
    p.add_argument('--phase', choices=['smoke','pilot','main','capacity'], default='smoke')
    p.add_argument('--steps', type=int); p.add_argument('--resume', action='store_true')
    p.add_argument('--wandb-mode', choices=['online','offline','disabled'])
    p.add_argument('--wandb-project'); p.add_argument('--wandb-entity')
    p.add_argument('--log-every', type=int); p.add_argument('--no-progress', action='store_true')
    p.add_argument('--allow-training', action='store_true', help='Required to launch pilot/main/capacity')
    args = p.parse_args(); c = read_config(args.config)
    for key in ('target','dimension','width','seed'):
        if getattr(args,key) is not None: c[key] = getattr(args,key)
    for key in ('mode','project','entity'):
        value = getattr(args, 'wandb_'+key)
        if value is not None: c['logging']['wandb'][key] = value
    if args.log_every is not None: c['logging']['every'] = args.log_every
    if args.no_progress: c['logging']['progress'] = False
    c['phase'] = args.phase
    c['run_id'] = Path(args.out).name
    if args.phase != 'smoke' and not args.allow_training:
        p.error('Pilot/main/capacity require explicit --allow-training after code review')
    c['steps'] = args.steps if args.steps is not None else (8 if args.phase=='smoke' else 5000 if args.phase=='pilot' else c['steps'])
    if args.phase == 'smoke':
        if args.wandb_mode is None: c['logging']['wandb']['mode'] = 'offline'
        if c['steps'] > 32: p.error('Smoke budget is limited to 32 steps')
        c['batch_size'] = 16; c['validation_samples'] = 32
    train(c, args.out, args.device, args.resume)

if __name__ == '__main__': main()
