import copy
import io
import json
import sys
import types

import pytest
import torch
from tqdm import tqdm

from src.tracking import WandbTracker, metrics_for_record
from src.train import train, read_config


class FakeRun:
    def __init__(self, kwargs):
        self.id = kwargs['id']; self.url = 'https://wandb.ai/test/project/runs/'+self.id
        self.summary = {}; self.logs = []; self.definitions = []; self.exit_code = None
    def define_metric(self,*args,**kwargs): self.definitions.append((args,kwargs))
    def log(self,metrics):
        torch.rand(11)  # Simulate SDK global RNG activity; training streams must remain unchanged.
        self.logs.append(metrics)
    def finish(self,exit_code): self.exit_code = exit_code


@pytest.fixture
def sdk(monkeypatch):
    calls=[]; runs=[]
    def init(**kwargs):
        calls.append(kwargs); run=FakeRun(kwargs); runs.append(run); return run
    fake=types.SimpleNamespace(init=init,login=lambda **kwargs:True,Settings=lambda **kwargs:kwargs)
    monkeypatch.setitem(sys.modules,'wandb',fake)
    return fake,calls,runs


def config(mode='disabled'):
    c=read_config(); c.update(phase='smoke',steps=4,batch_size=8,validation_samples=12,validation_every=2,checkpoint_every=2)
    c['logging'].update(progress=False,every=3); c['logging']['wandb']['mode']=mode
    return c


def test_metrics_include_bins_and_skip_na():
    row={'step':7,'coordinate_mse':2.,'vector_mse':4.,'validation':{'coordinate_mse':1.,'vector_mse':2.,'bins':[
        {'count':3,'t_low':0.,'t_high':.1,'parallel_vector_mse':2.,'perpendicular_coordinate_mse':None}]}}
    metrics=metrics_for_record(row,.0005,1)
    assert metrics['train/step']==metrics['validation/step']==7
    assert metrics['train/vector_mse']==4.
    assert metrics['validation_bins/bin_00/parallel_vector_mse']==2.
    assert 'validation_bins/bin_00/perpendicular_coordinate_mse' not in metrics


def test_logging_does_not_change_training_and_emits_real_validation(tmp_path,sdk):
    _,calls,runs=sdk
    a=train(config(),tmp_path/'disabled')
    b=train(config('online'),tmp_path/'enabled')
    sa,sb=[torch.load(p,weights_only=False) for p in (a,b)]
    assert all(torch.equal(sa['model'][k],sb['model'][k]) for k in sa['model'])
    assert (a.parent/'history.jsonl').read_text()==(b.parent/'history.jsonl').read_text()
    rows=runs[0].logs
    assert [r['train/step'] for r in rows]==[2,3,4] # periodic validation cannot be skipped by log interval
    assert rows[-1]['validation/coordinate_mse']==json.loads((b.parent/'history.jsonl').read_text().splitlines()[-1])['validation']['coordinate_mse']
    assert calls[0]['entity']=='rnsrns118-seoul-national-university'
    assert calls[0]['job_type']=='smoke' and calls[0]['save_code'] is False
    assert runs[0].summary['checkpoint/step']==4 and runs[0].summary['status']=='complete'
    assert runs[0].exit_code==0


def test_online_resume_uses_same_run_and_records_checkpoint(tmp_path,sdk):
    _,calls,runs=sdk; c=config('online')
    train(c,tmp_path/'run',stop_after=2)
    train(c,tmp_path/'run',resume=True)
    assert calls[0]['id']==calls[1]['id']
    assert calls[0]['resume']=='never' and calls[1]['resume']=='must'
    assert runs[1].summary['resume/checkpoint_step']==2
    assert runs[1].summary['logging/session']==1
    assert [r['train/step'] for r in runs[1].logs]==[3,4]
    assert len(json.loads((tmp_path/'run/wandb.json').read_text())['segments'])==2


def test_offline_resume_creates_explicit_syncable_segments(tmp_path,sdk):
    _,calls,runs=sdk; c=config('offline')
    train(c,tmp_path/'run',stop_after=2); train(c,tmp_path/'run',resume=True)
    assert calls[0]['id']!=calls[1]['id']
    assert calls[1]['resume']=='never'
    assert calls[0]['group']==calls[1]['group']


def test_no_auth_fails_before_optimization(tmp_path,sdk):
    fake,calls,runs=sdk; fake.login=lambda **kwargs:False
    with pytest.raises(RuntimeError,match='authentication required'):
        train(config('online'),tmp_path/'run')
    status=json.loads((tmp_path/'run/status.json').read_text())
    assert status['state']=='failed' and status['step']==0
    assert not (tmp_path/'run/last.pt').exists() and not calls


def test_failure_finalizes_wandb_with_failed_status(tmp_path,sdk,monkeypatch):
    import importlib
    module=importlib.import_module('src.train')
    def fail(*args,**kwargs): raise FloatingPointError('injected batch failure')
    monkeypatch.setattr(module,'make_batch',fail)
    with pytest.raises(FloatingPointError): train(config('online'),tmp_path/'run')
    assert sdk[2][0].exit_code==1
    assert sdk[2][0].summary['status']=='failed'


def test_progress_bar_resumes_at_checkpoint_and_shows_loss(tmp_path,monkeypatch):
    import importlib
    module=importlib.import_module('src.train'); stream=io.StringIO(); bars=[]
    def bar(**kwargs):
        kwargs.update(file=stream,mininterval=0); b=tqdm(**kwargs); bars.append(b); return b
    monkeypatch.setattr(module,'tqdm',bar)
    c=config(); c['logging']['progress']=True
    train(c,tmp_path/'run',stop_after=2); train(c,tmp_path/'run',resume=True)
    assert [b.initial for b in bars]==[0,2]
    assert [b.n for b in bars]==[2,4]
    assert 'loss=' in stream.getvalue() and 'val=' in stream.getvalue()


def test_queue_shows_independent_bars_and_keeps_worker_logs(tmp_path,monkeypatch):
    from scripts import run_matrix
    captured=[]; bars=[]; stream=io.StringIO()
    class QueueBar(tqdm):
        def __init__(self,*args,**kwargs):
            kwargs.update(file=stream,mininterval=0);super().__init__(*args,**kwargs);bars.append(self)
        @classmethod
        def write(cls,s,*args,**kwargs): pass
    class Process:
        def __init__(self,cmd,env,stdout,stderr):
            captured.append((cmd,env));self.returncode=0
            from pathlib import Path
            out=Path(cmd[cmd.index('--out')+1])
            (out/'progress.json').write_text(json.dumps({'step':5000,'total':5000,'coordinate_mse':.3,'validation_coordinate_mse':.4}))
        def poll(self): return 0
    monkeypatch.setattr(run_matrix,'tqdm',QueueBar)
    monkeypatch.setattr(run_matrix.subprocess,'Popen',Process)
    monkeypatch.setattr(run_matrix.subprocess,'check_output',lambda *a,**kw:'0, 0, 0\n1, 0, 0\n')
    monkeypatch.setattr(sys,'argv',['run_matrix','--phase','pilot','--gpus','0,1','--out',str(tmp_path),'--execute','--wandb-mode','offline'])
    run_matrix.main()
    assert len(captured)==len(bars)==6
    assert all('--no-progress' in cmd and cmd[cmd.index('--wandb-mode')+1]=='offline' for cmd,_ in captured)
    assert {env['CUDA_VISIBLE_DEVICES'] for _,env in captured}=={'0','1'}
    assert all(b.n==5000 and b.total==5000 for b in bars)
    assert all('loss=0.3' in b.postfix and 'val=0.4' in b.postfix for b in bars)
    assert len(list(tmp_path.glob('*/process.log')))==6
    assert json.loads((tmp_path/'pilot-queue-status.json').read_text())['failures']==[]


def test_uniform_wandb_cohort_is_separate(tmp_path,sdk):
    c=config('online');c['time']['distribution']='uniform';c['validation_time']={**c['time'],'distribution':'logit_normal'};c['run_id']='uniform-smoke-D2-w256-x-s0'
    train(c,tmp_path/'uniform')
    _,calls,runs=sdk
    assert calls[0]['group'].startswith('uniform-')
    assert 'time:uniform' in calls[0]['tags']
    assert runs[0].summary['time_distribution']=='uniform'
