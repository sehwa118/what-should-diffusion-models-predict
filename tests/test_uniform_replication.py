import copy
import json
from pathlib import Path
import pytest
import torch
from src.data import RNGStreams,Spiral,embedding,sample_times
from src.train import read_config,make_batch,make_model,validation,train
from scripts.run_uniform_experiment import assert_only_time_law_changed,all_runs


def uniform_config():
    c=read_config('configs/uniform.json');c.update(steps=4,batch_size=8,validation_samples=16,validation_every=2,checkpoint_every=2,phase='smoke')
    c['logging']['wandb']['mode']='disabled';c['logging']['progress']=False
    return c


def test_uniform_conditional_cdf_and_rng_resume():
    g=torch.Generator().manual_seed(45);state=g.get_state();t=sample_times(100000,g,distribution='uniform',delta=.001)
    assert t.shape==(100000,1) and bool(((t>=.001)&(t<=.999)).all())
    assert float(t.mean())==pytest.approx(.5,abs=.003)
    assert float(t.var())==pytest.approx(.998**2/12,abs=.001)
    for threshold in [.005,.1,.25,.5,.9,.995]:
        assert float((t<threshold).float().mean())==pytest.approx((threshold-.001)/.998,abs=.004)
    g.set_state(state);assert torch.equal(t,sample_times(100000,g,distribution='uniform',delta=.001))
    with pytest.raises(ValueError):sample_times(3,g,distribution='unknown')


def test_uniform_only_scientific_config_change():
    old=read_config('configs/base.json');old['sampling']['steps']=800
    new=read_config('configs/uniform.json');assert_only_time_law_changed(new,old)
    bad=copy.deepcopy(new);bad['optimizer']['lr']*=.5
    with pytest.raises(AssertionError):assert_only_time_law_changed(bad,old)
    assert len(all_runs())==15 and len(set(all_runs()))==15
    assert all(name.startswith('uniform-') and name.endswith('-s0') for name in all_runs())


def test_training_law_changes_but_data_noise_initialization_validation_do_not():
    old=read_config('configs/base.json');new=read_config('configs/uniform.json')
    old['validation_samples']=new['validation_samples']=32
    P=embedding(16);spiral=Spiral()
    old['dimension']=new['dimension']=16
    a=make_batch(old,spiral,P,RNGStreams(0));b=make_batch(new,spiral,P,RNGStreams(0))
    assert torch.equal(a[0],b[0]) and torch.equal(a[1],b[1])
    assert not torch.equal(a[2],b[2])
    ma,mb=make_model(old,'cpu'),make_model(new,'cpu')
    assert all(torch.equal(v,mb.state_dict()[k]) for k,v in ma.state_dict().items())
    assert validation(old,ma,spiral,P)==validation(new,mb,spiral,P)


@pytest.mark.parametrize('target',['x','epsilon','v'])
def test_uniform_checkpoint_resume_and_paired_data_rng(tmp_path,target):
    c=uniform_config();c['target']=target
    full=train(c,tmp_path/'full');train(c,tmp_path/'resumed',stop_after=2)
    resumed=train(c,tmp_path/'resumed',resume=True)
    a,b=[torch.load(p,weights_only=False) for p in [full,resumed]]
    assert all(torch.equal(v,b['model'][k]) for k,v in a['model'].items())
    assert (full.parent/'history.jsonl').read_text()==(resumed.parent/'history.jsonl').read_text()
    logit=copy.deepcopy(c);logit['time'].pop('distribution');logit.pop('validation_time')
    baseline=train(logit,tmp_path/'logit')
    reference=torch.load(baseline,weights_only=False)
    for key in ['data','noise']:assert torch.equal(a['rng'][key],reference['rng'][key])
    assert torch.equal(a['projection'],reference['projection'])


def test_comparison_preserves_failed_generation_as_na(tmp_path,monkeypatch):
    from scripts.run_uniform_experiment import aggregate,all_runs
    root=tmp_path/'new';baseline=tmp_path/'old'
    for name in all_runs():
        old_name=name.removeprefix('uniform-');phase,D,width,target,seed=old_name.split('-')
        data={'schema_version':1,'run_id':name,'D':int(D[1:]),'width':int(width[1:]),'target':target,'seed':0,
              'times':[.001,.999],'frames':[[[0.,1.]],[[None,None]]],'reference':[[0.,0.]],'off_subspace_rms':[1.,None]}
        metrics={k:None for k in ['sliced_wasserstein_2d','off_subspace_rms','curve_distance_mean','occupancy_total_variation']}
        metrics.update(diverged_fraction=1.,nonfinite_fraction=1.,offscreen_fraction=1.)
        record={k:data[k] for k in ['run_id','D','width','target','seed']};record.update(metrics=metrics,provenance={'protocol_sha256':'same'})
        for directory,run_id in [(root,name),(baseline,old_name)]:
            web=directory/'final-evaluation/web';results=directory/'final-evaluation/results';web.mkdir(parents=True,exist_ok=True);results.mkdir(parents=True,exist_ok=True)
            (web/f'{run_id}.json').write_text(json.dumps({**data,'run_id':run_id}))
            (results/f'{run_id}.evaluation.json').write_text(json.dumps({**record,'run_id':run_id}))
    # Report publication is redirected to a scratch directory for this test.
    monkeypatch.chdir(tmp_path);Path('reports').mkdir()
    rows=aggregate(root,baseline)
    assert len(rows)==15 and all(r['uniform_nonfinite_fraction']==1 for r in rows)
    assert 'N/A' in (root/'UNIFORM_RESULTS.md').read_text()
