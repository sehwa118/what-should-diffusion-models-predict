import copy
import json
import torch
import pytest
from src.train import read_config, make_model, make_batch, train, validation
from src.data import Spiral, SpiralConfig, RNGStreams, embedding
from scripts.run_matrix import conditions


def small_config(target='v', dimension=2):
    c=read_config(); c.update(target=target,dimension=dimension,steps=4,batch_size=8,validation_samples=12,validation_every=2,checkpoint_every=2,phase='smoke')
    c['logging']['progress']=False
    c['logging']['wandb']['mode']='disabled'
    return c


def test_matrix_scope():
    assert len(conditions('main'))==12
    assert len(conditions('capacity'))==3
    assert {c['seed'] for phase in ('main','capacity') for c in conditions(phase)}=={0}


@pytest.mark.parametrize('seed',[0,1,2])
@pytest.mark.parametrize('target',['x','epsilon','v'])
def test_exact_resume(tmp_path,target,seed):
    c=small_config(target); c['seed']=seed
    full=train(c,tmp_path/'full')
    train(c,tmp_path/'resumed',stop_after=2)
    resumed=train(c,tmp_path/'resumed',resume=True)
    a,b=[torch.load(p,weights_only=False) for p in (full,resumed)]
    assert a['step']==b['step']==4
    for k in a['model']: assert torch.equal(a['model'][k],b['model'][k]),k
    assert (tmp_path/'full/history.jsonl').read_text()==(tmp_path/'resumed/history.jsonl').read_text()


def test_evaluation_does_not_change_training_stream():
    c=small_config(); P=embedding(2); spiral=Spiral(SpiralConfig(**c['spiral']))
    r1,r2=RNGStreams(0),RNGStreams(0)
    model=make_model(c,'cpu')
    validation(c,model,spiral,P)
    for a,b in zip(make_batch(c,spiral,P,r1),make_batch(c,spiral,P,r2)): assert torch.equal(a,b)


def test_targets_share_initialization_and_batches():
    configs=[small_config(t,512) for t in ['x','epsilon','v']]
    models=[make_model(c,'cpu') for c in configs]
    for k in models[0].state_dict():
        assert all(torch.equal(models[0].state_dict()[k],m.state_dict()[k]) for m in models[1:])
    batches=[make_batch(c,Spiral(),embedding(512),RNGStreams(0)) for c in configs]
    for batch in batches[1:]:
        assert all(torch.equal(a,b) for a,b in zip(batches[0],batch))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.parametrize('target',['x','epsilon','v'])
def test_cpu_gpu_loss_gradients(target):
    c=small_config(target,512); cpu=make_model(c,'cpu'); gpu=make_model(c,'cuda:0'); gpu.load_state_dict(cpu.state_dict())
    from src.parameterization import to_velocity,interpolate
    g=torch.Generator().manual_seed(12)
    x=torch.randn(16,512,generator=g); eps=torch.randn(16,512,generator=g); t=torch.linspace(.01,.99,16)[:,None]
    z=interpolate(x,eps,t); losses=[]
    for m,dev in [(cpu,'cpu'),(gpu,'cuda:0')]:
        loss=(to_velocity(m(z.to(dev),t.to(dev)),z.to(dev),t.to(dev),target)-(x-eps).to(dev)).square().mean()
        loss.backward(); losses.append(loss.detach().cpu())
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters())
    torch.testing.assert_close(*losses,rtol=3e-5,atol=1e-5)
    for a,b in zip(cpu.parameters(),gpu.parameters()): torch.testing.assert_close(a.grad,b.grad.cpu(),rtol=5e-3,atol=2e-5)


def test_additional_seed_pairing():
    from scripts.run_uniform_experiment import all_runs
    assert len(set(all_runs(0)+all_runs(1)+all_runs(2))) == 45
    states=[]
    for seed in (1,2):
        configs=[small_config(t,512) for t in ('x','epsilon','v')]
        for c in configs:c['seed']=seed
        models=[make_model(c,'cpu').state_dict() for c in configs]
        for key in models[0]:
            assert all(torch.equal(models[0][key],m[key]) for m in models[1:])
        batches=[make_batch(c,Spiral(),embedding(512),RNGStreams(seed)) for c in configs]
        assert all(all(torch.equal(a,b) for a,b in zip(batches[0],batch)) for batch in batches[1:])
        states.append(models[0])
    assert any(not torch.equal(states[0][k],states[1][k]) for k in states[0])
