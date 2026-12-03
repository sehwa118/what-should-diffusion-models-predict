"""Read-only tail transports from the true noisy-data marginal to t=.999."""
import argparse,json,time
from pathlib import Path
import torch
from src.train import load_run
from src.evaluate import seeded_generator
from src.parameterization import to_velocity,interpolate
from scripts.export_web import write_json,checkpoint_hash
from reports.reproduction.diagnose_endpoints import components


@torch.no_grad()
def heun_interval(field,z0,start,end,steps):
    z=z0.clone();times=torch.linspace(start,end,steps+1,device=z.device,dtype=z.dtype)
    for i in range(steps):
        t,tn=times[i],times[i+1];dt=tn-t;f=field(z,t);predictor=z+dt*f
        z=z+.5*dt*(f+field(predictor,tn))
    return z


@torch.inference_mode()
def diagnose_tail(checkpoint,out):
    started=time.monotonic();checkpoint=Path(checkpoint);initial_hash=checkpoint_hash(checkpoint)
    c,model,spiral,P=load_run(checkpoint,'cuda:0');basis=torch.linalg.qr(P.double(),mode='reduced').Q
    n=10000;shown=2048
    x=(spiral.sample(n,seeded_generator(61000,'cuda:0'),device='cuda:0')@P.T)[:shown]
    noise=torch.randn((n,P.shape[0]),generator=seeded_generator(61001,'cuda:0'),device='cuda:0')[:shown]
    q=lambda z:z.double()-(z.double()@basis)@basis.T
    result={'run_id':checkpoint.parent.name,'D':P.shape[0],'width':c['width'],'target':c['target'],'count':shown,
            'data_policy':'First 2048 of the same 10000 diagnostic paired samples; no generated-state selection.',
            'steps':400,'end_time':.999,'checkpoint_sha256':initial_hash,'rows':[]}
    for start in [.9,.98,.99]:
        z0=interpolate(x,noise,start);q0=q(z0);expected=q0*((1-.999)/(1-start))
        final=heun_interval(lambda z,t:to_velocity(model(z,t),z,t,c['target']),z0,start,.999,400)
        control=heun_interval(lambda z,t:-z/(1-t),z0,start,.999,400)
        result['rows'].append({'start':start,'initial_perpendicular_rms':float(q0.square().sum(1).mean().sqrt()),
            'reference_end_perpendicular_rms':float(expected.square().sum(1).mean().sqrt()),
            'model_end_perpendicular_rms':float(q(final).square().sum(1).mean().sqrt()),
            'perpendicular_transport_error_rms':float((q(final)-expected).square().sum(1).mean().sqrt()),
            'solver_control_perpendicular_error_rms':float((q(control)-expected).square().sum(1).mean().sqrt()),
            'nonfinite_fraction':1-float(torch.isfinite(final).all(1).float().mean())})
    assert checkpoint_hash(checkpoint)==initial_hash
    result['seconds']=time.monotonic()-started;write_json(Path(out)/(checkpoint.parent.name+'.tail.json'),result)
    print(result['run_id'],'tail diagnosed',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkpoints',nargs='+');p.add_argument('--out',required=True);a=p.parse_args();torch.set_num_threads(2)
    for checkpoint in a.checkpoints:diagnose_tail(checkpoint,a.out)
if __name__=='__main__':main()
