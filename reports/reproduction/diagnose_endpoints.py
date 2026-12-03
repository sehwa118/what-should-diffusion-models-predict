"""Read-only fixed-time diagnostics on final checkpoints. No optimizer or sampling correction."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from src.train import load_run
from src.parameterization import to_velocity, from_velocity, interpolate
from src.evaluate import seeded_generator
from scripts.export_web import write_json,checkpoint_hash

TIMES=[.001,.0015,.002,.003,.005,.0075,.01,.02,.05,.1,.25,.5,.75,.9,.95,.98,.99,.9925,.995,.997,.998,.9985,.999]


def time_coverage(mu,sigma,delta,batch_size,steps):
    def cdf(t):return .5*math.erfc(-(math.log(t/(1-t))-mu)/(sigma*math.sqrt(2)))
    def survival(t):return .5*math.erfc((math.log(t/(1-t))-mu)/(sigma*math.sqrt(2)))
    norm=cdf(1-delta)-cdf(delta);n=batch_size*steps
    result=[]
    for upper in [.002,.005,.01,.02,.05,.1]:
        p=(cdf(upper)-cdf(delta))/norm
        result.append({'side':'start','left':delta,'right':upper,'probability':p,'expected_training_pairs':n*p})
        p=(survival(1-upper)-survival(1-delta))/norm
        result.append({'side':'end','left':1-upper,'right':1-delta,'probability':p,'expected_training_pairs':n*p})
    return result


def components(error,basis):
    """Population-over-probes MSE, separated into orthogonal geometric components."""
    e=error.double();parallel=e@basis
    perpendicular=e-parallel@basis.T
    vector=float(e.square().sum(1).mean())
    pvec=float(parallel.square().sum(1).mean())
    qvec=float(perpendicular.square().sum(1).mean()) if e.shape[1]>2 else 0.
    return {'coordinate_mse':vector/e.shape[1], 'coordinate_rmse':math.sqrt(vector/e.shape[1]),
            'vector_mse':vector,'vector_rms':math.sqrt(vector),
            'empirical_mean_error_vector_rms':float(e.mean(0).norm()),
            'empirical_mean_perpendicular_error_vector_rms':float(perpendicular.mean(0).norm()) if e.shape[1]>2 else 0.,
            'parallel_coordinate_mse':pvec/2,'parallel_vector_mse':pvec,
            'perpendicular_coordinate_mse':qvec/(e.shape[1]-2) if e.shape[1]>2 else None,
            'perpendicular_vector_mse':qvec,'perpendicular_vector_rms':math.sqrt(qvec)}


def first_layer_nullspace(model,P):
    """Fixed input directions annihilated by the first layer and orthogonal to data."""
    D=P.shape[0];A=model.net[0].weight[:,:D].detach().cpu().double()
    constraint=torch.cat((A,P.detach().cpu().double().T))
    _,singular,Vh=torch.linalg.svd(constraint,full_matrices=True)
    tolerance=max(constraint.shape)*torch.finfo(torch.float64).eps*float(singular.max())
    rank=int((singular>tolerance).sum());k=D-rank
    h=Vh[rank] if k else None
    return {'rank':rank,'dimension':k,'tolerance':tolerance,
            'first_layer_input_rank':int(torch.linalg.matrix_rank(A)),
            'A_residual':float((A@h).norm()) if k else None,
            'data_projection_residual':float((P.cpu().double().T@h).norm()) if k else None},h


@torch.inference_mode()
def diagnose(checkpoint,out,*,device='cuda:0',count=10000,times=TIMES):
    started=time.monotonic();checkpoint=Path(checkpoint);out=Path(out)
    original_hash=checkpoint_hash(checkpoint)
    c,model,spiral,P=load_run(checkpoint,device);D=P.shape[0]
    # Exact orthogonal decomposition in float64 avoids FP32 P^T P roundoff leaking
    # parallel residuals into tiny perpendicular errors. Model inputs still use saved FP32 P.
    basis=torch.linalg.qr(P.double(),mode='reduced').Q
    u=spiral.sample(count,seeded_generator(61000,device),device=device)
    x=u@P.T;eps=torch.randn(x.shape,generator=seeded_generator(61001,device),device=device)
    velocity=x-eps;rows=[]
    for t in times:
        z=interpolate(x,eps,t);direct=model(z,t);vhat=to_velocity(direct,z,t,c['target'])
        target={'x':x,'epsilon':eps,'v':velocity}[c['target']]
        raw=direct-target;verror=vhat-velocity
        t32=torch.tensor(t,dtype=torch.float32)
        factor={'x':1/float(1-t32),'epsilon':-1/float(t32),'v':1}[c['target']]
        residual=verror.double()-factor*raw.double()
        # Perfect paired output is a numerical roundoff control, not an oracle model.
        perfect_error=to_velocity(target,z,t,c['target'])-velocity
        epsilon_hat=from_velocity(vhat,z,t,'epsilon')
        implied_error=epsilon_hat-eps
        row={'t':t,'direct_error':components(raw,basis),'velocity_error':components(verror,basis),
             'implied_epsilon_error':components(implied_error,basis),'amplification_absolute':abs(factor),
             'conversion_identity_residual_coordinate_rmse':float(residual.square().mean().sqrt()),
             'perfect_pair_conversion_roundoff_rmse':float(perfect_error.double().square().mean().sqrt()),
             'zero_clean_baseline_velocity_error':components(-z/(1-t)-velocity,basis),
             'identity_epsilon_error':components(z-eps,basis),
             'velocity_error_nonfinite_fraction':1-float(torch.isfinite(verror).all(1).float().mean())}
        qz=z.double()-(z.double()@basis)@basis.T
        qv=vhat.double()-(vhat.double()@basis)@basis.T
        qdirect=direct.double()-(direct.double()@basis)@basis.T
        if D>2:
            qden=float(qz.square().sum())
            row.update({'velocity_perpendicular_radial_gain':float((qz*qv).sum())/qden,
                        'direct_perpendicular_radial_gain':float((qz*qdirect).sum())/qden,
                        'ideal_velocity_perpendicular_gain':-1/(1-t),
                        'perpendicular_velocity_oracle_error':components(qv+qz/(1-t),basis)})
        else:row.update({'velocity_perpendicular_radial_gain':None,'direct_perpendicular_radial_gain':None,'ideal_velocity_perpendicular_gain':None,'perpendicular_velocity_oracle_error':None})
        rows.append(row)
    null,h=first_layer_nullspace(model,P)
    null['population_off_subspace_rms_lower_bound']={
        'epsilon':(.999/.001)*math.sqrt(null['dimension']),
        'v':math.sqrt(null['dimension']),
        'x':(.001/.999)*math.sqrt(null['dimension'])}[c['target']]
    null['bound_endpoints']=[.001,.999]
    null['perturbation_probes']=[]
    if h is not None:
        direction=h.to(device=device,dtype=torch.float32);amplitude=.1
        for t in [.001,.01,.5,.99,.999]:
            z=interpolate(x[:64],eps[:64],t);zp=z+amplitude*direction
            a=model(z,t);b=model(zp,t)
            va=to_velocity(a,z,t,c['target']);vb=to_velocity(b,zp,t,c['target'])
            gain={'epsilon':1/t,'v':0.,'x':-1/(1-t)}[c['target']]
            null['perturbation_probes'].append({'t':t,'amplitude':amplitude,
                'direct_output_change_rms':float((b-a).double().square().mean().sqrt()),
                'velocity_directional_gain':float(((vb-va).double()@direction.double()).mean())/amplitude,
                'predicted_velocity_directional_gain':gain,
                'velocity_perturbation_identity_rms':float(((vb-va).double()-gain*amplitude*direction.double()).square().mean().sqrt())})
    # Separate precision control: same stored FP32 weights cast to float64, not retrained.
    double_model=copy.deepcopy(model).double();precision=[]
    for t in [.001,.005,.01,.99,.995,.999]:
        xs=x[:1024];es=eps[:1024];zf=interpolate(xs,es,t);zd=t*xs.double()+(1-t)*es.double()
        vf=to_velocity(model(zf,t),zf,t,c['target']).double()
        vd=to_velocity(double_model(zd,t),zd,t,c['target'])
        error=vd-(xs.double()-es.double())
        precision.append({'t':t,'sample_count':len(xs),'velocity_fp32_fp64_difference_rmse':float((vf-vd).square().mean().sqrt()),
                          'fp64_velocity_pair_error_rmse':float(error.square().mean().sqrt()),
                          'fp64_velocity_perpendicular_mse':components(error,basis)['perpendicular_coordinate_mse']})
    assert checkpoint_hash(checkpoint)==original_hash
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    result={'run_id':c.get('run_id',checkpoint.parent.name),'D':D,'width':c['width'],'target':c['target'],'seed':c['seed'],
            'sample_count':count,'data_seed':61000,'noise_seed':61001,'distribution':'True paired marginal z_t at each fixed time, held-out diagnostics; no ODE rollout.',
            'geometry':'Saved P orthonormalized in float64 for diagnostic decomposition only; network sees full-D FP32 input and time.',
            'checkpoint_sha256':original_hash,'checkpoint_step':saved['step'],'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'times':rows,'time_coverage':time_coverage(**c['time'],batch_size=c['batch_size'],steps=saved['step']),
            'first_layer_nullspace':null,'precision_control':precision,
            'limits':'Parallel paired errors include conditional uncertainty. Perpendicular true-marginal velocity is deterministic from z and has no such Bayes uncertainty. Nullspace lower bounds are population statements for Gaussian starts, not strict finite-sample bounds.',
            'elapsed_seconds':time.monotonic()-started}
    write_json(out/f"{result['run_id']}.json",result)
    print(result['run_id'],'diagnosed; null dimension',null['dimension'],'population perp RMS bound',null['population_off_subspace_rms_lower_bound'],flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkpoints',nargs='+');p.add_argument('--out',required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--count',type=int,default=10000)
    a=p.parse_args();torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    for checkpoint in a.checkpoints:diagnose(checkpoint,a.out,device=a.device,count=a.count)

if __name__=='__main__':main()
