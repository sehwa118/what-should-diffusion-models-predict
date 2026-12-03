import math
import torch
import pytest
from reports.reproduction.diagnose_endpoints import components,time_coverage,first_layer_nullspace
from src.models import PredictionMLP
from src.parameterization import to_velocity
from src.sample import integrate


def test_components_orthogonal_mse_and_na():
    e=torch.tensor([[1.,2.,3.,4.],[1.,2.,3.,4.]],dtype=torch.float64)
    p=torch.eye(4,dtype=torch.float64)[:,:2];r=components(e,p)
    assert r['vector_mse']==30
    assert r['parallel_vector_mse']==5
    assert r['perpendicular_vector_mse']==25
    assert r['coordinate_mse']==7.5
    assert r['empirical_mean_perpendicular_error_vector_rms']==5
    assert components(e[:,:2],torch.eye(2,dtype=torch.float64))['perpendicular_coordinate_mse'] is None


def test_time_coverage_tails_and_symmetry():
    rows=time_coverage(-.8,.8,.001,1024,50000)
    r=next(r for r in rows if r['side']=='start' and r['right']==.005)
    assert r['expected_training_pairs']==pytest.approx(.4984739,rel=1e-6)
    rows=time_coverage(0,.8,.001,1024,50000)
    assert all(rows[i]['probability']==pytest.approx(rows[i+1]['probability'],abs=1e-15) for i in range(0,len(rows),2))


def test_first_layer_common_nullspace_and_field_gains():
    model=PredictionMLP(12,width=4,seed=3).double()
    P=torch.eye(12,dtype=torch.float64)[:,:2]
    info,h=first_layer_nullspace(model,P)
    assert info['dimension']==6
    assert info['A_residual']<1e-12 and info['data_projection_residual']<1e-12
    z=torch.randn(5,12,dtype=torch.float64)
    for t in [.001,.5,.999]:
        f1,f2=model(z,t),model(z+.1*h,t)
        torch.testing.assert_close(f1,f2,atol=1e-14,rtol=1e-12)
        for target,gain in [('epsilon',1/t),('x',-1/(1-t)),('v',0.)]:
            difference=to_velocity(f2,z+.1*h,t,target)-to_velocity(f1,z,t,target)
            torch.testing.assert_close(difference,(.1*gain*h).expand_as(z),atol=1e-10,rtol=1e-10)


@pytest.mark.parametrize('target,expected_scale',[('epsilon',999.),('v',1.),('x',.001/.999)])
def test_heun_preserves_exact_nullspace_flow_scalings(target,expected_scale):
    # The output is completely independent of the second input coordinate.
    field=lambda z,t:to_velocity(torch.stack((z[:,0]*.2,torch.zeros_like(z[:,1])),dim=1),z,t,target)
    a=torch.tensor([[.2,.3]],dtype=torch.float64);b=a+torch.tensor([[0.,.1]],dtype=torch.float64)
    za=integrate(field,a,steps=17);zb=integrate(field,b,steps=17)
    assert (zb-za)[0,1].item()==pytest.approx(.1*expected_scale,rel=1e-10,abs=1e-10)


def test_tail_interval_preserves_initial_and_exact_perpendicular_shrink():
    from reports.reproduction.diagnose_endpoint_tails import heun_interval
    initial=torch.tensor([[2.,-1.,.5]],dtype=torch.float64);saved=initial.clone()
    final=heun_interval(lambda z,t:-z/(1-t),initial,.99,.999,37)
    torch.testing.assert_close(final,initial*.1,rtol=1e-11,atol=1e-12)
    torch.testing.assert_close(initial,saved)
