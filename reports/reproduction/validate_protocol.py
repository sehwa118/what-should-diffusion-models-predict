import copy,json,os,time,sys
from pathlib import Path
import torch
from src.train import load_run
from src.evaluate import evaluate
from scripts.export_web import write_json

torch.set_num_threads(2)
root=Path('artifacts/experiments-20261127');out=root/'final-evaluation'
mode=sys.argv[1];target=sys.argv[2]
run=root/f'{"capacity" if mode=="capacity" else "main"}-D512-w{1024 if mode=="capacity" else 256}-{target}-s0'
c,model,spiral,P=load_run(run/'last.pt','cuda:0')
results=[];previous=None
settings=[(n,.001) for n in (400,800)] if mode=='capacity' else [(800,d) for d in (.01,.001,.0001)]
for steps,delta in settings:
    config=copy.deepcopy(c);config['time']['delta']=delta
    begin=time.monotonic()
    metrics,payload=evaluate(config,model,spiral,P,sample_count=512 if mode=='capacity' else 256,web_samples=512 if mode=='capacity' else 0,batch_size=512,steps=steps,split='validation')
    record={'run_id':run.name,'steps':steps,'delta':delta,'split':'validation','sample_count':512 if mode=='capacity' else 256,'metrics':metrics,'seconds':time.monotonic()-begin,
            'training_delta':c['time']['delta'],'outside_training_interval':delta<c['time']['delta']}
    if mode=='capacity':
        endpoint=torch.tensor(payload['frames'][-1])
        if previous is not None:record['projected_endpoint_rms_change_from_previous']=float((endpoint-previous).square().sum(1).mean().sqrt())
        previous=endpoint
    results.append(record)
    write_json(out/f'{mode}-validation-{target}.json',results)
    print(mode,target,'steps',steps,'delta',delta,'swd',metrics['sliced_wasserstein_2d'],'perp',metrics['off_subspace_rms'],'diverged',metrics['diverged_fraction'],flush=True)
