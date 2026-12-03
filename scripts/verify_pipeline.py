"""Two optimization steps per condition, then checkpoint/export checks. Never a pilot."""
import json
from pathlib import Path
import torch
from src.train import read_config, train, metadata
from scripts.run_matrix import conditions
from scripts.export_web import export_checkpoint


def main():
    torch.set_num_threads(2)
    root=Path('artifacts/verification'); root.mkdir(parents=True,exist_ok=True)
    reports=[]
    for index,condition in enumerate(conditions('main')+conditions('capacity')):
        c=read_config(); c['logging']['wandb']['mode']='offline'; c.update(condition)
        c.update(steps=2,batch_size=16,validation_samples=32,validation_every=2,checkpoint_every=2,phase='smoke')
        run_id=f"smoke-D{c['dimension']}-w{c['width']}-{c['target']}-s0"
        c['run_id']=run_id
        device=f'cuda:{index%torch.cuda.device_count()}' if torch.cuda.is_available() else 'cpu'
        checkpoint=train(c,root/run_id,device)
        payload=export_checkpoint(checkpoint,root/'web',device=device,samples=32,web_samples=16,steps=4,batch_size=16)
        reports.append({'run_id':run_id,'device':device,'steps':2,'metrics':payload['metrics']})
        print(run_id,device,'passed',flush=True)
    # Exact GPU resume checks training as well as optimizer and RNG state restoration.
    if torch.cuda.is_available():
        c=read_config(); c['logging']['wandb']['mode']='offline'; c.update(steps=4,batch_size=16,validation_samples=32,validation_every=2,checkpoint_every=2,phase='smoke',target='v',dimension=512)
        a=train(c,root/'gpu-resume-full','cuda:0')
        train(c,root/'gpu-resume-split','cuda:0',stop_after=2)
        b=train(c,root/'gpu-resume-split','cuda:0',resume=True)
        sa,sb=[torch.load(p,map_location='cpu',weights_only=False) for p in (a,b)]
        assert all(torch.equal(sa['model'][key],sb['model'][key]) for key in sa['model'])
        assert (a.parent/'history.jsonl').read_text()==(b.parent/'history.jsonl').read_text()
    (root/'pipeline.json').write_text(json.dumps({'environment':metadata(),'conditions':reports,'gpu_resume':'passed' if torch.cuda.is_available() else 'not run'},indent=2,allow_nan=False))

if __name__=='__main__': main()
