"""Reproduce only the original time RNG; never construct a model or optimizer."""
import hashlib,json,time
from pathlib import Path
import torch
from src.data import RNGStreams,sample_times
from scripts.export_web import write_json

root=Path('artifacts/experiments-20261127');out=root/'endpoint-diagnostics'
state=torch.load(root/'main-D16-w256-epsilon-s0/last.pt',map_location='cpu',weights_only=False)
c=state['config'];steps=state['step'];batch=c['batch_size'];torch.set_num_threads(2)
rng=RNGStreams(c['seed'],device='cuda:0');times=torch.empty((steps,batch),device='cuda:0');started=time.monotonic()
for i in range(steps):
    times[i]=sample_times(batch,rng['time'],device='cuda:0',**c['time'])[:,0]
    if (i+1)%10000==0:print('Time RNG replay',i+1,'/',steps,flush=True)
matched=torch.equal(rng.state_dict()['time'].cpu(),state['rng']['time'].cpu())
assert matched,'Time generator end state differs from checkpoint'
# Bucket once; retain only counts, extrema, and an end-state hash.
bounds=sorted(set([.001,.999]+[v for u in [.002,.005,.01,.02,.05,.1] for v in [u,1-u]]))
boundary=torch.tensor(bounds,device='cuda:0',dtype=torch.float32)
hist=torch.bincount(torch.bucketize(times.flatten(),boundary,right=True),minlength=len(bounds)+1).cpu().tolist()
less=lambda x:sum(hist[:bounds.index(x)+1])
N=steps*batch;coverage=[]
for upper in [.002,.005,.01,.02,.05,.1]:
    coverage.append({'side':'start','left':.001,'right':upper,'observed_count':less(upper)-less(.001)})
    coverage.append({'side':'end','left':1-upper,'right':.999,'observed_count':less(.999)-less(1-upper)})
result={'steps':steps,'batch_size':batch,'total_pairs':N,'seed':c['seed'],'min_time':float(times.min()),'max_time':float(times.max()),
        'generator_end_state_matches_checkpoint':matched,'coverage':coverage,'seconds':time.monotonic()-started,
        'rng_time_state_sha256':hashlib.sha256(rng.state_dict()['time'].cpu().numpy().tobytes()).hexdigest(),
        'source':'Exact sample_times calls with original batch shape and seed, same PyTorch/CUDA RNG, independently replayed; not measured during training.'}
# Every final run should have consumed the same matched time stream.
matching=[]
for path in list(root.glob('main-D*/last.pt'))+list(root.glob('capacity-D*/last.pt')):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    assert torch.equal(saved['rng']['time'].cpu(),state['rng']['time'].cpu()),str(path)
    matching.append(path.parent.name)
result['matching_final_runs']=matching
write_json(out/'time-stream-replay.json',result);print(json.dumps(result,indent=2),flush=True)
