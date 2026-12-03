"""Fixed-protocol final evaluation; one process per GPU, separate output per model."""
import hashlib,json,os,sys,time
from pathlib import Path
import torch
from tqdm import tqdm
from src.train import load_run, metadata
from src.evaluate import evaluate,binned_validation,sliced_wasserstein,seeded_generator
from scripts.export_web import write_json,checkpoint_hash

torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
root=Path('artifacts/experiments-20261127');out=root/'final-evaluation';protocol=json.loads((out/'protocol.json').read_text())
protocol_sha=hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest()
for run_name in sys.argv[1:]:
    run=root/run_name;checkpoint=run/'last.pt';destination=out/'results'/f'{run_name}.evaluation.json'
    if destination.exists():
        existing=json.loads(destination.read_text())
        if existing['provenance']['protocol_sha256']!=protocol_sha or existing['provenance']['checkpoint_sha256']!=checkpoint_hash(checkpoint):raise RuntimeError('Existing evaluation provenance mismatch')
        print('Already evaluated:',run_name,flush=True);continue
    started=time.monotonic();status_path=out/'status'/f'{run_name}.json'
    write_json(status_path,{'state':'running','run_id':run_name,'sample_count':protocol['sample_count']})
    try:
        config,model,spiral,P=load_run(checkpoint,'cuda:0')
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if saved['step']!=50000:raise ValueError('Final evaluation requires the agreed final checkpoint')
        provenance={'checkpoint_sha256':checkpoint_hash(checkpoint),'checkpoint_step':saved['step'],
                    'training_environment':saved['environment'],'config':config,'parameters':saved['parameters'],
                    'training_elapsed_seconds':saved['elapsed_seconds'],'projection_sha256':hashlib.sha256(P.cpu().numpy().tobytes()).hexdigest(),
                    'protocol_sha256':protocol_sha,'protocol':protocol,'evaluation_environment':metadata(),
                    'evaluation_worker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        del saved
        torch.cuda.reset_peak_memory_stats()
        with tqdm(total=1,desc=run_name+' test',unit='model') as progress:
            metrics,web=evaluate(config,model,spiral,P,sample_count=protocol['sample_count'],steps=protocol['steps'],split='test',
                                 batch_size=protocol['batch_size'],web_samples=protocol['web_samples'],method='heun',curve_nodes=protocol['curve_nodes'])
            progress.update(1)
        # Independent clean-reference comparison estimates empirical sampling error, not training-seed variability.
        reference_a=spiral.sample(protocol['sample_count'],seeded_generator(51000+config['seed'],P.device),device=P.device) @ P.T
        reference_b=spiral.sample(protocol['sample_count'],seeded_generator(51003+config['seed'],P.device),device=P.device) @ P.T
        metrics['clean_reference_swd_sampling_baseline']=sliced_wasserstein(reference_a@P,reference_b@P)
        web['metrics']['clean_reference_swd_sampling_baseline']=metrics['clean_reference_swd_sampling_baseline']
        bins=binned_validation(config,model,spiral,P,count_per_bin=512,bins=10)
        # Keep actual solver states at a bounded 101 timestamps; the solver still uses 800 steps.
        indices=list(range(0,protocol['steps']+1,protocol['frame_stride']))
        if indices[-1]!=protocol['steps']:indices.append(protocol['steps'])
        for key in ('times','frames','off_subspace_rms'):web[key]=[web[key][i] for i in indices]
        for key in ('frame_finite_sample_count','frame_nonfinite_fraction'):web['metadata'][key]=[web['metadata'][key][i] for i in indices]
        web['metadata'].update({'checkpoint_sha256':provenance['checkpoint_sha256'],'checkpoint_step':50000,
                                'protocol_sha256':protocol_sha,'initial_conditions_seed':51001+config['seed'],
                                'reference_data_seed':51000+config['seed'],'batch_size':protocol['batch_size'],
                                'frame_policy':'Actual solver times selected at a fixed stride; no interpolated model evaluations.',
                                'frame_stride':protocol['frame_stride']})
        result={'schema_version':1,'run_id':run_name,'D':config['dimension'],'width':config['width'],'target':config['target'],'seed':config['seed'],
                'metrics':metrics,'validation_time_bins':bins,'provenance':provenance,
                'evaluation_seconds':time.monotonic()-started,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated()}
        write_json(out/'web'/f'{run_name}.json',web)
        write_json(destination,result)
        write_json(status_path,{'state':'complete','run_id':run_name,'sample_count':protocol['sample_count'],'seconds':result['evaluation_seconds']})
        print('FINAL_RESULT',run_name,json.dumps(metrics,allow_nan=False),flush=True)
    except BaseException as exc:
        write_json(status_path,{'state':'failed','run_id':run_name,'error':repr(exc)});raise
