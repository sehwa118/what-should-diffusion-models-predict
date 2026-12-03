"""Terminal-independent W&B metrics; scientific checkpoints stay local."""
import json
import math
from pathlib import Path
import uuid


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False))
    temporary.replace(path)


def metrics_for_record(record, learning_rate, session):
    metrics = {'train/step': record['step'], 'train/coordinate_mse': record['coordinate_mse'],
               'train/vector_mse': record['vector_mse'], 'train/learning_rate': learning_rate,
               'logging/session': session}
    if 'validation' in record:
        val = record['validation']
        metrics.update({'validation/step': record['step'],
                        'validation/coordinate_mse': val['coordinate_mse'], 'validation/vector_mse': val['vector_mse']})
        for index, row in enumerate(val['bins']):
            for key, value in row.items():
                if value is not None:
                    metrics[f'validation_bins/bin_{index:02d}/{key}'] = value
    # N/A (e.g. D=2 perpendicular MSE) is omitted, not plotted as zero.
    return {k: v for k, v in metrics.items() if not isinstance(v, float) or math.isfinite(v)}


class WandbTracker:
    def __init__(self, config, out, environment, parameters, *, resume=False, checkpoint_step=0):
        self.out = Path(out)
        options = config['logging']['wandb']
        self.mode = options['mode']
        self.run = None
        self.session = 0
        self.path = self.out/'wandb.json'
        if self.mode == 'disabled':
            return
        import wandb
        if self.mode == 'online':
            # Never prompt for a secret inside a batch job, nor silently fall back offline.
            if not wandb.login(host=options['base_url'], prompt=False, timeout=15):
                raise RuntimeError('W&B authentication required: run .venv/bin/wandb login --host '+options['base_url'])
        previous = json.loads(self.path.read_text()) if self.path.exists() else None
        if previous and not resume:
            raise FileExistsError(f'{self.path} exists; select a fresh output directory')
        if previous:
            for key in ('entity','project','base_url','mode'):
                if previous[key] != options[key]:
                    raise ValueError(f'W&B {key} must match the saved run when resuming')
            self.session = previous['session']+1
        # Online sessions append to one remote run. Offline sessions have separate
        # syncable segments because the SDK cannot resume an offline history.
        run_id = previous['id'] if previous and self.mode == 'online' else uuid.uuid4().hex[:12]
        name = config.get('run_id', self.out.name)
        distribution = config['time'].get('distribution', 'logit_normal')
        cohort_prefix = 'uniform-' if distribution == 'uniform' else ''
        group = f"{cohort_prefix}{config['phase']}-D{config['dimension']}-w{config['width']}-s{config['seed']}"
        self.run = wandb.init(
            entity=options['entity'], project=options['project'], mode=self.mode,
            id=run_id, name=name, group=group, job_type=config['phase'],
            tags=[config['phase'], config['target'], f"D{config['dimension']}",f"width{config['width']}",f"seed{config['seed']}",f'time:{distribution}'],
            dir=str(self.out.resolve()), config={'experiment':config,'provenance':environment,'parameters':parameters},
            resume='must' if previous and self.mode == 'online' else 'never',
            save_code=False,
            settings=wandb.Settings(base_url=options['base_url'], console='off', disable_git=True,
                                    init_timeout=30, finish_timeout=30, x_disable_stats=self.mode != 'online'))
        self.run.define_metric('train/step')
        self.run.define_metric('train/*', step_metric='train/step')
        self.run.define_metric('validation/step')
        self.run.define_metric('validation/*', step_metric='validation/step')
        self.run.define_metric('validation_bins/*', step_metric='validation/step')
        self.run.summary.update({'phase':config['phase'], 'logging/session':self.session, 'time_distribution':distribution,
                                 'resume/checkpoint_step':checkpoint_step,
                                 'resume/history_policy':'Append sessions; train/step may repeat after checkpoint rollback. Local history is authoritative.'})
        self.info = {'id':self.run.id, 'name':name, 'url':self.run.url if self.mode=='online' else None,
                     'project':options['project'], 'entity':options['entity'], 'base_url':options['base_url'],
                     'mode':self.mode, 'session':self.session,
                     'segments':(previous.get('segments',[]) if previous else [])+[{'id':self.run.id,'session':self.session,'checkpoint_step':checkpoint_step}]}
        write_json(self.path, self.info)

    def log(self, record, learning_rate, elapsed, steps_per_second):
        if self.run is None:
            return
        metrics = metrics_for_record(record, learning_rate, self.session)
        metrics.update({'runtime/elapsed_seconds':elapsed,'runtime/steps_per_second':steps_per_second})
        # Use a custom training-step axis. W&B's own event counter stays monotonic
        # across checkpoint rollbacks; repeated optimization steps remain visible.
        self.run.log(metrics)
        with (self.out/'wandb-events.jsonl').open('a') as journal:
            journal.write(json.dumps(metrics,allow_nan=False)+'\n')

    def checkpoint(self, step):
        if self.run is not None:
            self.run.summary['checkpoint/step'] = step

    def finish(self, status):
        if self.run is not None:
            self.run.summary.update({'status':status['state'],'last_train_step':status['step']})
            self.run.finish(exit_code=1 if status['state']=='failed' else 0)
