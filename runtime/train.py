from pathlib import Path
import os
import tempfile
from omegaconf import OmegaConf

root=Path(os.environ['SEARCHQA_RUN'])
step=int(os.environ['SEARCHQA_RESUME_STEP'])
kind=os.environ.get('SEARCHQA_JOB','train')
cfg=OmegaConf.load(root/'resolved.yaml')
os.environ['PROPS_IO_ATTEMPT']=str(root/'recovery')
os.environ['PROPS_CHECKPOINT_STEP']=str(step)
cfg.trainer.resume_mode='resume_path' if step else 'disable'
cfg.trainer.resume_from_path=str(root/'checkpoints'/f'global_step_{step}') if step else None
cfg.trainer.val_before_train=(kind=='full' or (step==0 and bool(cfg.trainer.val_before_train)))
cfg.trainer.val_only=(kind=='full')
cfg.trainer.searchqa_eval_kind='full' if kind=='full' else 'panel'
if kind=='full':
    cfg.data.val_files=str(Path(os.environ['SEARCHQA_DATA_DIR']) / 'test.parquet')
    # The full test must cover every original ID. Truncation still follows the baseline.
    # The SearchQA runner disables prompt filtering on the validation dataset only.
cfg.ray_init._temp_dir=tempfile.mkdtemp(prefix='searchqa-ray-')
cfg.ray_init.include_dashboard=False
cfg.ray_init.runtime_env={
    'env_vars':{name:os.environ[name] for name in ('SEARCHQA_RUN','SEARCHQA_METRICS_FILE','PROPS_SHARED_READ_RETRY','PROPS_SHARED_READ_ROOTS','PYTHONPATH','PROPS_IO_ATTEMPT','PROPS_CHECKPOINT_STEP')}
}
attempt=Path(os.environ['SEARCHQA_ATTEMPT'])
OmegaConf.save(cfg,attempt/'resolved.yaml',resolve=True)
print(f'SearchQA {kind} from checkpoint {step}, next step {step+1} for train',flush=True)
import ray
from verl.trainer.main_sdar import run_sdar
try:
    run_sdar(cfg)
finally:
    ray.shutdown()
