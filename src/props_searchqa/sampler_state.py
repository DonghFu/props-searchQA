"""Save task selection at episode boundaries, independently of incomplete future steps."""
import json
import os
from pathlib import Path
import numpy as np

def save_sampler(collector):
    step = collector.trainer.global_steps
    algo, keys, index, flag, cached = collector.task_rng.get_state()
    path = Path(os.environ['PROPS_IO_ATTEMPT'])/'sampler_states'/f'{step}.json'
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps([algo,keys.tolist(),index,flag,cached]))
    temp.replace(path)

def resume_sampler(collector, games, exclusions):
    checkpoint = int(os.environ['PROPS_CHECKPOINT_STEP'])
    if checkpoint == 0:
        return
    path = Path(os.environ['PROPS_IO_ATTEMPT'])/'sampler_states'/f'{checkpoint}.json'
    algo, keys, index, flag, cached = json.loads(path.read_text())
    collector.task_rng.set_state((algo, np.asarray(keys,dtype=np.uint32), index,flag,cached))
    print(f"Restored SearchQA task sampler from step {checkpoint}", flush=True)
