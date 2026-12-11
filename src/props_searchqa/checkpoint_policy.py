"""Retain two recent periodic saves plus independently protected best/final saves."""
import json
import math
import os
import shutil
from pathlib import Path


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    os.replace(temporary, path)


def pointer(root, name, step):
    target = root / f'global_step_{step}'
    if not (target / 'checkpoint_complete.json').is_file():
        raise RuntimeError('Refusing pointer to an incomplete checkpoint')
    link = root / (name + '.tmp')
    if link.is_symlink():
        link.unlink()
    link.symlink_to(target.name, target_is_directory=True)
    try:
        os.replace(link, root / name)
    except FileExistsError:
        destination = root / name
        if not destination.is_symlink():
            raise
        destination.unlink()
        os.replace(link, destination)


def save_managed(trainer, save, metrics=None, regular=False, final=False):
    root = Path(trainer.config.trainer.default_local_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / 'checkpoint_retention.json'
    state = json.loads(manifest.read_text()) if manifest.exists() else {'checkpoints': {}, 'best': None, 'final': None}
    score = None if metrics is None else metrics.get('val/success_rate')
    score = float(score) if score is not None else None
    if score is not None and not math.isfinite(score):
        raise ValueError('Non-finite fixed-panel success rate')
    improved = score is not None and (state['best'] is None or score > state['best']['success_rate'])
    if not (regular or final or improved):
        return
    step = int(trainer.global_steps)
    folder = root / f'global_step_{step}'
    # Workers must finish all model/optimizer shards, then driver data.pt, before
    # marking the save complete or deleting any previous complete checkpoint.
    save()
    if not (folder / 'actor').is_dir() or not (folder / 'data.pt').is_file():
        raise RuntimeError('Checkpoint save returned without actor/data.pt')
    atomic_json(folder / 'checkpoint_complete.json', {'global_step': step, 'regular': regular,
        'final': final, 'panel_success_rate': score})
    state['checkpoints'][str(step)] = {'regular': regular, 'panel_success_rate': score}
    if improved:
        state['best'] = {'step': step, 'success_rate': score}
    if final:
        state['final'] = step
    recent = sorted(int(k) for k,v in state['checkpoints'].items() if v['regular'])[-2:]
    keep = set(recent)
    if state['best'] is not None:
        keep.add(state['best']['step'])
        pointer(root, 'best', state['best']['step'])
    if state['final'] is not None:
        keep.add(state['final'])
        pointer(root, 'final', state['final'])
    obsolete = set(map(int, state['checkpoints'])) - keep
    state['checkpoints'] = {k:v for k,v in state['checkpoints'].items() if int(k) in keep}
    state['recent_regular_steps'] = recent
    atomic_json(manifest, state)
    for old in sorted(obsolete):
        path = root / f'global_step_{old}'
        # Only remove completed checkpoints owned by this retention manifest.
        if path.is_symlink():
            raise RuntimeError('Refusing to prune a symlink checkpoint')
        if (path / 'checkpoint_complete.json').is_file():
            shutil.rmtree(path)
