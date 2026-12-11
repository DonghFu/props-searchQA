"""Episode-weighted ScienceWorld metrics, kept separate from legacy benchmarks."""

import numpy as np

from agent_system.scienceworld_protocol import CATEGORY_LABELS, EVAL_CATEGORIES, TRAIN_CATEGORIES


def scienceworld_feedback_panel(config):
    """Only the explicitly opt-in feedback audit/pilot uses training categories.

    No dataset-name inference or permissive fallback: existing formal runs keep
    the strict fixed five-category evaluator by default.
    """
    feedback = ((config.algorithm.get('es_opd') or {}).get('feedback_pilot') or {})
    if not feedback:
        return 'official'
    if feedback.get('version') != 1 or feedback.get('mode') not in {'audit', 'train'}:
        raise ValueError('Unsupported ScienceWorld feedback evaluation mode')
    return 'training'


def _panel_categories(panel):
    if panel == 'official':
        return EVAL_CATEGORIES
    if panel == 'training':
        return TRAIN_CATEGORIES
    raise ValueError(f'Unknown ScienceWorld evaluation panel: {panel}')


def scienceworld_episode_metrics(traj_uids, scores, data_sources, *, panel='official'):
    """Select final active score per trajectory across all validation batches."""
    if not (len(traj_uids) == len(scores) == len(data_sources)) or not len(traj_uids):
        raise ValueError("ScienceWorld episode columns must be aligned and nonempty")
    _, reverse_indices = np.unique(np.asarray(traj_uids)[::-1], return_index=True)
    last_indices = len(traj_uids) - 1 - reverse_indices
    return scienceworld_metrics(np.asarray(scores)[last_indices], np.asarray(data_sources)[last_indices], panel=panel)


def scienceworld_metrics(scores, data_sources, *, panel='official'):
    scores = np.asarray(scores, dtype=np.float64)
    categories = np.asarray([str(source).removeprefix("scienceworld/") for source in data_sources])
    if scores.ndim != 1 or len(scores) != len(categories) or not len(scores):
        raise ValueError("ScienceWorld metrics require aligned, nonempty episode scores")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite ScienceWorld score")
    allowed = _panel_categories(panel)
    if set(categories) - set(allowed):
        raise ValueError(f"Unexpected ScienceWorld evaluation categories: {set(categories)}")
    metrics = {"val/success_rate": float(np.mean(scores >= 100.0))}
    if panel == 'training':
        metrics['val/scienceworld/training_panel'] = 1
    for category in (*allowed, "overall"):
        values = scores if category == "overall" else scores[categories == category]
        prefix = f"val/scienceworld/{category}"
        metrics[f"{prefix}/count"] = int(len(values))
        if not len(values):
            continue  # Smoke subsets need not contain every category.
        metrics[f"{prefix}/score"] = float(np.mean(values))
        metrics[f"{prefix}/success_rate"] = float(np.mean(values >= 100.0))
        metrics[f"{prefix}/positive_score_rate"] = float(np.mean(values > 0.0))
        metrics[f"{prefix}/test_score"] = float(np.mean(values) / 100.0)
    return metrics


def print_scienceworld_metrics(metrics, *, panel='official'):
    pieces = []
    for category in (*_panel_categories(panel), "overall"):
        prefix = f"val/scienceworld/{category}"
        if f"{prefix}/score" in metrics:
            label = CATEGORY_LABELS.get(category, "Overall" if category == 'overall' else category)
            pieces.append(f"{label}={metrics[prefix + '/score']:.4f} (n={metrics[prefix + '/count']})")
    heading = 'Training-side native score' if panel == 'training' else 'Final native score'
    print(f"[ScienceWorld] {heading}, episode-weighted: " + ", ".join(pieces))
    print("[ScienceWorld] success_rate means score>=100; positive_score_rate means score>0 (AgentGym Pass@1).")
