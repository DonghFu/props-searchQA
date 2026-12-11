"""Accumulate one outcome per trajectory, independently of rollout length/batches.

Pure Python: usable in audits without importing Torch, Ray or a model.
Legacy validator keys remain untouched; these have explicit episode-based names.
"""
from collections import Counter


class EpisodeValidationAccumulator:
    def __init__(self):
        self.episodes = {}

    def add(self, non_tensor_batch):
        required = ("traj_uid", "data_source", "es_episode_success")
        if any(k not in non_tensor_batch for k in required):
            raise ValueError("Episode metrics require traj_uid, data_source and per-episode success")
        columns = [non_tensor_batch[k] for k in required]
        if len({len(c) for c in columns}) != 1:
            raise ValueError("Episode validation column lengths differ")
        for uid, source, won in zip(*columns):
            if uid is None or source is None:
                raise ValueError("Episode identity and source must be present")
            if won not in (False, True, 0, 1):
                raise ValueError("Episode success must be boolean, not scaled reward")
            key, value = str(uid), (str(source), bool(won))
            if key in self.episodes and self.episodes[key] != value:
                raise ValueError(f"Conflicting data source/outcome for trajectory {key}")
            self.episodes[key] = value

    def metrics(self):
        counts = Counter(source for source, won in self.episodes.values())
        wins = Counter(source for source, won in self.episodes.values() if won)
        if not counts:
            return {}
        per_source = {source: wins[source] / count for source, count in counts.items()}
        result = {f"val/{source}/episode_success_rate": rate for source, rate in per_source.items()}
        result["val/episode_success_rate"] = sum(wins.values()) / sum(counts.values())
        result["val/episode_success_macro"] = sum(per_source.values()) / len(per_source)
        result["val/episode_count"] = sum(counts.values())
        return result
