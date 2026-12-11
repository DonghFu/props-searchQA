"""Episode/task weighted AppWorld TGC and complete-scenario SGC, no reward proxy."""

from collections import defaultdict


def appworld_episode_metrics(
    traj_uids, task_ids, outcomes, expected_ids, full_split_ids
):
    if not (len(traj_uids) == len(task_ids) == len(outcomes)) or not len(task_ids):
        raise ValueError("AppWorld evaluation columns differ")
    episodes = {}
    for uid, task, won in zip(traj_uids, task_ids, outcomes):
        if won not in (True, False, 0, 1):
            raise ValueError("AppWorld outcome must be boolean")
        item = (str(task), bool(won))
        uid = str(uid)
        if uid in episodes and episodes[uid] != item:
            raise ValueError("Inconsistent AppWorld episode outcome")
        episodes[uid] = item
    tasks = {task: won for task, won in episodes.values()}
    if len(tasks) != len(episodes):
        raise ValueError("AppWorld pass@1 requires one episode per task")
    if set(tasks) != set(expected_ids):
        raise ValueError("AppWorld evaluation coverage changed or last batch dropped")
    tgc = sum(tasks.values()) / len(tasks)
    result = {
        "val/appworld/tgc": tgc,
        "val/appworld/score": 100 * tgc,
        # Official Metric rounds the fractional average to four decimals,
        # then the percentage to one decimal. Preserve both raw and report
        # values; direct round(100*tgc,1) can differ at half-way boundaries.
        "val/appworld/tgc_official_percent": round(100 * round(tgc, 4), 1),
        "val/success_rate": tgc,
        "val/appworld/episode_count": len(tasks),
    }
    if set(tasks) == set(full_split_ids):
        groups = defaultdict(list)
        for task, won in tasks.items():
            groups[task.rsplit("_", 1)[0]].append(won)
        result["val/appworld/sgc"] = sum(all(v) for v in groups.values()) / len(groups)
        result["val/appworld/sgc_official_percent"] = round(
            100 * round(result["val/appworld/sgc"], 4), 1
        )
        result["val/appworld/scenario_count"] = len(groups)
    return result
