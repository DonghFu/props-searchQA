"""Outcome-based AgentOPSD priors, independent of environment reward scale."""


def group_success_priors(index, traj_index, success, eps=1e-4):
    """Deduplicate turns/padding, then return each prompt's S/G per input row."""
    if not (len(index) == len(traj_index) == len(success)) or not len(index):
        raise ValueError("Group IDs, trajectory IDs and outcomes must be nonempty and aligned")
    if not 0 < eps < .5:
        raise ValueError("Require 0 < eps < .5")
    outcomes, groups = {}, {}
    for uid, traj, won in zip(index, traj_index, success):
        if uid is None or traj is None or won not in (False, True, 0, 1):
            raise ValueError("Require group/trajectory identity and boolean episode success")
        pair, value = (uid, traj), bool(won)
        if pair in outcomes:
            if outcomes[pair] != value:
                raise ValueError("A trajectory has conflicting episode outcomes")
            continue
        outcomes[pair] = value
        groups.setdefault(uid, []).append(value)
    rates = {uid: max(eps, min(1 - eps, sum(values) / len(values))) for uid, values in groups.items()}
    return [rates[uid] for uid in index]
