"""Outcome-conditioned route pilot; every gate is frozen before PPO epochs.

Soft boundaries reuse the original thresholds and selection_sharpness. No new
cluster centers, temperatures, learning rates, or loss coefficients are fitted.
"""
import random

import numpy as np
import torch
import torch.nn.functional as F

from es_opd.core import build_routes, divergences

ARMS = ("L", "B1", "B2", "B3", "B4", "P")
LABELS = dict(L="Original batch-normalized hard route", B1="Frozen-scale hard H/D",
              B2="Soft H/D", B3="Soft H/D/C", B4="Soft H/D/C/outcome", P="B4 with shuffled outcomes")


def fit_scales(entropy, discrepancy, mask):
    """Same min/98th-percentile estimator as masked_normalize, fitted once."""
    if not mask.bool().any():
        raise ValueError("Cannot calibrate on an empty training rollout")
    result = {}
    for key, value in (("h", entropy), ("d", discrepancy)):
        vals = value.detach().float()[mask.bool()]
        if not torch.isfinite(vals).all():
            raise FloatingPointError("Non-finite calibration statistic")
        result[key] = [float(vals.min()), float(torch.quantile(vals, .98))]
    return result


def frozen_normalize(value, mask, scale):
    low, high = scale
    if high - low <= 1e-8:
        return torch.zeros_like(value, dtype=torch.float32)
    return ((value.detach().float() - low) / (high - low)).clamp(0, 1).masked_fill(~mask.bool(), 0)


def episode_labels(meta, mask, seed, step):
    """Shuffle success labels between episodes WITHIN each task uid, never turns.

    Zero advantage is not used as a proxy for success. Padding and missing
    outcome labels are excluded/rejected, not silently cast to failure.
    """
    n = mask.shape[0]
    for key in ("es_episode_success", "uid", "traj_uid", "es_original_row"):
        if key not in meta or len(meta[key]) != n:
            raise ValueError(f"State routing requires real rollout metadata: {key}")
    labels = np.asarray(meta["es_episode_success"], dtype=object)
    if any(not isinstance(x, (bool, np.bool_)) for x in labels):
        raise ValueError("Unknown episode outcome must not be treated as failure")
    original = labels.astype(bool)
    shuffled = original.copy()
    groups = {}
    real = mask.any(-1).cpu().numpy()
    for i in sorted(np.flatnonzero(real), key=lambda j: int(meta["es_original_row"][j])):
        groups.setdefault(str(meta["uid"][i]), {}).setdefault(str(meta["traj_uid"][i]), []).append(i)
    rng = random.Random(int(seed) + int(step))
    episodes = changed = 0
    for trajectories in groups.values():
        rows = list(trajectories.values())
        values = []
        for ids in rows:
            if any(original[i] != original[ids[0]] for i in ids):
                raise ValueError("One episode has inconsistent outcome labels")
            values.append(original[ids[0]])
        donors = list(values)
        rng.shuffle(donors)
        for ids, value in zip(rows, donors):
            shuffled[ids] = value
            changed += int(value != original[ids[0]])
        episodes += len(rows)
    success = torch.as_tensor(original, device=mask.device)[:, None].expand_as(mask)
    placebo = torch.as_tensor(shuffled, device=mask.device)[:, None].expand_as(mask)
    return success, placebo, changed / max(episodes, 1)


def select_budget(log_score, mask, count, mass):
    """Same K as B1 on this rollout; stable ties preserve original row order.

    All soft scores are finite. Only FP32 underflow is floored; this is not an
    added minimum learning weight. Total mass is aligned for diagnostics (the
    existing weight_sum loss denominator already cancels uniform rescaling).
    """
    out = torch.zeros_like(log_score, dtype=torch.float32)
    if count == 0:
        return out
    ids = mask.reshape(-1).nonzero().flatten()
    order = torch.argsort(log_score.reshape(-1)[ids], descending=True, stable=True)[:count]
    selected = ids[order]
    values = log_score.reshape(-1)[selected]
    if not torch.isfinite(values).all():
        raise FloatingPointError("Invalid state-route selection scores")
    # log(tiny) avoids silently losing selected tokens through exp underflow.
    values = (values - values.max()).clamp_min(float(np.log(torch.finfo(torch.float32).tiny))).exp()
    out.reshape(-1)[selected] = values / values.sum() * mass
    return out.detach()


@torch.no_grad()
def state_routes(entropy, student, teacher, gap, log_c, mask, advantages, meta, cfg, scales, step, seed):
    """Compute all shadow routes on the SAME rollout, choose only the named arm.

    B4 trust=1 on successful episodes; on failures use the original sigmoid
    gap gate. This avoids assuming that a failed trajectory supplies a reliable
    teacher. It is a testable routing rule, not proof that the teacher is right.
    """
    valid = mask.bool()
    if any(x.shape != valid.shape for x in (entropy, gap, log_c, advantages)):
        raise ValueError("State features must align with response positions")
    if not torch.isfinite(log_c[valid]).all() or (log_c[valid] > 1e-5).any():
        raise ValueError("C must be exact teacher probability mass on student top-K")
    success, placebo, changed = episode_labels(meta, valid, seed, step)
    hard, alpha, zone, metrics = build_routes(entropy, student, teacher, gap, valid, cfg, scales=scales)
    legacy, _, legacy_zone, _ = build_routes(entropy, student, teacher, gap, valid, cfg)
    fkl = divergences(student, teacher)[0].clamp_min(0)
    h, d = frozen_normalize(entropy, valid, scales["h"]), frozen_normalize(fkl, valid, scales["d"])
    sharp = float(cfg["selection_sharpness"])
    hh = torch.sigmoid(sharp * (h - float(cfg["entropy_threshold"])))
    hd = torch.sigmoid(sharp * (d - float(cfg["divergence_threshold"])))
    # Soft versions of the ORIGINAL four-zone memberships and their weights.
    mixture = (hh * hd * float(cfg["q1_weight"]) + hh * (1-hd) * float(cfg["q2_weight"])
               + (1-hh) * hd * float(cfg["q3_weight"]))
    selection = torch.sigmoid(sharp * (h + d - h*d - float(cfg["selection_center"])))
    base_log = (mixture * selection).clamp_min(torch.finfo(torch.float32).tiny).log()
    fail_log_trust = F.logsigmoid(float(cfg["gap_beta"]) * gap)
    real_log_trust = torch.where(success, torch.zeros_like(gap), fail_log_trust)
    fake_log_trust = torch.where(placebo, torch.zeros_like(gap), fail_log_trust)
    budget, mass = int((hard > 0).sum()), hard.sum()
    routes = {"L": legacy, "B1": hard}
    for name, score in (("B2", base_log), ("B3", base_log + log_c),
                        ("B4", base_log + log_c + real_log_trust),
                        ("P", base_log + log_c + fake_log_trust)):
        routes[name] = select_budget(score, valid, budget, mass)
    weights = routes[cfg["state_pilot"]["arm"]]
    actual_zone = legacy_zone if cfg["state_pilot"]["arm"] == "L" else zone
    n = valid.sum().clamp_min(1)
    metrics.update({"es_state/budget_tokens": budget, "es_state/shuffled_episode_fraction": changed,
                    "es_state/compatibility_mean": float(log_c[valid].exp().mean()),
                    "es_state/failed_q4_token_ratio": float((valid & ~success & (zone == 4)).sum() / n),
                    "es_state/failed_zero_adv_token_ratio": float((valid & ~success & (advantages == 0)).sum() / n),
                    "es_opd/active_ratio": float((weights > 0).sum() / n),
                    "es_opd/weight_mean": float(weights.sum() / n)})
    for arm, w in routes.items():
        active = w > 0
        denom = active.sum().clamp_min(1)
        metrics[f"es_state/{arm}/active_tokens"] = int(active.sum())
        metrics[f"es_state/{arm}/ess"] = float(w.sum().square() / w.square().sum().clamp_min(1e-30))
        metrics[f"es_state/{arm}/failed_selected_ratio"] = float((active & ~success).sum() / denom)
        metrics[f"es_state/{arm}/negative_gap_selected_ratio"] = float((active & (gap < 0)).sum() / denom)
    for i in range(1, 5):
        z = actual_zone == i
        metrics[f"es_opd/q{i}_ratio"] = float(z.sum() / n)
        metrics[f"es_opd/q{i}_weight"] = float(weights[z].sum() / z.sum().clamp_min(1))
        metrics[f"es_opd/q{i}_negative_gap_ratio"] = float(((gap < 0) & z).sum() / z.sum().clamp_min(1))
        for outcome, flag in (("success", success), ("failure", ~success)):
            region = valid & z & flag
            metrics[f"es_state/q{i}_{outcome}_tokens"] = int(region.sum())
    features = dict(h=entropy, h_norm=h, d=fkl, d_norm=d, c=log_c.exp(), gap=gap,
                    advantage=advantages, success=success, zone=actual_zone, weight=weights)
    return weights, alpha, actual_zone, metrics, features
