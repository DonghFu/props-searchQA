"""Numerics independent of Ray/verl/CUDA. Teacher, gates and schedules are detached.

ABKD convention: q is teacher, p is student, alpha is the TEACHER exponent.
On beta=1-alpha: alpha=0 -> KL(p||q), alpha=1 -> KL(q||p).
Reference: ghwang-s/abkd, distillation_llm/distillm/losses.py (ICML 2025).
"""

import math
from dataclasses import asdict, dataclass

import torch


def project_topk_tail(logits, support):
    """Exact categorical coarsening on fixed IDs plus a single complement bucket.

    Compute tail with logsumexp, never 1-sum(head), which underflows in BF16.
    """
    if logits.shape[:-1] != support.shape[:-1]:
        raise ValueError("Support and logits have different position shapes")
    if not 0 < support.shape[-1] < logits.shape[-1]:
        raise ValueError("Require 0 < K < vocabulary size")
    x = logits.float() if logits.dtype != torch.float64 else logits
    head = x.gather(-1, support.long())
    tail = x.scatter(-1, support.long(), -torch.inf).logsumexp(-1, keepdim=True)
    return torch.log_softmax(torch.cat((head, tail), -1), -1)


def divergences(student_logp, teacher_logp):
    ql = teacher_logp.detach()
    pl = student_logp
    p, q = pl.exp(), ql.exp()
    fkl = (q * (ql - pl)).sum(-1)
    rkl = (p * (pl - ql)).sum(-1)
    ml = torch.logaddexp(pl, ql) - math.log(2)
    jsd = 0.5 * ((p * (pl - ml)).sum(-1) + (q * (ql - ml)).sum(-1))
    return fkl, rkl, jsd


def alpha_beta_divergence(student_logp, teacher_logp, alpha, kind="ab"):
    """ABKD on alpha+beta=1, with exact differentiable KL endpoints.

    This is an actual distribution loss, not the sampled log-prob gap.
    expm1 avoids catastrophic cancellation for nearby distributions.
    """
    fkl, rkl, jsd = divergences(student_logp, teacher_logp)
    if kind in {"fkl", "rkl", "jsd"}:
        return {"fkl": fkl, "rkl": rkl, "jsd": jsd}[kind]
    if kind != "ab":
        raise ValueError(f"Unsupported divergence: {kind}")
    a = torch.as_tensor(alpha, dtype=student_logp.dtype, device=student_logp.device).detach()
    if torch.any((a < 0) | (a > 1)):
        raise ValueError("alpha must lie in [0, 1]")
    interior = a.clamp(1e-4, 1 - 1e-4)
    log_overlap = torch.logsumexp(interior[..., None] * teacher_logp.detach()
                                  + (1 - interior[..., None]) * student_logp, -1)
    ab = -torch.expm1(log_overlap) / (interior * (1 - interior))
    # Keep the raw loss differentiable at exact equality. Do not clamp KL to 0.
    return torch.where(a <= 1e-4, rkl, torch.where(a >= 1 - 1e-4, fkl, ab))


def masked_normalize(x, mask, quantile=0.98):
    """Global rollout-batch normalization; padding never influences quantiles."""
    result = torch.zeros_like(x, dtype=torch.float32)
    vals = x.detach().float()[mask.bool()]
    if vals.numel() == 0:
        return result
    if not torch.isfinite(vals).all():
        raise FloatingPointError("Non-finite ES-OPD routing statistic")
    low, high = vals.min(), torch.quantile(vals, quantile)
    if high - low <= 1e-8:
        return result
    return ((x.detach().float() - low) / (high - low)).clamp(0, 1).masked_fill(~mask.bool(), 0)


def late_stage_progress(step, start, end):
    """Deterministic linear transition, zero through start and one from end."""
    if not 0 < start < end:
        raise ValueError("Require 0 < late_stage_start < late_stage_end")
    return max(0.0, min(1.0, (int(step) - start) / (end - start)))


@torch.no_grad()
def blend_route_with_uniform(route_weights, valid_mask, uniform_fraction):
    """Preserve the route-only objective at 0 and the uniform objective at 1.

    Normalize route weights over the complete rollout before mixing; otherwise
    an average raw weight near .03 would make even a tiny uniform share dominate.
    The actor still normalizes its actual weights per DP minibatch.
    """
    if not 0 <= uniform_fraction <= 1:
        raise ValueError("uniform_fraction must be in [0, 1]")
    valid = valid_mask.bool()
    uniform = valid.float()
    route = route_weights.detach().float().masked_fill(~valid, 0)
    mass = route.sum()
    if mass <= 0:
        route = uniform
    else:
        route = route * (uniform.sum() / mass)
    return ((1 - uniform_fraction) * route + uniform_fraction * uniform).detach()


@torch.no_grad()
def keep_successful_episodes(weights, valid_mask, episode_success):
    """Keep auxiliary teacher updates only on successful real trajectories.

    Failed trajectories still contribute to the unchanged GRPO policy loss.
    The validity mask also excludes copied rows added for distributed balance.
    """
    if weights.shape != valid_mask.shape or episode_success.ndim != 1 or episode_success.numel() != weights.shape[0]:
        raise ValueError("ES-OPD success gate shapes do not match the rollout")
    return weights.detach().masked_fill(~valid_mask.bool() | ~episode_success.bool()[:, None], 0)


@dataclass
class EntropySchedule:
    ema: float | None = None
    step: int = 0
    coefficient: float = 0.0

    def update(self, entropy, step, cfg):
        entropy = float(entropy)
        if not math.isfinite(entropy) or entropy < 0:
            raise ValueError("Entropy must be finite and nonnegative")
        if step <= self.step:
            raise ValueError("Entropy schedule must advance exactly once per rollout iteration")
        decay = float(cfg.get("ema_decay", 0.9))
        scale = float(cfg.get("delta_scale", 0.02))
        base = float(cfg.get("coef", 0.01))
        if not 0 <= decay < 1 or scale <= 0 or base < 0:
            raise ValueError("Invalid entropy schedule configuration")
        first = self.ema is None
        new = entropy if first else decay * self.ema + (1 - decay) * entropy
        delta = 0.0 if first else new - self.ema
        mode = cfg.get("schedule", "entropy")
        if mode not in {"entropy", "fixed"}:
            raise ValueError(f"Unknown schedule: {mode}")
        gate = 1.0 if mode == "fixed" else 1 / (1 + math.exp(max(-30, min(30, delta / scale))))
        warmup = cfg.get("aux_warmup_steps", 0)
        ramp = cfg.get("aux_ramp_steps", 0)
        if any(type(x) is not int or x < 0 for x in (warmup, ramp)):
            raise ValueError("Auxiliary warmup/ramp must be nonnegative integer steps")
        time_gate = 0.0 if step <= warmup else (min(1.0, (step - warmup) / ramp) if ramp else 1.0)
        self.ema, self.step, self.coefficient = new, int(step), base * gate * time_gate
        return {"es_opd/entropy": entropy, "es_opd/entropy_ema": new,
                "es_opd/entropy_delta": delta, "es_opd/schedule_gate": gate,
                "es_opd/aux_time_gate": time_gate,
                "es_opd/coef": self.coefficient}

    def state_dict(self):
        return asdict(self)


@torch.no_grad()
def build_routes(entropy, student_logp, teacher_logp, sampled_gap, mask, cfg, teacher_entropy=None, scales=None):
    """Four zones on student entropy x NONNEGATIVE categorical divergence.

    Gap is a separate signed trust signal. All statistics are frozen before PPO
    epochs, on the complete real rollout batch, independent of GPU sharding.
    """
    valid = mask.bool()
    fkl, rkl, jsd = divergences(student_logp, teacher_logp)
    discrepancy = {"fkl": fkl, "rkl": rkl, "jsd": jsd}[cfg.get("routing_divergence", "fkl")].clamp_min(0)
    if scales is None:
        h = masked_normalize(entropy, valid)
        d = masked_normalize(discrepancy, valid)
    else:
        from es_opd.state_router import frozen_normalize
        h = frozen_normalize(entropy, valid, scales["h"])
        d = frozen_normalize(discrepancy, valid, scales["d"])
    granularity = cfg.get("granularity", "token")
    if granularity == "turn":
        n = valid.sum(-1, keepdim=True).clamp_min(1)
        h = ((h * valid).sum(-1, keepdim=True) / n).expand_as(h)
        d = ((d * valid).sum(-1, keepdim=True) / n).expand_as(d)
    elif granularity != "token":
        raise ValueError("granularity must be token or turn")
    hh = h > float(cfg.get("entropy_threshold", 0.5))
    hd = (d > float(cfg.get("divergence_threshold", 0.5))) & (discrepancy > float(cfg.get("divergence_floor", 1e-6)))
    q1, q2, q3, q4 = valid & hh & hd, valid & hh & ~hd, valid & ~hh & hd, valid & ~hh & ~hd
    zone = torch.zeros_like(entropy, dtype=torch.int8)
    for i, z in enumerate((q1, q2, q3, q4), 1):
        zone[z] = i
    soft_or = h + d - h * d
    if not cfg.get("use_divergence_axis", True):
        soft_or = h
        # Without the divergence axis, low-H Q3 is deliberately no longer recovered.
        q1, q2, q3, q4 = valid & hh, valid & ~hh, torch.zeros_like(valid), torch.zeros_like(valid)
    trust = torch.sigmoid(float(cfg.get("gap_beta", 5.0)) * sampled_gap)
    if not cfg.get("use_gap_gate", True):
        trust = torch.ones_like(h)
    selection = torch.sigmoid(float(cfg.get("selection_sharpness", 5.0)) *
                              (soft_or - float(cfg.get("selection_center", 0.5))))
    # Centered sigmoid implements the stated semantics, unlike sigmoid(-a*h).
    intensity = torch.sigmoid(float(cfg.get("intensity_sharpness", 5.0)) *
                              (float(cfg.get("intensity_center", 0.5)) - h))
    if not cfg.get("use_intensity", True):
        intensity = torch.ones_like(h)
    zone_weight = q1.float() * float(cfg.get("q1_weight", 0.5))
    zone_weight += q2.float() * float(cfg.get("q2_weight", 0.0))
    zone_weight += q3.float() * float(cfg.get("q3_weight", 1.0))
    # Q4 has exactly zero weight, not sigmoid(0)=0.5.
    weights = trust * selection * intensity * zone_weight
    if cfg.get("routing", "quadrant") == "uniform":
        weights = valid.float()
    elif cfg.get("routing", "quadrant") == "soft_or":
        weights = valid.float() * soft_or
    elif cfg.get("routing", "quadrant") != "quadrant":
        raise ValueError("Unknown routing mode")
    alpha_h = h
    if cfg.get("alpha_source", "student") == "teacher":
        if teacher_entropy is None:
            raise ValueError("Teacher entropy is required for alpha_source=teacher")
        alpha_h = masked_normalize(teacher_entropy, valid)
        if granularity == "turn":
            alpha_h = ((alpha_h * valid).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp_min(1)).expand_as(h)
    a = (float(cfg.get("alpha_base", 0.1)) + float(cfg.get("alpha_slope", 0.8)) * alpha_h)
    a = a.clamp(float(cfg.get("alpha_min", 0.1)), float(cfg.get("alpha_max", 0.9)))
    if not cfg.get("adaptive_alpha", True):
        a = torch.full_like(a, float(cfg.get("fixed_alpha", 0.5)))
    if not torch.isfinite(weights).all() or not torch.isfinite(a).all():
        raise FloatingPointError("Invalid routing weights or alpha")
    denom = valid.sum().clamp_min(1)
    mean = lambda x: float((x * valid).sum() / denom)
    metrics = {"es_opd/active_ratio": mean((weights > 0).float()),
               "es_opd/valid_tokens": int(valid.sum()),
               "es_opd/valid_responses": int(valid.any(-1).sum()),
               "es_opd/weight_mean": mean(weights), "es_opd/alpha_mean": mean(a),
               "es_opd/fkl_before": mean(fkl), "es_opd/rkl_before": mean(rkl),
               "es_opd/jsd_before": mean(jsd), "es_opd/negative_gap_ratio": mean((sampled_gap < 0).float()),
               "es_opd/teacher_tail_mass": mean(teacher_logp[..., -1].exp()),
               "es_opd/student_tail_mass": mean(student_logp[..., -1].exp())}
    for i in range(1, 5):
        z = zone == i
        zn = z.sum().clamp_min(1)
        metrics[f"es_opd/q{i}_ratio"] = mean(z.float())
        metrics[f"es_opd/q{i}_negative_gap_ratio"] = float(((sampled_gap < 0) & z).sum() / zn)
        metrics[f"es_opd/q{i}_weight"] = float((weights * z).sum() / zn)
    return weights.detach(), a.detach(), zone, metrics
