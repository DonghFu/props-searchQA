"""Sparse distribution transport reusing SDAR's actor forward and FSDP RPC."""

import math

import torch
from torch.utils.checkpoint import checkpoint

from es_opd.core import alpha_beta_divergence, project_topk_tail


def validate_actor(actor):
    if actor.use_fused_kernels or actor.use_ulysses_sp:
        raise ValueError("ES-OPD requires non-fused logits and Ulysses SP=1")


def distribution_from_logits(logits, micro_batch, topk, indices=None, watch_token_ids=(), student_topk=False):
    """Map predictor positions to response positions (including left-padding).

    On update passes only active routes need the distribution projection; the
    shared LM forward still serves GRPO on every valid response token.
    """
    bsz, seqlen = micro_batch["input_ids"].shape
    rlen = micro_batch["responses"].shape[-1]
    if "multi_modal_inputs" in micro_batch or micro_batch["position_ids"].dim() != 2:
        raise ValueError("ES-OPD currently supports text-only causal LMs")
    if indices is None:
        # The padded actor supplies response-predictor logits [B,R,V].
        b, r = torch.meshgrid(torch.arange(bsz, device=logits.device),
                              torch.arange(rlen, device=logits.device), indexing="ij")
        b, r = b.flatten(), r.flatten()
        flat_logits = logits.reshape(-1, logits.shape[-1])
    else:
        b = indices.long() // seqlen
        r = indices.long() % seqlen - (seqlen - rlen - 1)
        eligible = (r >= 0) & (r < rlen)
        b, r, flat_logits = b[eligible], r[eligible], logits[eligible]
    valid = micro_batch["attention_mask"][b, seqlen - rlen + r].bool()
    if "es_weights" in micro_batch:
        valid &= micro_batch["es_weights"][b, r] > 0
    b, r, flat_logits = b[valid], r[valid], flat_logits[valid]
    k = min(int(topk), logits.shape[-1] - 1)
    if "es_support" in micro_batch:
        support = micro_batch["es_support"][b, r].long()
        k = support.shape[-1]
    else:
        support = torch.topk(flat_logits.detach(), k, dim=-1).indices
    pieces = []
    for start in range(0, len(flat_logits), 128):
        x, ids = flat_logits[start:start + 128], support[start:start + 128]
        if torch.is_grad_enabled() and x.requires_grad:
            pieces.append(checkpoint(project_topk_tail, x, ids, use_reentrant=False))
        else:
            pieces.append(project_topk_tail(x, ids))
    out = torch.full((bsz, rlen, k + 1), -math.log(k + 1), dtype=torch.float32, device=logits.device)
    # Connect the all-skipped branch to the actor graph, with exactly zero grad.
    out = out + logits.reshape(-1)[0].float() * 0
    ids_out = torch.zeros((bsz, rlen, k), dtype=torch.long, device=logits.device)
    if pieces:
        out[b, r] = torch.cat(pieces)
        ids_out[b, r] = support
    result = {"es_logp": out, "es_support": ids_out}
    if student_topk:
        # Independent student support: es_support remains the TEACHER support
        # used by the original loss. This extra tensor is diagnostic/routing only.
        own = torch.zeros((bsz, rlen, k), dtype=torch.long, device=logits.device)
        if len(flat_logits):
            own[b, r] = flat_logits.detach().topk(k, dim=-1).indices
        result["es_student_support"] = own
    if watch_token_ids:
        # Diagnostic only, independent of teacher top-K membership. Never add
        # watched IDs to the loss support or retain their gradient graph.
        watch = torch.as_tensor(watch_token_ids, device=logits.device, dtype=torch.long)
        if bool(((watch < 0) | (watch >= logits.shape[-1])).any()):
            raise ValueError("Invalid diagnostic token ID")
        values = torch.zeros((bsz, rlen, len(watch)), device=logits.device, dtype=torch.float32)
        with torch.no_grad():
            for start in range(0, len(flat_logits), 128):
                x = flat_logits[start:start + 128].detach().float()
                values[b[start:start + 128], r[start:start + 128]] = (
                    x.index_select(-1, watch) - x.logsumexp(-1, keepdim=True)).exp()
        result["es_watch_prob"] = values
    return result


def compute_distribution(actor, data):
    from verl import DataProto

    validate_actor(actor)
    actor.actor_module.eval()
    cfg = data.meta_info["es_distribution"]
    keys = ["responses", "input_ids", "attention_mask", "position_ids"]
    if "es_support" in data.batch:
        keys.append("es_support")
    weighted_only = cfg.get("weighted_targets_only", False)
    outputs = ["es_logp", "es_support", "es_sample_logp"]
    if weighted_only:
        keys.append("es_weights")
    else:
        outputs.append("es_entropy")
    buckets = {k: [] for k in outputs}
    if cfg.get("watch_token_ids"):
        buckets["es_watch_prob"] = []
    if cfg.get("student_topk"):
        buckets["es_student_support"] = []
    for micro in data.select(batch_keys=keys).batch.split(int(cfg.get("micro_batch_size", 1))):
        with torch.no_grad():
            ent, lp, dist = actor._forward_micro_batch(micro, data.meta_info["temperature"],
                                                      calculate_entropy=not weighted_only, distribution_config=cfg)
        dist.update(es_sample_logp=lp, es_entropy=ent)
        for key in buckets:
            buckets[key].append(dist[key])
    return DataProto.from_dict(tensors={k: torch.cat(v) for k, v in buckets.items()})


def distillation_sum(student_logp, data, kind):
    loss = alpha_beta_divergence(student_logp, data["es_teacher_logp"], data["es_alpha"], kind)
    weights = data["es_weights"].detach()
    weighted = loss * weights
    if not torch.isfinite(weighted).all():
        raise FloatingPointError("Non-finite ES-OPD loss; refusing actor update")
    stats = {f"es_opd/update_q{i}_loss_sum": float(weighted.detach()[data["es_zone"] == i].sum()) for i in range(1, 5)}
    return weighted.sum(), stats
