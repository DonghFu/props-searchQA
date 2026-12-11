"""Experimental numerical reference for H-D-F supervision allocation.

Pure numerical building blocks. The opt-in feedback_runtime pilot uses these;
the default baseline recipes and environment rewards remain unchanged.
F is a matched-observation replay effect, NOT a causal utility or calibrated
success probability. Sources and the integration contract are documented in
analysis/esopd_feedback_design_20261026/report.md.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Sequence
import torch


def _check_mask(values, mask):
    if values.shape != mask.shape:
        raise ValueError('Values and token mask must have identical shapes')
    if values.ndim != 2:
        raise ValueError('Expected [turn, token] tensors')
    valid=mask.bool()
    if not torch.isfinite(values.detach()[valid]).all():
        raise FloatingPointError('Non-finite value on a selected token')
    return valid


@torch.no_grad()
def action_mean_entropy(entropy, action_mask):
    """Mean full-vocabulary token entropy supplied by the actor, in nats.

    Callers must select actual action tokens, not a response's entire reasoning.
    A row without action tokens remains unknown; its zero is only a storage fill.
    """
    valid=_check_mask(entropy,action_mask)
    n=valid.sum(-1)
    value=torch.where(valid,entropy.detach(),0).sum(-1)/n.clamp_min(1)
    return value,n>0


@torch.no_grad()
def matched_observation_feedback(full_logp, null_logp, action_mask, observation_known, scale):
    """Full vs matched null replay support on THE SAME sampled action tokens.

    Token averaging intentionally differs from a full-action log Bayes factor.
    Unknown is always returned separately; it must not be plotted as F=0.
    """
    if not math.isfinite(float(scale)) or scale<=0:
        raise ValueError('scale must be a positive frozen training calibration')
    valid=_check_mask(full_logp,action_mask)
    _check_mask(null_logp,action_mask)
    if observation_known.shape != full_logp.shape[:1]:
        raise ValueError('observation_known must contain one flag per turn')
    n=valid.sum(-1)
    known=observation_known.bool() & (n>0)
    raw=torch.where(valid,full_logp.detach()-null_logp.detach(),0).sum(-1)/n.clamp_min(1)
    raw=torch.where(known,raw,torch.zeros_like(raw))
    return dict(raw=raw, f=torch.tanh(raw/scale), known=known,
                evidence_tokens=n, calibrated_scale=float(scale))


@torch.no_grad()
def relative_soar_weights(action_entropy, episode_ids:Sequence[str], known):
    """Paper Eq.9/10 weight WITHOUT lambda. Population std, safe for one turn.

    This is the paper-mean reference, not the released top-logprob sum.
    It is a baseline to compare against F, not a mandatory gate in the new method.
    """
    if action_entropy.ndim!=1 or known.shape!=action_entropy.shape or len(episode_ids)!=len(action_entropy):
        raise ValueError('One entropy, episode ID and known flag per turn required')
    if not torch.isfinite(action_entropy[known.bool()]).all():
        raise FloatingPointError('Non-finite action entropy')
    result=torch.zeros_like(action_entropy)
    for uid in dict.fromkeys(episode_ids):
        ids=[i for i,u in enumerate(episode_ids) if u==uid and bool(known[i])]
        if not ids:continue
        x=action_entropy[ids].detach()
        result[ids]=torch.sigmoid(-(x-x.mean())/(x.std(unbiased=False)+1e-6))
    return result


@torch.no_grad()
def observation_belief_revision(raw_evidence, known, *, scale, gamma=1., prior=.5):
    """Optional single-episode, already ordered, tempered belief diagnostic.

    Keep discounting drift separate: observation_revision = after - predicted,
    not after - previous. Zero new evidence must give zero observation revision.
    Unknown steps freeze this diagnostic; do not masquerade as zero evidence.
    No claim of exact Bayesian likelihoods or calibrated success probability.
    """
    if raw_evidence.ndim!=1 or known.shape!=raw_evidence.shape:
        raise ValueError('An ordered single-episode sequence is required')
    if not 0<prior<1 or not 0<gamma<=1 or not math.isfinite(scale) or scale<=0:
        raise ValueError('Invalid belief scale, prior or evidence decay')
    if not torch.isfinite(raw_evidence[known.bool()]).all():
        raise FloatingPointError('Non-finite evidence')
    logprior=math.log(prior/(1-prior)); carry=0.; previous=prior; rows=[]
    sigmoid=lambda x:1/(1+math.exp(-max(-60.,min(60.,x))))
    for evidence,is_known in zip(raw_evidence,known):
        if not bool(is_known):
            rows.append((previous,previous,0.,0.));continue
        predicted=sigmoid(logprior+gamma*carry)
        carry=gamma*carry+float(evidence)/scale
        after=sigmoid(logprior+carry)
        rows.append((predicted,after,after-predicted,predicted-previous));previous=after
    values=raw_evidence.new_tensor(rows).reshape(-1,4)
    return dict(predicted=values[:,0],after=values[:,1],observation_revision=values[:,2],
                forgetting_revision=values[:,3],known=known.detach().bool())


@torch.no_grad()
def supervision_allocation(h,d,f,feedback_known,observation_integrity,novelty,
                           teacher_health,real_turns,*,kd_floor=.5):
    """One interpretable candidate controller; all inputs frozen before update.

    H/D are fixed-scale [0,1]; F is signed [-1,1]. F<0 may be informative error
    feedback, so observation learning uses |F| and never a negative LM target.
    Quality/novelty/health are diagnostics, NOT extra displayed main axes.
    Shares are nominal auxiliary coefficients, not measured gradient/FLOP shares.
    Dividing by 1+scores allows retirement and avoids amplifying tiny scores.
    """
    vectors=[h,d,f,feedback_known,observation_integrity,novelty,teacher_health,real_turns]
    if h.ndim!=1 or any(x.shape!=h.shape for x in vectors):
        raise ValueError('All controller values must have one entry per turn')
    valid=real_turns.bool();known=feedback_known.bool() & valid
    for name,x in [('H',h),('D',d),('integrity',observation_integrity),('novelty',novelty),('health',teacher_health)]:
        if not torch.isfinite(x[valid]).all() or ((x[valid]<0)|(x[valid]>1)).any():
            raise ValueError(name+' must be finite in [0,1]')
    if not torch.isfinite(f[known]).all() or (f[known].abs()>1).any():
        raise ValueError('Known F must be finite in [-1,1]')
    if not 0<=kd_floor<=1:raise ValueError('kd_floor must lie in [0,1]')
    safe=lambda x:torch.where(valid,x.detach(),torch.zeros_like(x))
    h,d,q,n,t=map(safe,(h,d,observation_integrity,novelty,teacher_health))
    strength=torch.where(known,f.detach().abs(),torch.zeros_like(f))
    correction=torch.where(known,(-f.detach()).clamp_min(0),torch.zeros_like(f))
    # Missing observation: disable qFull KD unless caller supplies a separately
    # declared fallback teacher; this reference returns its HD-only fallback gate.
    fgate=torch.where(known,kd_floor+(1-kd_floor)*strength,torch.ones_like(strength))
    # New contradictory evidence can expose a shared low-H/low-D mistake.
    # Do not leave that region permanently unteachable merely because d==0.
    need=d+correction-d*correction
    kd=t*need*(1-.5*h)*fgate
    obs=q*n*strength
    normalizer=1+kd+obs
    return dict(kd=kd/normalizer,observation=obs/normalizer,
                retired=torch.where(valid,1/normalizer,torch.ones_like(normalizer)),
                feedback_known=known,requires_base_teacher_fallback=valid & ~known)


def weighted_turn_mean(token_loss,token_mask,turn_gate,real_turns):
    """Selected-token mean per turn, then divide by ALL real turns.

    Never divide by sum(gates): that would cancel a global retirement factor.
    Returns differentiable zero when no target exists. Padding never contributes.
    Distributed integration MUST all-reduce the real-turn denominator; this is
    the unsharded reference only, not an FSDP update implementation.
    """
    if turn_gate.shape!=token_loss.shape[:1] or real_turns.shape!=turn_gate.shape:
        raise ValueError('One gate and real-turn flag per row required')
    valid=_check_mask(token_loss,token_mask.bool() & real_turns.bool()[:,None])
    if not torch.isfinite(turn_gate[real_turns.bool()]).all() or (turn_gate[real_turns.bool()]<0).any():
        raise ValueError('Loss gates must be finite and nonnegative')
    per_turn=torch.where(valid,token_loss,torch.zeros_like(token_loss)).sum(-1)/valid.sum(-1).clamp_min(1)
    gate=torch.where(real_turns.bool(),turn_gate.detach(),torch.zeros_like(turn_gate))
    return (per_turn*gate).sum()/real_turns.sum().clamp_min(1)


def observation_clipped_loss(logp,old_logp,observation_mask,turn_gate,real_turns,clip=.2):
    """SOAR-style positive clipped likelihood, separate from GRPO action loss.

    Environment tokens are exogenous labels. The ratio is a trust-region
    surrogate, NOT an importance ratio for environment-transition probabilities.
    The turn-balanced reduction differs from SOAR Eq11's sequence reduction.
    """
    selected=observation_mask.bool() & real_turns.bool()[:,None]
    valid=_check_mask(logp,selected)
    _check_mask(old_logp,selected)
    if not 0<clip<1:raise ValueError('clip must lie in (0,1)')
    diff=torch.where(valid,logp-old_logp.detach(),torch.zeros_like(logp))
    ratio=diff.exp()
    if not torch.isfinite(ratio[valid]).all():raise FloatingPointError('Observation likelihood ratio overflow')
    return weighted_turn_mean(-torch.minimum(ratio,ratio.clamp(1-clip,1+clip)),valid,turn_gate,real_turns)


def causal_observation_logprobs(logits,input_ids,target_mask):
    """Reference causal shift: logits[t-1] predict target input_ids[t].

    Production actor integration must apply the equivalent shift to its padded
    or unpadded kernel, not materialize an additional full-vocabulary tensor.
    """
    if logits.ndim!=3 or logits.shape[:2]!=input_ids.shape or input_ids.shape!=target_mask.shape:
        raise ValueError('Require [B,L,V] logits and [B,L] token IDs / target mask')
    if target_mask[:,0].bool().any():raise ValueError('First input token has no causal predictor')
    lp=logits[:,:-1].log_softmax(-1).gather(-1,input_ids[:,1:,None]).squeeze(-1)
    return lp,target_mask[:,1:].bool()


@dataclass(frozen=True)
class ObservationSequence:
    input_ids:tuple[int,...]
    observation_mask:tuple[bool,...]
    original_prefix_length:int
    observation_start:int


def build_observation_sequence(causal_prefix_ids,action_ids,environment_header_ids,
                               observation_ids,*,max_length,selected_observation_mask=None):
    """Separate auxiliary sequence; do not relabel an existing action loss_mask.

    Prefix and sampled action IDs are preserved exactly, with no decode/reencode.
    Caller supplies only the new raw o_{t+1}, not the assembled next-turn prompt.
    Truncation must be explicit upstream; never silently delete causal tokens.
    """
    if not causal_prefix_ids or not action_ids or not environment_header_ids or not observation_ids:
        raise ValueError('Causal prefix, generated action, environment header and observation are required')
    selected=list(selected_observation_mask) if selected_observation_mask is not None else [True]*len(observation_ids)
    if len(selected)!=len(observation_ids):raise ValueError('Observation selection mask length mismatch')
    prefix=list(causal_prefix_ids)+list(action_ids)+list(environment_header_ids)
    sequence=prefix+list(observation_ids)
    if len(sequence)>max_length:raise ValueError('Auxiliary sequence exceeds length budget; do not silently truncate')
    return ObservationSequence(tuple(sequence),tuple([False]*len(prefix)+[bool(x) for x in selected]),
                               len(causal_prefix_ids),len(prefix))


def matched_replay_prefixes(causal_prefix_ids,training_header_ids,observation_ids,
                            withheld_token_id,end_hint_ids,*,forbidden_fill_ids=()):
    """Token-length-matched replay views; placeholder neutrality is NOT assumed.

    Both preserve the same causal prefix and hint grammar. Only observation-slot
    token IDs differ. Swap/null controls are still necessary to test specificity.
    No future actions, ground-truth answers or terminal labels are arguments.
    """
    if not causal_prefix_ids or not training_header_ids or not observation_ids:
        raise ValueError('Empty replay prefix or unknown observation')
    if withheld_token_id in forbidden_fill_ids:
        raise ValueError('Do not use masked padding/EOS/BOS as a withheld observation filler')
    base=list(training_header_ids)
    tail=list(end_hint_ids)+list(causal_prefix_ids)
    full=base+list(observation_ids)+tail
    null=base+[int(withheld_token_id)]*len(observation_ids)+tail
    assert len(full)==len(null)
    return tuple(full),tuple(null)
