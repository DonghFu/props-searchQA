"""Detached environment-belief modulation of the ORIGINAL ESOPD weights."""
from collections import defaultdict
import math
import torch
from es_opd.feedback_space import observation_belief_revision


def validate_belief_config(config):
    es = config.algorithm.es_opd
    cfg = es.get('belief_route')
    if not cfg:
        return
    if (es.method != 'es_opd' or es.teacher_source != 'skills' or es.granularity != 'token'
            or es.routing != 'quadrant' or es.divergence != 'fkl'
            or es.aux_normalization != 'weight_sum' or not es.reuse_distribution_forward
            or any(es.get(k) for k in ('feedback_pilot', 'state_pilot', 'causal_pilot'))
            or es.get('late_stage_mode', 'none') != 'none'):
        raise ValueError('Belief route requires original token FKL ESOPD, without other interventions')
    if cfg.get('version') != 1 or cfg.get('mode') != 'magnitude':
        raise ValueError('Only belief_route v1 magnitude modulation is implemented')
    for k in ('strength', 'gamma', 'prior', 'evidence_scale'):
        if not math.isfinite(float(cfg[k])):
            raise ValueError('Nonfinite belief parameter: '+k)
    if not 0 <= cfg.strength <= .5 or not 0 < cfg.gamma <= 1 or not 0 < cfg.prior < 1 or cfg.evidence_scale <= 0:
        raise ValueError('Invalid belief strength/gamma/prior/evidence_scale')
    for k in ('observation_slot', 'record_turns', 'zero_adv_patience'):
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError('Invalid belief budget: '+k)
    if config.actor_rollout_ref.rollout.get('seed') is not None:
        raise ValueError('Fixed request seed duplicates GRPO group samples; leave rollout.seed unset')
    if config.trainer.resume_mode != 'disable':
        from es_opd.belief_resume import check_checkpoint
        check_checkpoint(config)


@torch.no_grad()
def recursive_routes(weights, evidence, known, real, episode_ids, turn_steps,
                     *, strength=.5, gamma=1., prior=.5, scale=1.):
    """F = posterior - discounted prediction, never posterior - previous.

    F is turn-level. Only its magnitude is used as salience in v1; its sign
    is NOT assumed to identify correct actions or a trustworthy teacher.
    Original zero token weights stay zero; alpha, teacher and loss are untouched.
    """
    n=len(weights)
    if any(len(x)!=n for x in (evidence,known,real,episode_ids,turn_steps)):
        raise ValueError('Belief rows are not aligned')
    groups=defaultdict(list)
    for i in range(n):
        if bool(real[i]):groups[str(episode_ids[i])].append(i)
    f=torch.zeros_like(evidence);belief=torch.full_like(evidence,prior)
    predicted=belief.clone()
    for ids in groups.values():
        ids.sort(key=lambda i:int(turn_steps[i]))
        steps=[int(turn_steps[i]) for i in ids]
        if len(set(steps))!=len(steps):raise ValueError('Duplicate real episode/turn rows')
        r=observation_belief_revision(evidence[ids],known[ids],scale=scale,gamma=gamma,prior=prior)
        f[ids]=r['observation_revision'];belief[ids]=r['after'];predicted[ids]=r['predicted']
    multiplier=1+strength*f.abs()
    multiplier=torch.where(known.bool() & real.bool(),multiplier,torch.ones_like(multiplier))
    # Bitwise identity for the disabled contrast; do not modify baseline tensors.
    out=weights if strength==0 else weights*multiplier[:,None].to(weights.device)
    return out,dict(f=f,belief=belief,predicted=predicted,multiplier=multiplier)
