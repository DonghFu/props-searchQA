"""Score environment evidence without replacing ESOPD's skills teacher."""
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np
import torch
from es_opd.belief_routes import recursive_routes
from es_opd.feedback_runtime import FeedbackPilot, action_mask


class EnvironmentBeliefRoute:
    def __init__(self, trainer):
        self.t=trainer
        self.cfg=trainer.es_cfg['belief_route']
        self.root=Path(trainer.config.trainer.default_local_dir)
        self.root.mkdir(parents=True,exist_ok=True)
        self.zero_adv_streak=0

    @torch.no_grad()
    def apply(self,batch,weights,metrics,token_state=None):
        if self.cfg['strength']==0:
            metrics['belief_route/disabled_identity']=1.
            return weights
        started=perf_counter()
        real=~torch.as_tensor(np.asarray(batch.non_tensor_batch['es_padding'],bool))
        observations=list(batch.non_tensor_batch['fb_next_observation'])
        amask=action_mask(batch,self.t.tokenizer,self.t.config.env.env_name)
        known=amask.any(-1) & real & torch.tensor([bool(x and str(x).strip()) for x in observations])
        # Only measurement views use fixed slots. The original KD teacher and
        # student distributions have already been scored and are never replaced.
        view=SimpleNamespace(t=self.t,cfg=dict(skills_tokens=self.t.es_cfg['max_hint_tokens'],
            observation_slot=self.cfg['observation_slot']))
        full,null,truncated=FeedbackPilot.replay(view,batch,observations)
        full_lp=self.t.actor_rollout_wg.compute_log_prob(full).batch['old_log_probs'].detach()
        null_lp=self.t.actor_rollout_wg.compute_log_prob(null).batch['old_log_probs'].detach()
        evidence=((full_lp-null_lp)*amask).sum(-1)/amask.sum(-1).clamp_min(1)
        if not torch.isfinite(evidence[known]).all():raise FloatingPointError('Nonfinite observation evidence')
        out,state=recursive_routes(weights,evidence,known,real,
            batch.non_tensor_batch['traj_uid'],batch.non_tensor_batch['turn_step'],
            strength=self.cfg['strength'],gamma=self.cfg['gamma'],prior=self.cfg['prior'],
            scale=self.cfg['evidence_scale'])
        hd=None
        if token_state is not None:
            from es_opd.core import masked_normalize, divergences
            valid=batch.batch['response_mask'].bool()
            divergence=divergences(token_state['student_logp'],token_state['teacher_logp'])[0].clamp_min(0)
            hd=(masked_normalize(token_state['entropy'],valid),masked_normalize(divergence,valid))
        metrics.update({'belief_route/scoring_seconds':perf_counter()-started,
            'belief_route/known_ratio':float(known.sum()/real.sum().clamp_min(1)),
            'belief_route/alignment_failed':sum(str(x)=='unverified_alignment' for x in batch.non_tensor_batch['fb_action_alignment']),
            'belief_route/multiplier_mean':float(state['multiplier'][real].mean()),
            'belief_route/max_abs_revision':float(state['f'][real].abs().max()),
            'belief_route/original_weight_mass':float(weights[real].sum()),
            'belief_route/adjusted_weight_mass':float(out[real].sum())})
        # Samples are deterministic across row balancing and never used to pick
        # training targets. Evidence is not a calibrated probability of success.
        ids=real.nonzero().flatten().tolist()
        ids.sort(key=lambda i:int(batch.non_tensor_batch['es_original_row'][i]))
        with gzip.open(self.root/'belief_route_features.jsonl.gz','at') as f:
            for i in ids[:self.cfg['record_turns']]:
                samples=[]
                if hd is not None:
                    pos=batch.batch['response_mask'][i].nonzero().flatten()
                    selected=pos[torch.linspace(0,len(pos)-1,min(16,len(pos))).long()] if len(pos) else []
                    samples=[dict(position=int(j),token_id=int(batch.batch['responses'][i,j]),
                        h=float(hd[0][i,j]),d=float(hd[1][i,j]),
                        original_weight=float(weights[i,j]),weight=float(out[i,j])) for j in selected]
                f.write(json.dumps(dict(step=self.t.global_steps,
                    episode=str(batch.non_tensor_batch['traj_uid'][i]),
                    turn=int(batch.non_tensor_batch['turn_step'][i]),known=bool(known[i]),
                    raw_evidence=float(evidence[i]) if known[i] else None,
                    belief=float(state['belief'][i]),predicted=float(state['predicted'][i]),
                    f=float(state['f'][i]) if known[i] else None,
                    multiplier=float(state['multiplier'][i]),truncated=bool(truncated[i]),
                    sampled_tokens=samples))+'\n')
        return out

    @torch.no_grad()
    def advantages(self,batch,metrics):
        real=~torch.as_tensor(np.asarray(batch.non_tensor_batch['es_padding'],bool))
        mask=batch.batch['response_mask'].bool() & real[:,None]
        adv=batch.batch['advantages'][mask]
        fraction=float((adv!=0).float().mean()) if adv.numel() else 0.
        self.zero_adv_streak=self.zero_adv_streak+1 if fraction==0 else 0
        groups={}
        for i in real.nonzero().flatten().tolist():
            ids=batch.batch['responses'][i][batch.batch['response_mask'][i].bool()].tolist()
            key=(str(batch.non_tensor_batch['uid'][i]),int(batch.non_tensor_batch['turn_step'][i]))
            groups.setdefault(key,set()).add(hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        metrics.update({'belief_route/nonzero_advantage_token_fraction':fraction,
            'belief_route/zero_adv_streak':self.zero_adv_streak,
            'belief_route/mean_unique_responses_per_group_turn':float(np.mean([len(x) for x in groups.values()]))})
        if 'es_episode_success' in batch.non_tensor_batch:
            outcomes={}
            for i in real.nonzero().flatten().tolist():
                uid=str(batch.non_tensor_batch['uid'][i])
                traj=str(batch.non_tensor_batch['traj_uid'][i])
                outcomes.setdefault(uid,{})[traj]=bool(batch.non_tensor_batch['es_episode_success'][i])
            metrics['belief_route/mixed_outcome_group_fraction']=float(np.mean([
                len(set(values.values()))>1 for values in outcomes.values()]))
        with (self.root/'belief_route_metrics.jsonl').open('a') as f:
            f.write(json.dumps(dict(step=self.t.global_steps,**{k:v for k,v in metrics.items() if k.startswith('belief_route/')}))+'\n')
        if self.zero_adv_streak>=self.cfg['zero_adv_patience']:
            raise RuntimeError('Consecutive zero task advantages; inspect group sampling before continuing belief ESOPD')
