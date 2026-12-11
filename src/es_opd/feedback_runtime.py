"""Opt-in H/D/F pilot. All teacher views are frozen old-policy replays.

This module never changes rollout inputs or environment rewards. F is a replay
support residual, not a causal utility label. No same-state continuation claim.
"""
from __future__ import annotations

from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import torch

from es_opd.feedback_space import (action_mean_entropy, matched_observation_feedback,
    relative_soar_weights, supervision_allocation)
from es_opd.teacher import privileged_texts

ARMS = ('P0', 'P1', 'P2', 'P3', 'P4')
OBS_KEYS = ('fb_obs_input_ids', 'fb_obs_attention_mask', 'fb_obs_position_ids',
            'fb_obs_responses', 'fb_obs_mask', 'fb_obs_old_log_probs', 'fb_obs_gate', 'fb_real_turn')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def capture_transition(batch, before, after, infos, reset_kwargs, dones, initial_context=None, reset_infos=None):
    n = len(batch)
    def objects(values):
        result = np.empty(n, dtype=object)
        result[:] = values
        return result
    for key, obs in (('fb_before_observation', before), ('fb_next_observation', after)):
        anchors = obs.get('anchor')
        batch.non_tensor_batch[key] = objects([
            str(anchors[i]) if anchors is not None and anchors[i] is not None else None for i in range(n)])
    batch.non_tensor_batch['fb_transition_info'] = objects([dict(x) for x in infos])
    batch.non_tensor_batch['fb_reset_kwargs'] = objects([
        reset_kwargs[i] if reset_kwargs is not None else None for i in range(n)])
    batch.non_tensor_batch['fb_done'] = objects(np.asarray(dones).reshape(-1).astype(bool).tolist())
    batch.non_tensor_batch['fb_initial_context'] = objects(initial_context if initial_context is not None else [None]*n)
    batch.non_tensor_batch['fb_reset_info'] = objects(reset_infos if reset_infos is not None else [None]*n)


def action_mask(batch, tokenizer, env_name):
    from verl.trainer.ppo.step_opsd_spans import causal_token_indices, TokenAlignmentError
    responses = batch.batch['responses']
    valid = batch.batch['attention_mask'][:, -responses.shape[-1]:].bool()
    result = torch.zeros_like(valid)
    statuses, errors = ['missing_action_span'] * len(batch), [None] * len(batch)
    for i in range(len(batch)):
        positions = valid[i].nonzero().flatten()
        ids = responses[i, positions].tolist()
        span = None
        if str(env_name).lower() == 'search':
            text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            # Match the environment projection's search-before-answer priority.
            m = re.search(r'<search>(.*?)</search>', text, re.S | re.I) or re.search(r'<answer>(.*?)</answer>', text, re.S | re.I)
            if not m or not m.group(1).strip():
                continue
            span = m.span(1)
        try:
            chosen = causal_token_indices(ids, tokenizer, env_name, text_span=span)
        except TokenAlignmentError as exc:
            # The declared unknown-F path keeps the original response for RL,
            # disables its observation target, and uses the Null KD teacher.
            # Never guess offsets, relabel reasoning as action, or drop a row.
            statuses[i], errors[i] = 'unverified_alignment', str(exc)
            continue
        if chosen:
            result[i, positions[chosen]] = True
            statuses[i] = 'aligned'
    if not hasattr(batch, 'non_tensor_batch'):
        batch.non_tensor_batch = {}
    batch.non_tensor_batch['fb_action_alignment'] = np.asarray(statuses, dtype=object)
    batch.non_tensor_batch['fb_action_alignment_error'] = np.asarray(errors, dtype=object)
    return result


def fixed_mass(scores, eligible, target_mean=.1, cap=4.):
    """Pilot-only allocation control: fixed nominal mass, explicit fallback.

    This is NOT the retirement experiment. The actor denominator is real turns,
    never this gate sum. Cap-constrained unattainable mass remains reported.
    """
    eligible = eligible.bool()
    out = torch.zeros_like(scores)
    if not eligible.any():
        return out, False
    values = scores[eligible].clamp_min(0)
    fallback = bool(values.sum() <= 1e-12)
    if fallback:
        values = torch.ones_like(values)
    else:
        # The budget-control pilot uses a declared tiny floor, rather than
        # silently changing total mass when a routing score is exactly zero.
        values = values.clamp_min(1e-8)
    target = min(float(eligible.sum()) * cap, float(eligible.sum()) * target_mean)
    # Water filling on a frozen vector, with a bounded gate per example.
    lo, hi = 0., max(target / max(float(values[values > 0].min()), 1e-30), 1.)
    for _ in range(64):
        mid = (lo + hi) / 2
        if float((values * mid).clamp_max(cap).sum()) < target:
            lo = mid
        else:
            hi = mid
    out[eligible] = (values * hi).clamp_max(cap)
    return out, fallback


def shuffle_episode_feedback(f, known, metadata, seed):
    """Whole-episode cyclic permutations, preserving source/length/known pattern."""
    groups = defaultdict(list)
    episodes = defaultdict(list)
    real = ~np.asarray(metadata.get('es_padding', np.zeros(len(f), bool)), bool)
    for i in np.flatnonzero(real):
        episodes[str(metadata['traj_uid'][i])].append(int(i))
    for uid, rows in episodes.items():
        rows.sort(key=lambda i: int(metadata['turn_step'][i]))
        source = str(metadata['data_source'][rows[0]])
        groups[(source, len(rows), tuple(bool(known[i]) for i in rows))].append((uid, rows))
    out, donors, changed = f.clone(), {}, 0
    rng = np.random.default_rng(seed)
    for items in groups.values():
        # es_original_row gives a stable order independent of transport balancing.
        items.sort(key=lambda x: min(int(metadata['es_original_row'][i]) for i in x[1]))
        shift = int(rng.integers(1, len(items))) if len(items) > 1 else 0
        for j, (uid, rows) in enumerate(items):
            donor, source_rows = items[(j + shift) % len(items)]
            out[rows] = f[source_rows]
            donors[uid] = donor
            changed += int(uid != donor)
    return out, donors, changed / max(len(episodes), 1)


def observation_loss_sum(logp, old, mask, gate, clip=.2):
    valid = mask.bool()
    delta = torch.where(valid, logp - old.detach(), torch.zeros_like(logp))
    ratio = delta.exp()
    if not torch.isfinite(ratio[valid]).all():
        raise FloatingPointError('Observation likelihood overflow')
    losses = -torch.minimum(ratio, ratio.clamp(1-clip, 1+clip))
    per_turn = (losses * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    return (per_turn * gate.detach()).sum()


class FeedbackPilot:
    def __init__(self, trainer):
        self.t = trainer
        self.cfg = trainer.es_cfg['feedback_pilot']
        self.root = Path(trainer.config.trainer.default_local_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.pending = None
        self.audit_features = []
        self.calibration = None
        self.signature = self.make_signature()
        if self.cfg['mode'] == 'audit':
            # ALF/WS parquet rows are templates. Use TRAIN environment, not its
            # official validation counterpart, even though trainer.val_only=True.
            trainer.val_envs = trainer.envs
        else:
            self.calibration = json.loads(Path(self.cfg['calibration']).read_text())
            if self.calibration['signature'] != self.signature:
                raise ValueError('Audit signature differs from training model/teacher/context; re-audit')

    def make_signature(self):
        from importlib.metadata import PackageNotFoundError, version
        import importlib.util
        t = self.t
        skills = {str(p.relative_to(Path(t.es_cfg['skills_dir']))): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted(Path(t.es_cfg['skills_dir']).glob('**/*')) if p.is_file()}
        model = Path(t.config.actor_rollout_ref.model.path)
        model_files = {name: hashlib.sha256((model/name).read_bytes()).hexdigest() for name in
                       ('config.json', 'model.safetensors.index.json', 'tokenizer_config.json') if (model/name).is_file()}
        versions = {}
        for name in ('torch', 'vllm', 'transformers', 'scienceworld', 'alfworld', 'textworld'):
            try:
                versions[name] = version(name)
            except PackageNotFoundError:
                versions[name] = None
        jars = {}
        if str(t.config.env.env_name).lower() == 'scienceworld':
            spec = importlib.util.find_spec('scienceworld')
            if spec and spec.origin:
                jars = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in Path(spec.origin).parent.rglob('*.jar')}
        code_root = Path(__file__).resolve().parents[1]
        code = {name: hashlib.sha256((code_root/name).read_bytes()).hexdigest() for name in
                ('es_opd/feedback_runtime.py', 'es_opd/feedback_space.py',
                 'verl/workers/actor/dp_actor.py', 'agent_system/multi_turn_rollout/rollout_loop.py',
                 'verl/trainer/ppo/step_opsd_spans.py')}
        details = dict(version=1, model=str(model), model_files=model_files, packages=versions, jars=jars, code=code,
            env=t.config.env.env_name, skills=skills, topk=t.es_cfg['topk'],
            temperature=t.config.actor_rollout_ref.rollout.temperature,
            prompt_length=t.config.data.max_prompt_length, response_length=t.config.data.max_response_length,
            slot=self.cfg['observation_slot'], skills_tokens=self.cfg['skills_tokens'],
            history=t.config.env.history_length, horizon=t.config.env.max_steps,
            chat_kwargs=dict(t.config.data.get('apply_chat_template_kwargs', {})))
        (self.root / 'feedback_signature.json').write_text(json.dumps(details, indent=2))
        return digest(details)

    def write(self, filename, row):
        with (self.root / filename).open('a') as f:
            f.write(json.dumps(row, default=str, ensure_ascii=False) + '\n')

    def replay(self, batch, observations):
        from verl import DataProto
        tk, cfg = self.t.tokenizer, self.cfg
        texts, _ = privileged_texts(batch, tk, self.t.skill_provider, 'skills')
        start = tk.encode('[Training-only action replay. Fixed skills]\n', add_special_tokens=False)
        middle = tk.encode('\n[Immediate post-action observation; withheld slots have no evidence]\n', add_special_tokens=False)
        end = tk.encode('\n[Replay the original causal history and score the SAME sampled action]\n', add_special_tokens=False)
        filler_ids = tk.encode(' withheld', add_special_tokens=False)
        forbidden = {tk.pad_token_id, tk.eos_token_id, tk.bos_token_id}
        filler = next((x for x in filler_ids if x not in forbidden), None)
        if filler is None:
            raise ValueError('No safe observation-slot filler')
        r = batch.batch['responses'].shape[-1]
        capacity = batch.batch['input_ids'].shape[-1] - r + len(start) + len(middle) + len(end) + cfg['skills_tokens'] + cfg['observation_slot']
        fulls, nulls, masks, truncated = [], [], [], []
        for i, obs in enumerate(observations):
            prefix = batch.batch['input_ids'][i, :-r][batch.batch['attention_mask'][i, :-r].bool()].tolist()
            skill = tk.encode(texts[i], add_special_tokens=False)[:cfg['skills_tokens']]
            skill += [filler] * (cfg['skills_tokens'] - len(skill))
            raw = tk.encode(obs, add_special_tokens=False) if obs else []
            truncated.append(len(raw) > cfg['observation_slot'])
            slot = raw[:cfg['observation_slot']]
            slot += [filler] * (cfg['observation_slot'] - len(slot))
            null = [filler] * cfg['observation_slot']
            head, tail = start + skill + middle, end + prefix
            full, empty = head + slot + tail, head + null + tail
            assert len(full) == len(empty) <= capacity
            padding = capacity - len(full)
            suffix = batch.batch['responses'][i].tolist()
            fulls.append([tk.pad_token_id]*padding + full + suffix)
            nulls.append([tk.pad_token_id]*padding + empty + suffix)
            masks.append([0]*padding + [1]*len(full) + batch.batch['attention_mask'][i, -r:].tolist())
        attn = torch.tensor(masks, dtype=torch.long)
        def proto(ids):
            return DataProto.from_dict(tensors=dict(input_ids=torch.tensor(ids, dtype=torch.long),
                attention_mask=attn.clone(), position_ids=(attn.cumsum(-1)-1).clamp_min(0),
                responses=batch.batch['responses'].clone()))
        return proto(fulls), proto(nulls), truncated

    def distribution(self, data):
        data.meta_info['es_distribution'] = {'topk': self.t.es_cfg['topk'], 'micro_batch_size': 1}
        return self.t.actor_rollout_wg.compute_es_distribution(data)

    def score(self, batch):
        started = perf_counter()
        observations = list(batch.non_tensor_batch['fb_next_observation'])
        full, null, truncated = self.replay(batch, observations)
        q = self.distribution(full)
        null.batch['es_support'] = q.batch['es_support']
        q0 = self.distribution(null)
        batch.batch['es_support'] = q.batch['es_support']
        p = self.distribution(batch)
        amask = action_mask(batch, self.t.tokenizer, self.t.config.env.env_name)
        h, aknown = action_mean_entropy(p.batch['es_entropy'], amask)
        obs_known = torch.tensor([bool(x and str(x).strip()) for x in observations])
        f = matched_observation_feedback(q.batch['es_sample_logp'], q0.batch['es_sample_logp'], amask,
            obs_known, self.calibration['f_scale'] if self.calibration else 1.)
        dtoken = (q0.batch['es_logp'].exp() * (q0.batch['es_logp']-p.batch['es_logp'])).sum(-1).clamp_min(0)
        d = (dtoken * amask).sum(-1) / amask.sum(-1).clamp_min(1)
        self.pending = dict(h=h, d=d, **f, action_known=aknown, action_mask=amask,
                            q0=q0, null=null, truncated=truncated)
        real = ~np.asarray(batch.non_tensor_batch.get('es_padding', np.zeros(len(batch), bool)), bool)
        failures = (batch.non_tensor_batch['fb_action_alignment'] == 'unverified_alignment') & real
        failed_count = int(failures.sum())
        if failed_count:
            print(f'[feedback] {failed_count}/{int(real.sum())} turns have unverified action alignment; '
                  'H/D/F unknown, Null teacher fallback; RL rows retained', flush=True)
            # Save the failing IDs immediately, before any later optimizer error.
            # Bounded diagnostics are not a complete rollout or a new task label.
            for i in np.flatnonzero(failures)[:4]:
                ids = batch.batch['responses'][i][batch.batch['attention_mask'][i, -batch.batch['responses'].shape[-1]:].bool()].tolist()
                self.write('feedback_alignment_errors.jsonl', dict(step=self.t.global_steps,
                    episode=str(batch.non_tensor_batch.get('traj_uid', ['unknown']*len(batch))[i]),
                    env=self.t.config.env.env_name, response_ids=ids,
                    response=self.t.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                    error=batch.non_tensor_batch['fb_action_alignment_error'][i]))
        return q, p, {'feedback/scoring_seconds': perf_counter()-started,
                      'feedback/known_ratio': float(f['known'].float().mean()),
                      'feedback/action_alignment_failed_turns': failed_count,
                      'feedback/action_alignment_failed_ratio': failed_count/max(1, int(real.sum()))}

    def observation_batch(self, batch):
        from verl import DataProto
        from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
        t, tk, cfg = self.t, self.t.tokenizer, self.cfg
        n, r = len(batch), batch.batch['responses'].shape[-1]
        real = ~torch.as_tensor(np.asarray(batch.non_tensor_batch['es_padding'], bool))
        observations = list(batch.non_tensor_batch['fb_next_observation'])
        candidates = [i for i in range(n) if real[i] and observations[i] and self.pending['action_known'][i]]
        candidates.sort(key=lambda i: int(batch.non_tensor_batch['es_original_row'][i]))
        rng = np.random.default_rng(int(t.config.env.seed) + int(t.global_steps)*1009)
        if len(candidates) > cfg['observation_turns']:
            candidates = sorted(rng.choice(candidates, cfg['observation_turns'], replace=False).tolist())
        selected = set(candidates)
        header = tk.encode('\n[Environment observation]\n', add_special_tokens=False)
        cap = cfg['observation_tokens']
        prefixcap = batch.batch['input_ids'].shape[-1] + len(header)
        inputs = torch.full((n, prefixcap+cap), tk.pad_token_id, dtype=torch.long)
        attn = torch.zeros_like(inputs)
        labels = torch.full((n, cap), tk.pad_token_id, dtype=torch.long)
        omask = torch.zeros((n, cap), dtype=torch.bool)
        for i in range(n):
            if i in selected:
                prefix = batch.batch['input_ids'][i, :-r][batch.batch['attention_mask'][i, :-r].bool()].tolist()
                response = batch.batch['responses'][i][batch.batch['attention_mask'][i, -r:].bool()].tolist()
                prefix = prefix + response + header
                target = tk.encode(str(observations[i]), add_special_tokens=False)[:cap]
            else:
                # Still execute every rank/microbatch forward. Zero-mask dummy
                # avoids all-padding unpad kernels and rank-dependent collectives.
                prefix, target = [tk.eos_token_id], [tk.eos_token_id]
            if not prefix or not target or len(prefix) > prefixcap:
                raise ValueError('Empty/overflowed observation sequence')
            inputs[i, prefixcap-len(prefix):prefixcap] = torch.tensor(prefix)
            inputs[i, prefixcap:prefixcap+len(target)] = torch.tensor(target)
            attn[i, prefixcap-len(prefix):prefixcap+len(target)] = 1
            labels[i, :len(target)] = torch.tensor(target)
            if i in selected:
                omask[i, :len(target)] = True
        position = (attn.cumsum(-1)-1).clamp_min(0)
        old = torch.zeros((n, cap), dtype=torch.float32)
        if candidates:
            idx = torch.tensor(candidates)
            proto = DataProto.from_dict(tensors=dict(input_ids=inputs[idx], attention_mask=attn[idx],
                position_ids=position[idx], responses=labels[idx]))
            proto, padding = pad_dataproto_to_divisor(proto, t.actor_rollout_wg.world_size)
            scored = t.actor_rollout_wg.compute_log_prob(proto)
            old[idx] = unpad_dataproto(scored, padding).batch['old_log_probs']
        values = (inputs, attn, position, labels, omask, old, torch.zeros(n), real)
        for key, val in zip(OBS_KEYS, values):
            batch.batch[key] = val
        return omask.any(-1)

    def training(self, batch, q, p, metrics):
        a, cfg = self.pending, self.cfg
        real = ~torch.as_tensor(np.asarray(batch.non_tensor_batch['es_padding'], bool))
        rmask = batch.batch['response_mask'].bool()
        normalize = lambda value, key: ((value-self.calibration[key][0]) /
            max(self.calibration[key][1]-self.calibration[key][0], 1e-6)).clamp(0, 1)
        h, d = normalize(a['h'], 'h_range'), normalize(a['d'], 'd_range')
        used_f = a['f'].clone()
        donors, shuffled_fraction = {}, 0.
        if cfg['arm'] == 'P4':
            used_f, donors, shuffled_fraction = shuffle_episode_feedback(used_f, a['known'],
                batch.non_tensor_batch, int(self.t.config.env.seed)+self.t.global_steps)
        obs_eligible = self.observation_batch(batch)
        # Novelty and teacher-health are disabled factors in this first pilot;
        # a repeated real error observation must not be silently discarded.
        novelty = torch.ones_like(h)
        allocated = supervision_allocation(h, d, used_f, a['known'], obs_eligible.float(),
            novelty, torch.ones_like(h), real)
        # Matched HD controller retains the SAME qFull target as HDF arms.
        kd_score = d*(1-.5*h)
        obs_score = torch.ones_like(h)
        if cfg['arm'] == 'P2':
            obs_score = relative_soar_weights(a['h'], list(batch.non_tensor_batch['traj_uid']), a['action_known'])
        if cfg['arm'] in {'P3', 'P4'}:
            kd_score, obs_score = allocated['kd'], allocated['observation']
        kd_eligible = real & rmask.any(-1)
        kd, kd_fallback = fixed_mass(kd_score, kd_eligible, cfg['gate_mean'])
        obs, obs_fallback = fixed_mass(obs_score, obs_eligible, cfg['gate_mean'])
        if cfg['arm'] == 'P0':
            obs.zero_()
        batch.batch['fb_obs_gate'] = obs
        batch.batch['es_weights'] = rmask.float() * (kd/rmask.sum(-1).clamp_min(1))[:, None]
        batch.batch['es_alpha'] = torch.full_like(batch.batch['es_weights'], .5)
        batch.batch['es_zone'] = torch.ones_like(batch.batch['responses'])
        batch.batch['es_teacher_logp'] = q.batch['es_logp'].detach()
        # Unknown feedback uses the explicitly declared Null fallback only.
        batch.batch['es_teacher_logp'][~a['known']] = a['q0'].batch['es_logp'][~a['known']]
        batch.meta_info['es_opd_coef'] = float(self.t.es_cfg['coef'])
        metrics.update({'feedback/obs_target_tokens': int(batch.batch['fb_obs_mask'].sum()),
            'feedback/obs_selected_turns': int(obs_eligible.sum()), 'feedback/real_turns': int(real.sum()),
            'feedback/kd_gate_sum': float(kd.sum()), 'feedback/obs_gate_sum': float(obs.sum()),
            'feedback/kd_budget_fallback': float(kd_fallback), 'feedback/obs_budget_fallback': float(obs_fallback),
            'feedback/shuffled_episode_fraction': shuffled_fraction})
        with gzip.open(self.root / 'feedback_features.jsonl.gz', 'at') as f:
            meta = batch.non_tensor_batch
            for i in real.nonzero().flatten().tolist():
                f.write(json.dumps(dict(step=self.t.global_steps, episode=str(meta['traj_uid'][i]),
                    turn=int(meta['turn_step'][i]), source=str(meta['data_source'][i]),
                    h=float(a['h'][i]) if a['action_known'][i] else None,
                    d=float(a['d'][i]) if a['action_known'][i] else None,
                    f=float(a['f'][i]) if a['known'][i] else None,
                    used_f=float(used_f[i]) if a['known'][i] else None, known=bool(a['known'][i]),
                    action_alignment=str(meta['fb_action_alignment'][i]),
                    kd_gate=float(kd[i]), obs_gate=float(obs[i]),
                    episode_success=bool(meta['es_episode_success'][i]),
                    episode_reward=float(meta['episode_rewards'][i])))+'\n')
        self.records(batch, q, p, a, 'train', used_f=used_f, donors=donors,
                     kd_gate=kd, obs_gate=obs)
        self.write('feedback_metrics.jsonl', dict(step=self.t.global_steps, **metrics))
        self.pending = None
        teacher_sample = q.batch['es_sample_logp'].clone()
        teacher_sample[~a['known']] = a['q0'].batch['es_sample_logp'][~a['known']]
        return teacher_sample, metrics

    def records(self, batch, q, p, a, phase, **extra):
        n = len(batch)
        real = ~np.asarray(batch.non_tensor_batch.get('es_padding', np.zeros(n, bool)), bool)
        r = batch.batch['responses'].shape[-1]
        with gzip.open(self.root / 'feedback_turns.jsonl.gz', 'at') as file:
            # Full raw turns for audit; bounded training sample, all metrics above.
            keep = np.flatnonzero(real)
            if phase == 'train':
                keep = keep[:int(self.cfg['record_turns'])]
            for i in keep:
                meta = batch.non_tensor_batch
                m = a['action_mask'][i]
                head = lambda x: float((1-x.batch['es_logp'][i, :, -1].exp())[m].mean()) if m.any() else None
                row = dict(phase=phase, step=self.t.global_steps, row=int(meta['es_original_row'][i]),
                    episode=str(meta['traj_uid'][i]), turn=int(meta['turn_step'][i]),
                    source=str(meta['data_source'][i]), h=float(a['h'][i]) if a['action_known'][i] else None,
                    d=float(a['d'][i]) if a['action_known'][i] else None,
                    raw_e=float(a['raw'][i]) if a['known'][i] else None,
                    f=float(a['f'][i]) if a['known'][i] else None, known=bool(a['known'][i]),
                    action_alignment=str(meta['fb_action_alignment'][i]),
                    action_alignment_error=meta['fb_action_alignment_error'][i],
                    f_scale=self.calibration['f_scale'] if self.calibration else 1.,
                    action_tokens=int(m.sum()), observation_slot_truncated=bool(a['truncated'][i]),
                    coverage=dict(p=head(p), null=head(a['q0']), full=head(q)),
                    before=meta['fb_before_observation'][i], after=meta['fb_next_observation'][i],
                    transition=meta['fb_transition_info'][i], reset=meta['fb_reset_kwargs'][i],
                    reset_info=meta['fb_reset_info'][i], initial_context=meta['fb_initial_context'][i],
                    initial_context_sha256=digest(meta['fb_initial_context'][i]),
                    gamefile=str(meta.get('gamefile', [None]*n)[i]),
                    environment_slot=int(meta.get('index', np.arange(n))[i]),
                    episode_success=bool(meta.get('es_episode_success', [False]*n)[i]),
                    episode_reward=float(meta['episode_rewards'][i]),
                    prompt_ids=batch.batch['input_ids'][i, :-r][batch.batch['attention_mask'][i, :-r].bool()].tolist(),
                    response_ids=batch.batch['responses'][i][batch.batch['attention_mask'][i, -r:].bool()].tolist())
                for key, values in extra.items():
                    row[key] = (values.get(row['episode']) if isinstance(values, dict) else
                                float(values[i]) if values[i] is not None else None)
                file.write(json.dumps(row, default=str, ensure_ascii=False)+'\n')

    def validation(self, batch):
        if self.cfg['mode'] != 'audit':
            return
        from agent_system.multi_turn_rollout import adjust_batch
        from verl.trainer.ppo.ray_trainer import compute_response_mask
        n = len(batch)
        batch.non_tensor_batch['es_original_row'] = np.arange(n)
        batch = adjust_batch(self.t.config, batch)
        pad = np.arange(len(batch)) >= n
        batch.non_tensor_batch['es_padding'] = pad
        batch.batch['response_mask'] = compute_response_mask(batch)
        batch.batch['response_mask'][torch.as_tensor(pad)] = 0
        q, p, _ = self.score(batch)
        a = self.pending
        # Identical Null scoring, with the SAME support and temperature.
        repeat = self.distribution(a['null'])
        noise = ((repeat.batch['es_sample_logp'] - a['q0'].batch['es_sample_logp']) * a['action_mask']).sum(-1) / a['action_mask'].sum(-1).clamp_min(1)
        original_observations = list(batch.non_tensor_batch['fb_next_observation'])
        observations = list(original_observations)
        swap_known = torch.zeros(len(batch), dtype=torch.bool)
        for i in range(n):
            donors = [j for j in range(n) if str(batch.non_tensor_batch['data_source'][i]) == str(batch.non_tensor_batch['data_source'][j])
                and batch.non_tensor_batch['traj_uid'][i] != batch.non_tensor_batch['traj_uid'][j]
                and original_observations[j] and original_observations[j] != original_observations[i]]
            if donors:
                # Prefer same turn, never swap observations from the same episode.
                donor = min(donors, key=lambda j: (abs(int(batch.non_tensor_batch['turn_step'][j])-int(batch.non_tensor_batch['turn_step'][i])), j))
                observations[i] = batch.non_tensor_batch['fb_next_observation'][donor]
                swap_known[i] = True
        swapped, _, _ = self.replay(batch, observations)
        swapped.batch['es_support'] = q.batch['es_support']
        qs = self.distribution(swapped)
        swap = matched_observation_feedback(qs.batch['es_sample_logp'], a['q0'].batch['es_sample_logp'],
            a['action_mask'], swap_known, 1.)
        self.records(batch, q, p, a, 'audit', null_null=noise,
                     swap_raw=swap['raw'], swap_known=swap_known)
        for i in range(n):
            if a['known'][i]:
                self.audit_features.append((float(a['h'][i]), float(a['d'][i]), float(a['raw'][i]), float(noise[i])))
        self.pending = None

    def finish_validation(self, metrics):
        (self.root / 'initial_validation.json').write_text(json.dumps(
            dict(step=self.t.global_steps, **metrics), indent=2, default=float))
        if self.cfg['mode'] != 'audit':
            return
        if len(self.audit_features) < 8:
            raise ValueError('Fewer than eight aligned action/observation turns; audit cannot calibrate pilot')
        x = np.asarray(self.audit_features)
        calibration = dict(version=1, signature=self.signature, known_turns=len(x),
            h_range=np.quantile(x[:, 0], [.05, .95]).tolist(),
            d_range=np.quantile(x[:, 1], [.05, .95]).tolist(),
            f_scale=max(float(np.quantile(np.abs(x[:, 2]), .95)), .001),
            null_null_max=float(np.abs(x[:, 3]).max()), initial_metrics=metrics,
            limitations=['No same-state continuation utility test', 'F is replay support, not causal utility'],
            calibration_source='training episodes only')
        if calibration['null_null_max'] > .01:
            raise ValueError('Null-null numerical noise exceeds .01 nat/token; inspect audit before training')
        if np.quantile(np.abs(x[:, 2]), .95) < max(1e-5, 10*calibration['null_null_max']):
            raise ValueError('Observation signal is below noise floor; inspect feedback_turns before training')
        with gzip.open(self.root / 'feedback_turns.jsonl.gz', 'rt') as f:
            rows = [json.loads(line) for line in f if line.strip()]
        known = [row for row in rows if row['known']]
        stats = lambda values: dict(n=len(values), mean=float(np.mean(values)) if values else None,
            median=float(np.median(values)) if values else None)
        swapped = [r for r in known if r.get('swap_known')]
        outcome = {name: stats([r['raw_e'] for r in known if r['episode_success'] == success])
                   for name, success in [('successful_episode', True), ('failed_episode', False)]}
        invalid = lambda r: str(r['transition'].get('is_action_valid', 'unknown')).lower() in {'false','0','0.0'}
        calibration['degenerate_h'] = calibration['h_range'][1]-calibration['h_range'][0] < 1e-6
        calibration['degenerate_d'] = calibration['d_range'][1]-calibration['d_range'][0] < 1e-6
        summary = dict(total_real_turns=len(rows), known_turns=len(known),
            episodes=len({r['episode'] for r in rows}), known_ratio=len(known)/max(len(rows),1),
            null_null_max=calibration['null_null_max'],
            full_minus_swapped_e=stats([r['raw_e']-r['swap_raw'] for r in swapped]),
            swap_coverage=len(swapped)/max(len(known),1), episode_outcome_e=outcome,
            invalid_action_e=stats([r['raw_e'] for r in known if invalid(r)]),
            all_known_e=stats([r['raw_e'] for r in known]),
            f_positive_fraction=float(np.mean([r['raw_e']>0 for r in known])),
            note='Turn-weighted descriptive associations, not independent causal samples; outcomes never enter teacher views.',
            same_state_continuations_executed=False)
        (self.root / 'audit_summary.json').write_text(json.dumps(summary, indent=2))
        (self.root / 'calibration.json').write_text(json.dumps(calibration, indent=2, default=str))
        (self.root / 'audit_completed.json').write_text(json.dumps({'status': 'completed', 'signature': self.signature}))
