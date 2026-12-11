"""One ephemeral WebShop skill per task, inferred from its four Base rollouts."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
from verl import DataProto
from verl.utils.dataset.rl_dataset import collate_fn

from .metadata import normalize_metadata
from .deepseek import RejectedSkillTask

ROLLOUTS_PER_ARM = 4
SKILL_SLOTS = 6


def synthesize(backend, tokenizer, budget, episodes):
    evidence = [{
        'success': bool(episode['success']),
        'stop_reason': episode['stop_reason'],
        'initial_observation': episode['initial_observation'],
        'turns': [{key: turn[key] for key in (
            'turn', 'raw_output', 'action', 'format_valid', 'state_before', 'feedback', 'reward', 'done',
        )} for turn in episode['turns']],
    } for episode in episodes]
    prompt = (
        'Extract exactly six short rules for a fresh SearchQA retrieval-and-answer attempt at this question. '
        'Use the four complete Base trajectories and their environment-judged outcomes. '
        'Use successes to identify useful decisions and failures to identify pitfalls. '
        'Describe actions that can be taken from observations at execution time. '
        'Use search queries and returned passages to ground the guidance. Do not invent facts or copy a complete answer. '
        'Focus on query reformulation, evidence verification, and when enough evidence supports answering. '
        'Return only a JSON object with a skills array of exactly six distinct non-empty strings. '
        'Each rule should be concise and the entire list should fit under 250 tokens.\n'
        + json.dumps({'task': episodes[0]['task'], 'base_trajectories': evidence}, ensure_ascii=False)
    )
    for attempt in range(3):
        request = prompt if attempt == 0 else prompt + '\nUse exactly six shorter, distinct rules in a JSON skills array.'
        obj, _ = backend.structured(request, max_tokens=512)
        rules = obj.get('skills')
        if not isinstance(rules, list) or len(rules) != SKILL_SLOTS or not all(
            isinstance(rule, str) and rule.strip() for rule in rules
        ):
            continue
        rules = [rule.strip() for rule in rules]
        hint = '\n'.join(f'- {rule}' for rule in rules)
        prefix = '[Training-only privileged information]\n' + hint + '\n\n'
        if len({rule.casefold() for rule in rules}) == SKILL_SLOTS and len(
            tokenizer.encode(prefix, add_special_tokens=False)
        ) <= budget:
            return rules, hint
    raise ValueError('Skill API did not supply six distinct rules within the PI budget')



def collect_online(collector, gen_batch, rollout_worker):
    cfg = collector.settings
    step = collector.trainer.global_steps
    task_count = len(gen_batch)
    if task_count != int(collector.config.data.train_batch_size):
        raise ValueError(f'Online SearchQA PROPS received unexpected task count {task_count}')
    root = Path(collector.config.trainer.default_local_dir)
    exclusion_path = root.parent / 'excluded_train_tasks.json'
    exclusions = json.loads(exclusion_path.read_text()) if exclusion_path.exists() else {'task_ids': []}
    excluded = set(exclusions['task_ids']) | set(cfg.get('excluded_task_ids', ()))
    available = [task for task in collector.pool.games if task not in excluded]
    task_ids = collector.task_rng.choice(available, size=task_count, replace=False).tolist()
    task_names = [f'i{step:04d}_t{j:02d}' for j in range(task_count)]
    collector.cursor += task_count
    rollouts = root/'props_rollouts'/f'iteration_{step:04d}'
    skills = root/'props'/'online_skills'/f'iteration_{step:04d}'
    all_slots = list(range(task_count))

    def sample(arm, hints, indices):
        specs = []
        for i, hint in zip(indices, hints, strict=True):
            task_id, name = task_ids[i], task_names[i]
            env_kwargs = collector.search_rows[task_id]['env_kwargs']
            for lane in range(ROLLOUTS_PER_ARM):
                specs.append(dict(game=int(task_id), prefix=[], branch=arm, hint=hint,
                                  fork_id=name, id=f'{name}_{arm}_{lane}', slot=len(specs),
                                  worker_seed=int(collector.config.env.seed) + i, env_kwargs=env_kwargs))
        expanded = gen_batch[indices].repeat(repeat_times=ROLLOUTS_PER_ARM, interleave=True)
        expanded.non_tensor_batch['env_kwargs'] = np.array([s['env_kwargs'] for s in specs],dtype=object)
        expanded.non_tensor_batch['data_source'] = np.array([s['env_kwargs']['data_source'] for s in specs],dtype=object)
        episodes = collector.run_batch(expanded, specs, rollout_worker)
        for episode in episodes:
            collector.save(rollouts/episode['fork_id']/(episode['id']+'.json'),
                           {k: v for k, v in episode.items() if k != 'rows'})
        return [episodes[i:i+ROLLOUTS_PER_ARM] for i in range(0,len(episodes),ROLLOUTS_PER_ARM)]

    base = sample('base', [''] * task_count, all_slots)
    hints = [''] * task_count
    pending = all_slots
    rejected_count = 0
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=int(cfg.api_workers)) as executor:
        while pending:
            collector.save(root/'sampling_progress.json', {
                'global_step': step, 'phase': 'skill_synthesis', 'tasks': len(pending),
                'rejected_tasks': rejected_count, 'updated_unix': time.time(),
            })
            futures = {i: executor.submit(synthesize, collector.trainer.skill_backend,
                         collector.tokenizer, int(cfg.max_hint_tokens), base[i]) for i in pending}
            rejected = []
            for i, future in futures.items():
                name, task_id = task_names[i], task_ids[i]
                try:
                    rules, hints[i] = future.result()
                except RejectedSkillTask:
                    excluded.add(task_id)
                    rejected.append(i)
                    rejected_count += 1
                    exclusions['task_ids'] = sorted(excluded)
                    exclusions.setdefault('api_400', []).append({'step': step, 'task_id': task_id})
                    collector.save(exclusion_path, exclusions)
                    archive = root/'rejected_rollouts'/f'iteration_{step:04d}'
                    archive.mkdir(parents=True, exist_ok=True)
                    (rollouts/name).rename(archive/f'{name}_task{task_id}')
                    print(f'SearchQA step {step}: excluded task {task_id} after skill API HTTP 400', flush=True)
                else:
                    collector.save(skills/(name+'.json'), {'step': step, 'task_id': task_id, 'skills': rules})
            pending = rejected
            if pending:
                unavailable = excluded | set(task_ids)
                candidates = [task for task in available if task not in unavailable]
                if len(candidates) < len(pending):
                    raise RuntimeError('Insufficient remaining SearchQA tasks for replacement')
                replacements = collector.task_rng.choice(candidates, size=len(pending), replace=False).tolist()
                for i, task_id in zip(pending, replacements, strict=True):
                    task_ids[i] = task_id
                for i, group in zip(pending, sample('base', ['']*len(pending), pending), strict=True):
                    base[i] = group
    synthesis_seconds = time.perf_counter()-started
    guided = sample('guided', hints, all_slots)

    rows = []
    success_counts = []
    gates = []
    arm_coefs = (1.0, float(cfg.guided_coef))
    batch_trajectories = task_count * 2 * ROLLOUTS_PER_ARM
    task_gates = []
    for task_id, b, g, hint in zip(task_ids, base, guided, hints, strict=True):
        counts = [sum(bool(episode['success']) for episode in group) for group in (b, g)]
        success_counts.append(counts)
        gate = int(counts[1] > counts[0])
        gates.append(gate)
        task_gates.append({
            'task_id': task_id, 'base_successes': counts[0], 'guided_successes': counts[1],
            'gate': gate, 'effective_coefficient': float(cfg.distill_coef) * gate,
        })
        for arm, group in enumerate((b, g)):
            for episode in group:
                outcome = float(episode['success'])
                valid = [(turn, row) for turn, row in zip(episode['turns'], episode['rows'], strict=True)
                         if turn['response_ids']]
                token_count = sum(len(turn['response_ids']) for turn, _ in valid)
                # Each trajectory contributes the mean of all its generated tokens.
                # Use the same batch scale for both policy and distillation losses.
                token_weight = arm_coefs[arm] / (batch_trajectories * max(1, token_count))
                tool_calls = sum(turn.get('tool_calling', 0) for turn in episode['turns'])
                for turn, row in valid:
                    row.update(props_factor=token_weight,
                               props_gate=gate if arm == 0 else 0, props_branch=episode['branch'],
                               props_hint=hint if arm == 0 and gate > 0 else '',
                               uid=episode['fork_id'], traj_uid=episode['id'], turn_step=turn['turn']-1,
                               active_masks=True, rewards=turn['reward'], episode_rewards=outcome,
                               episode_lengths=len(episode['turns']), tool_callings=float(tool_calls),
                               es_episode_success=bool(episode['success']),
                               is_action_valid=np.bool_(turn['format_valid']))
                    rows.append(row)
    collector.save(root/'props'/'gates'/f'iteration_{step:04d}.json', task_gates)
    counts = np.asarray(success_counts)
    collector.trainer.props_sampling = {
        'base_trajectories':task_count*ROLLOUTS_PER_ARM, 'guided_trajectories':task_count*ROLLOUTS_PER_ARM,
        'base_success_rate':float(counts[:,0].mean()/ROLLOUTS_PER_ARM),
        'guided_success_rate':float(counts[:,1].mean()/ROLLOUTS_PER_ARM),
        'mean_success_gain':float((counts[:,1]-counts[:,0]).mean()/ROLLOUTS_PER_ARM),
        'skill_files':task_count, 'skill_synthesis_seconds':synthesis_seconds,
        'skill_rules_mean':float(np.mean([SKILL_SLOTS for _ in hints])),
        'api_400_replacements':rejected_count,
        'empty_skill_rate':sum(not hint for hint in hints)/task_count,
        'positive_gain_tasks':sum(gates),
        'opsd_active_tasks':sum(gates), 'mean_opsd_gate':float(np.mean(gates)),
        'training_turns':len(rows), **collector.sampling_times,
    }
    for row in rows:
        row['success_rate'] = collector.trainer.props_sampling['base_success_rate']
        row['props_real'] = True
    return normalize_metadata(DataProto.from_single_dict(data=collate_fn(rows)))
