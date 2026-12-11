"""StepOPSD action selection and sign-preserving credit shaping.

This is a reconstruction from the paper, not an official release. Each rollout
row is one agent turn. ALFWorld uses action-only spans; Search/WebShop use the
clean generated step. Environment observations are prompt tokens and are never
selected as optimization targets.
"""

from collections import defaultdict

import torch

from es_opd.teacher import build_privileged_batch
from verl.trainer.ppo.step_opsd_spans import peer_step_text, span_mode, causal_token_indices


def action_token_mask(batch, tokenizer, env_name="alfworld"):
    """Select model-generated causal spans, never retrieved observations."""
    responses = batch.batch["responses"]
    valid = batch.batch["response_mask"].bool()
    if span_mode(env_name) == "clean_step_no_observation":
        # Search observations live in the next turn's prompt. The response
        # mask selects only this turn's generated reasoning and action.
        return valid
    mask = torch.zeros_like(valid)
    for row in range(responses.shape[0]):
        positions = valid[row].nonzero(as_tuple=True)[0]
        ids = responses[row, positions].tolist()
        selected = causal_token_indices(ids, tokenizer, env_name)
        if selected:
            mask[row, positions[selected]] = True
    return mask & valid


def peer_hindsight_texts(batch, tokenizer, env_name="alfworld"):
    """First successful same-task peer; outcome-only when no peer succeeds."""
    meta = batch.non_tensor_batch
    required = ("uid", "traj_uid", "turn_step", "es_episode_success")
    absent = [key for key in required if key not in meta]
    if absent:
        raise ValueError(f"StepOPSD requires rollout metadata {absent}")
    grouped = defaultdict(lambda: defaultdict(list))
    for i in range(len(batch)):
        grouped[str(meta["uid"][i])][str(meta["traj_uid"][i])].append(i)
    hints = {}
    for task, trajectories in grouped.items():
        for rows in sorted(trajectories.values(), key=min):
            rows.sort(key=lambda i: int(meta["turn_step"][i]))
            if not bool(meta["es_episode_success"][rows[0]]):
                continue
            actions = []
            for i in rows:
                tokens = batch.batch["responses"][i]
                valid = batch.batch["response_mask"][i].bool()
                step = peer_step_text(tokenizer.decode(tokens[valid], skip_special_tokens=True),
                                      env_name)
                if step is not None:
                    actions.append(step)
            if actions:
                hints[task] = "\n".join(f"Step {j + 1}: {action}" for j, action in enumerate(actions))
                break
    texts = []
    used = 0
    for i in range(len(batch)):
        task = str(meta["uid"][i])
        success = bool(meta["es_episode_success"][i])
        if not success and task in hints:
            label = "generated these steps" if span_mode(env_name) == "clean_step_no_observation" else "took these actions"
            texts.append(f"A successful peer for this task {label}:\n" + hints[task])
            used += 1
        else:
            outcome = "succeeded" if success else "failed"
            texts.append(f"The completed episode {outcome}.")
    return texts, used / max(len(batch), 1)


def build_step_teacher_batch(batch, tokenizer, max_prompt_length, env_name="alfworld"):
    texts, peer_ratio = peer_hindsight_texts(batch, tokenizer, env_name)
    teacher = build_privileged_batch(batch, tokenizer, texts, max_prompt_length, max_hint_tokens=384)
    return teacher, peer_ratio


def compute_step_advantage(base_advantage, student_log_probs, teacher_log_probs,
                           response_mask, action_mask, trajectory_ids,
                           mix_lambda=.2, clip_eps=.2):
    """Paper Eq. (2)-(4), followed by equal-step mean-abs normalization.

    The normalization keeps the average absolute *modification* per causal
    step comparable within an episode; the trust region is re-applied after
    normalization. Other response tokens retain their original GRPO advantage.
    """
    if not 0 <= mix_lambda <= 1 or not 0 <= clip_eps < 1:
        raise ValueError("Invalid StepOPSD mix or clip")
    with torch.no_grad():
        if mix_lambda == 0:
            # No shaping remains after warmdown. Do not evaluate unused teacher
            # values (including NaNs) or action spans in this GRPO-only phase.
            return base_advantage * response_mask
        active = response_mask.bool() & action_mask.bool()
        delta = teacher_log_probs - student_log_probs
        weight = 2 * torch.sigmoid(torch.sign(base_advantage) * delta)
        change = (weight.clamp(1 - clip_eps, 1 + clip_eps) - 1) * active
        grouped = defaultdict(list)
        for i, uid in enumerate(trajectory_ids):
            if active[i].any():
                grouped[str(uid)].append(i)
        for rows in grouped.values():
            magnitudes = [change[i].abs()[active[i]].mean() for i in rows]
            budget = torch.stack(magnitudes).mean()
            for i, magnitude in zip(rows, magnitudes):
                if magnitude > 0:
                    change[i] = (change[i] * (budget / magnitude)).clamp(-clip_eps, clip_eps)
        return base_advantage * (1 + mix_lambda * change) * response_mask
