"""Observe actual actions and teacher gaps without changing sampling or rewards.

The sampled-token log-probability gap is not a teacher-correctness label, and
score progress is an environmental diagnostic, never a distillation gate here.
"""
import json
from pathlib import Path
from agent_system.scienceworld_simulator import scienceworld_projection


def action_kind(response):
    action, valid = scienceworld_projection(response)
    action = action.lower()
    if not valid:
        return action, "invalid_format"
    if action in {"wait", "wait1"}:
        return action, "wait"
    if action.startswith(("look ", "read ")) or action in {"inventory", "task"}:
        return action, "inspect"
    if action.startswith(("go ", "open ", "close ")):
        return action, "navigate_access"
    if action.startswith("focus "):
        return action, "focus"
    if action.isdecimal():
        return action, "disambiguate"
    return action, "other"


def record_actions(trainer, batch, phase, q=None, p=None, weights=None):
    """Every real turn contributes to counts; at most six text rows are exported."""
    rlen = batch.batch["responses"].shape[-1]
    meta = batch.non_tensor_batch
    size = len(batch)
    rows, previous = [], {}
    indices = [i for i in range(size) if not meta.get("es_padding", [False] * size)[i]]
    indices.sort(key=lambda i: (str(meta["traj_uid"][i]), int(meta["turn_step"][i])))
    for i in indices:
        mask = batch.batch["attention_mask"][i].bool()
        response = trainer.tokenizer.decode(batch.batch["responses"][i][mask[-rlen:]], skip_special_tokens=True)
        action, kind = action_kind(response)
        traj, turn = str(meta["traj_uid"][i]), int(meta["turn_step"][i])
        score = float(meta["scienceworld_score"][i])
        before = previous.get(traj)
        delta = score - before[1] if before and before[0] + 1 == turn else None
        previous[traj] = (turn, score)
        row = dict(row=i, traj_uid=traj, turn=turn, action=action, kind=kind,
                   score_after=score, score_delta=delta,
                   episode_reward=float(meta["episode_rewards"][i]),
                   episode_length=float(meta["episode_lengths"][i]),
                   episode_success=bool(meta["es_episode_success"][i]))
        if q is not None:
            valid = batch.batch["response_mask"][i].bool()
            gap = q.batch["es_sample_logp"][i] - p.batch["es_sample_logp"][i]
            w = weights[i].masked_fill(~valid, 0)
            row.update(sampled_token_gap_mean=float(gap[valid].mean()) if valid.any() else None,
                       active_tokens=int((w > 0).sum()), valid_tokens=int(valid.sum()),
                       weight_mass=float(w.sum()),
                       routed_sampled_token_gap=float((w * gap).sum() / w.sum()) if w.sum() > 0 else None)
        rows.append(row)
    counts = {key: sum(row["kind"] == key for row in rows)
              for key in ("wait", "inspect", "navigate_access", "focus", "disambiguate", "other", "invalid_format")}
    known = [row for row in rows if row["score_delta"] is not None]
    episodes = {row["traj_uid"]: row for row in rows}
    examples, buckets = [], {}
    for row in rows:
        bucket = "wait" if row["kind"] == "wait" else ("progress" if (row["score_delta"] or 0) > 0 else "other")
        if buckets.get(bucket, 0) >= 2:
            continue
        buckets[bucket] = buckets.get(bucket, 0) + 1
        i = row["row"]
        mask = batch.batch["attention_mask"][i, :-rlen].bool()
        prompt = trainer.tokenizer.decode(batch.batch["input_ids"][i, :-rlen][mask], skip_special_tokens=False)
        examples.append({**row, "prompt": prompt})
    record = dict(step=trainer.global_steps, phase=phase, turns=len(rows), episodes=len(episodes),
                  action_counts=counts, known_progress_turns=len(known),
                  positive_progress_turns=sum(row["score_delta"] > 0 for row in known),
                  zero_progress_turns=sum(row["score_delta"] == 0 for row in known),
                  examples=examples)
    if q is not None:
        record["teacher_by_action"] = {}
        for kind in counts:
            selected = [row for row in rows if row["kind"] == kind and row["sampled_token_gap_mean"] is not None]
            record["teacher_by_action"][kind] = dict(
                turns=len(selected),
                gap_mean=sum(row["sampled_token_gap_mean"] for row in selected) / len(selected) if selected else None,
                active_tokens=sum(row["active_tokens"] for row in selected),
                weight_mass=sum(row["weight_mass"] for row in selected))
    path = Path(trainer.config.trainer.default_local_dir) / "scienceworld_actions.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    return {f"es_audit/{phase}/wait_turn_ratio": counts["wait"] / max(1, len(rows)),
            f"es_audit/{phase}/positive_progress_ratio": record["positive_progress_turns"] / max(1, len(known)),
            f"es_audit/{phase}/progress_observed_turns": len(known)}
