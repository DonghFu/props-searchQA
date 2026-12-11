"""Reuse SDAR SkillProvider; also support same-group successful-peer hindsight."""

from collections import defaultdict

import torch


def privileged_texts(batch, tokenizer, skill_provider, source):
    n = len(batch)
    rlen = batch.batch["responses"].shape[-1]
    prompts = []
    for i in range(n):
        ids = batch.batch["input_ids"][i, :-rlen]
        mask = batch.batch["attention_mask"][i, :-rlen].bool()
        prompts.append(tokenizer.decode(ids[mask], skip_special_tokens=False))
    if source == "skills":
        texts = []
        for i, prompt in enumerate(prompts):
            game = batch.non_tensor_batch.get("gamefile", [None] * n)[i]
            ds = batch.non_tensor_batch.get("data_source", [None] * n)[i]
            if game is not None:
                text = skill_provider.get_privileged_info(str(game))
            elif ds is not None:
                text = skill_provider.get_privileged_info_from_data_source(str(ds), prompt)
            else:
                text = skill_provider.get_privileged_info_from_prompt(prompt)
            # SDAR returns general skills first (~480 English words for ALFWorld).
            # Preserve task-specific guidance when the hint budget is truncated.
            general = skill_provider.skill_contents.get("general_skills", "")
            if general and text.startswith(general) and text[len(general):].strip():
                text = text[len(general):].strip() + "\n\n" + general
            texts.append(text)
        return texts, {"es_opd/skill_nonempty_ratio": sum(bool(t.strip()) for t in texts) / max(n, 1)}
    if source not in {"peer", "outcome"}:
        raise ValueError("teacher_source must be skills, peer or outcome; RISE uses a different update loop")
    for key in ("es_episode_success", "uid", "traj_uid", "turn_step", "es_original_row"):
        if key not in batch.non_tensor_batch:
            raise ValueError(f"Missing real trajectory metadata for hindsight teacher: {key}")
    meta = batch.non_tensor_batch
    groups = defaultdict(dict)
    for i in range(n):
        if meta.get("es_padding", [False] * n)[i]:
            continue
        groups[str(meta["uid"][i])].setdefault(str(meta["traj_uid"][i]), []).append(i)
    peers = {}
    for group, trajectories in groups.items():
        for rows in sorted(trajectories.values(), key=lambda rows: min(meta["es_original_row"][i] for i in rows)):
            if bool(meta["es_episode_success"][rows[0]]):
                rows = sorted(rows, key=lambda i: int(meta["turn_step"][i]))
                snippets = []
                for i in rows:
                    valid = batch.batch["attention_mask"][i, -rlen:].bool()
                    snippets.append(tokenizer.decode(batch.batch["responses"][i][valid], skip_special_tokens=True))
                peers[group] = "\n".join(f"Turn {j + 1}: {t}" for j, t in enumerate(snippets))
                break
    texts, used = [], 0
    for i in range(n):
        success = bool(meta["es_episode_success"][i])
        text = f"The completed student episode {'succeeded' if success else 'failed'}."
        if source == "peer" and not success and str(meta["uid"][i]) in peers:
            text += "\nSuccessful peer from the same task group (agent responses):\n" + peers[str(meta["uid"][i])]
            used += 1
        texts.append(text)
    return texts, {"es_opd/peer_context_ratio": used / max(n, 1)}


def build_privileged_batch(batch, tokenizer, texts, max_prompt_length, max_hint_tokens=384):
    from verl import DataProto
    from verl.utils.model import compute_position_id_with_mask

    if max_hint_tokens < 1 or max_prompt_length <= max_hint_tokens + 16:
        raise ValueError("Teacher prompt must leave room for both privileged information and student history")
    rlen = batch.batch["responses"].shape[-1]
    inputs, masks = [], []
    for i, text in enumerate(texts):
        # Keep original causal-prefix tokens exactly; never decode/re-encode responses.
        prompt = batch.batch["input_ids"][i, :-rlen]
        prompt = prompt[batch.batch["attention_mask"][i, :-rlen].bool()].tolist()
        prefix = tokenizer.encode("[Training-only privileged information]\n" + text + "\n\n", add_special_tokens=False)
        if len(prefix) > max_hint_tokens:
            # Keep both task/hint identity and the successful peer's final actions.
            head = max_hint_tokens * 2 // 3
            prefix = prefix[:head] + prefix[-(max_hint_tokens - head):]
        ids = prefix + prompt[-(max_prompt_length - len(prefix)):]
        pad = max_prompt_length - len(ids)
        inputs.append(torch.cat((torch.tensor([tokenizer.pad_token_id] * pad + ids, dtype=torch.long), batch.batch["responses"][i])))
        masks.append(torch.cat((torch.tensor([0] * pad + [1] * len(ids), dtype=torch.long), batch.batch["attention_mask"][i, -rlen:])))
    inputs, masks = torch.stack(inputs), torch.stack(masks)
    return DataProto.from_dict(tensors={"input_ids": inputs, "attention_mask": masks,
                                       "position_ids": compute_position_id_with_mask(masks),
                                       "responses": batch.batch["responses"]})
