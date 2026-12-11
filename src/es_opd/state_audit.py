"""No-grad, bounded diagnostics and a genuinely frozen reference probe.

Training calibration never sees validation outcomes. Held-out probe contexts,
teacher probabilities and teacher support are captured once by L at the source
checkpoint and reused by EVERY arm; they never enter the loss or router.
"""
import hashlib
import json
from pathlib import Path

import torch

from es_opd.causal import digest
from es_opd.causal_audit import CausalAudit
from es_opd.core import divergences
from es_opd.state_router import fit_scales
from es_opd.teacher import build_privileged_batch, privileged_texts


def tensor_digest(values):
    h = hashlib.sha256()
    for key, value in sorted(values.items()):
        v = value.detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str((str(v.dtype), tuple(v.shape))).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


class StateAudit:
    # Reuse protocol audit implementation without the old 8B case collection.
    responses = CausalAudit.responses

    def __init__(self, trainer):
        self.trainer = trainer
        self.pilot = trainer.es_cfg["state_pilot"]
        self.out = Path(trainer.config.trainer.default_local_dir)
        self.shared = Path(self.pilot["shared"])
        self.watch = {}
        for text in ("</think>", "<think>", "<|im_end|>"):
            ids = trainer.tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 1:
                self.watch[text] = ids[0]
        self._scales = None
        self._probe_data = None

    def write(self, filename, record):
        self.out.mkdir(parents=True, exist_ok=True)
        with (self.out / filename).open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def calibration(self, batch, q, p):
        path = self.shared / "calibration.json"
        if self._scales is None:
            if not path.exists():
                if self.pilot["arm"] != "L" or self.trainer.global_steps != self.pilot["start_step"] + 1:
                    raise FileNotFoundError("Run L first to capture the shared source training calibration")
                mask = batch.batch["response_mask"].bool()
                scales = fit_scales(p.batch["es_entropy"], divergences(p.batch["es_logp"], q.batch["es_logp"])[0].clamp_min(0), mask)
                record = dict(version=1, source_es_hash=self.pilot["source_es_hash"],
                              fitted_step=self.trainer.global_steps, phase="train", estimator="min/quantile98",
                              scales=scales)
                record["hash"] = digest(record)
                self.shared.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(record, indent=2))
                tmp.replace(path)
            record = json.loads(path.read_text())
            checksum = record.pop("hash")
            if (digest(record) != checksum or record["source_es_hash"] != self.pilot["source_es_hash"]
                    or record["phase"] != "train" or record["fitted_step"] != self.pilot["start_step"] + 1):
                raise ValueError("Shared training calibration differs from source/recipe")
            self._scales = record["scales"]
            (self.out / "calibration.json").write_text(path.read_text())
        return self._scales

    def capture_validation_probe(self, batch):
        """Eight source validation episodes, first 128 response tokens (old audit limits)."""
        t = self.trainer
        target = self.shared / "frozen_probe.pt"
        if target.exists() or t.global_steps != self.pilot["start_step"] or self.pilot["arm"] != "L":
            return
        seen, rows = set(), []
        for i in range(len(batch)):
            traj = str(batch.non_tensor_batch["traj_uid"][i])
            if traj not in seen and batch.batch["attention_mask"][i, -batch.batch["responses"].shape[-1]:].any():
                rows.append(i)
                seen.add(traj)
                if len(rows) == 8:
                    break
        if len(rows) != 8:
            raise ValueError("Fixed 8-GPU probe needs eight real validation episodes")
        from verl import DataProto
        source = batch.select_idxs(rows)
        rlen = source.batch["responses"].shape[-1]
        cap = min(rlen, 128)
        tensors = {key: torch.cat((source.batch[key][:, :-rlen], source.batch[key][:, -rlen:][:, :cap]), -1).cpu()
                   for key in ("input_ids", "attention_mask", "position_ids")}
        tensors["responses"] = source.batch["responses"][:, :cap].cpu()
        probe = DataProto.from_dict(tensors=tensors, non_tensors=source.non_tensor_batch)
        texts, _ = privileged_texts(probe, t.tokenizer, t.skill_provider, t.es_cfg["teacher_source"])
        teacher = build_privileged_batch(probe, t.tokenizer, texts, int(t.config.data.max_prompt_length), int(t.es_cfg["max_hint_tokens"]))
        cfg = dict(topk=t.es_cfg["topk"], micro_batch_size=t.es_cfg["forward_micro_batch_size"], watch_token_ids=list(self.watch.values()))
        teacher.meta_info["es_distribution"] = cfg
        q = t.actor_rollout_wg.compute_es_distribution(teacher)
        tensors["es_support"] = q.batch["es_support"].cpu()
        record = dict(tensors=tensors, reference_logp=q.batch["es_logp"].cpu(), watch_ids=self.watch,
                      reference_watch=q.batch.get("es_watch_prob"), source_es_hash=self.pilot["source_es_hash"],
                      source_step=t.global_steps, phase="validation_diagnostic_only")
        hashes = dict(context=tensor_digest(tensors), teacher=tensor_digest({"logp": record["reference_logp"]}))
        record["hashes"] = hashes
        self.shared.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        torch.save(record, tmp)
        tmp.replace(target)

    def probe(self):
        from verl import DataProto
        t = self.trainer
        if self._probe_data is None:
            record = torch.load(self.shared / "frozen_probe.pt", map_location="cpu", weights_only=True)
            actual = dict(context=tensor_digest(record["tensors"]), teacher=tensor_digest({"logp": record["reference_logp"]}))
            if (record["source_es_hash"] != self.pilot["source_es_hash"] or record["hashes"] != actual
                    or record["watch_ids"] != self.watch or record["source_step"] != self.pilot["start_step"]
                    or record["phase"] != "validation_diagnostic_only"):
                raise ValueError("Frozen held-out context/teacher differs from the shared source")
            self._probe_data = record
        record = self._probe_data
        probe = DataProto.from_dict(tensors=record["tensors"], meta_info={"es_distribution": dict(
            topk=t.es_cfg["topk"], micro_batch_size=t.es_cfg["forward_micro_batch_size"], watch_token_ids=list(self.watch.values()))})
        # Only the current student is re-scored. The reference teacher is NEVER refreshed.
        p = t.actor_rollout_wg.compute_es_distribution(probe)
        d = divergences(p.batch["es_logp"], record["reference_logp"])[0].clamp_min(0)
        valid = probe.batch["attention_mask"][:, -probe.batch["responses"].shape[-1]:].bool()
        self.write("fixed_state_probes.jsonl", dict(step=t.global_steps, phase="heldout_no_grad", hashes=record["hashes"],
            tokens=[dict(row=i, position=j, h=float(p.batch["es_entropy"][i, j]), d=float(d[i, j]),
                         watches={key: dict(student=float(p.batch["es_watch_prob"][i, j, k]),
                                            teacher=float(record["reference_watch"][i, j, k]))
                                  for k, key in enumerate(self.watch)})
                    for i, j in valid.nonzero().tolist()]))

    def training_features(self, batch, features, metrics):
        t = self.trainer
        if t.global_steps == self.pilot["start_step"] + 1:
            order = torch.as_tensor(batch.non_tensor_batch["es_original_row"], device=batch.batch["input_ids"].device).argsort()
            real = ~torch.as_tensor(batch.non_tensor_batch["es_padding"], device=order.device).bool()
            ids = order[real[order]]
            fingerprint = tensor_digest({key: batch.batch[key][ids] for key in ("input_ids", "responses", "response_mask")})
            (self.out / "first_rollout.json").write_text(json.dumps(dict(step=t.global_steps, hash=fingerprint)))
        if t.global_steps % int(t.config.trainer.test_freq) != 0 and t.global_steps != self.pilot["start_step"] + 1:
            return
        valid = batch.batch["response_mask"].bool()
        # Sample is explicitly bounded; population quadrant counts above use ALL tokens.
        rows = valid.any(-1).nonzero().flatten().tolist()[:8]
        tokens = []
        for i in rows:
            for j in valid[i].nonzero().flatten().tolist()[:128]:
                row = {key: (bool(value[i, j]) if key == "success" else float(value[i, j])) for key, value in features.items()}
                row.update(row=i, position=j, traj_uid=str(batch.non_tensor_batch["traj_uid"][i]))
                tokens.append(row)
        self.write("state_features.jsonl", dict(step=t.global_steps, phase="train_pre_update", sample="first 8 real rows, first 128 valid tokens",
                                                metrics={k: v for k, v in metrics.items() if k.startswith("es_state/")}, tokens=tokens))
