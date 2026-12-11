"""SDAR trainer extension: joint GRPO+ES-OPD, no second optimizer step."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from omegaconf import OmegaConf

from agent_system.multi_turn_rollout import adjust_batch
from es_opd.core import EntropySchedule, blend_route_with_uniform, build_routes, keep_successful_episodes, late_stage_progress
from es_opd.health import ValidationHealth
from es_opd.teacher import build_privileged_batch, privileged_texts
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
from verl.trainer.ppo.ray_trainer import compute_response_mask
from verl.trainer.ppo.skillsd_ray_trainer import SkillSDRayTrainer


class ESOPDRayTrainer(SkillSDRayTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.es_cfg = OmegaConf.to_container(self.config.algorithm.es_opd, resolve=True)
        self.es_schedule = EntropySchedule()
        self.es_health = ValidationHealth()
        self._es_forward_cache = None
        self._causal_audit = None
        self._state_audit = None
        self._state_pending = None
        self._feedback = None
        self._belief_route = None
        if self.es_cfg.get("belief_route"):
            from es_opd.belief_runtime import EnvironmentBeliefRoute
            self._belief_route = EnvironmentBeliefRoute(self)
        if self.es_cfg.get("feedback_pilot"):
            from es_opd.feedback_runtime import FeedbackPilot
            self._feedback = FeedbackPilot(self)
        if self.es_cfg.get("causal_pilot"):
            from es_opd.causal_audit import CausalAudit
            self._causal_audit = CausalAudit(self)
        if self.es_cfg.get("state_pilot"):
            from es_opd.state_audit import StateAudit
            self._state_audit = StateAudit(self)

    def _prepare_rollout_batch(self, batch, metrics):
        self._es_forward_cache = None
        self._state_pending = None
        real = len(batch)
        if getattr(self, "_causal_audit", None):
            metrics.update(self._causal_audit.responses(batch, "train"))
        if getattr(self, "_state_audit", None):
            metrics.update(self._state_audit.responses(batch, "train"))
        batch.non_tensor_batch["es_original_row"] = np.arange(real)
        batch = adjust_batch(self.config, batch)
        pad = np.arange(len(batch)) >= real
        batch.non_tensor_batch["es_padding"] = pad
        rlen = batch.batch["responses"].shape[-1]
        if "loss_mask" not in batch.batch:
            batch.batch["loss_mask"] = batch.batch["attention_mask"].clone()
        batch.batch["loss_mask"][torch.as_tensor(pad), -rlen:] = 0
        batch.batch["response_mask"] = compute_response_mask(batch) * batch.batch["loss_mask"][:, -rlen:]
        metrics["es_opd/padding_ratio"] = float(pad.mean())
        metrics["es_opd/padding_loss_masked"] = 1.0
        return batch

    def _collect_distributions(self, batch):
        if getattr(self, "_feedback", None):
            return self._feedback.score(batch)
        texts, metrics = privileged_texts(batch, self.tokenizer, self.skill_provider, self.es_cfg["teacher_source"])
        teacher = build_privileged_batch(batch, self.tokenizer, texts,
                                        int(self.config.data.max_prompt_length), int(self.es_cfg["max_hint_tokens"]))
        dist_cfg = {"topk": self.es_cfg["topk"], "micro_batch_size": self.es_cfg["forward_micro_batch_size"]}
        if self._causal_audit and self.global_steps % self.es_cfg["causal_pilot"]["probe_interval"] == 0:
            dist_cfg["watch_token_ids"] = list(self._causal_audit.watch.values())
        teacher.meta_info["es_distribution"] = dist_cfg
        started = perf_counter()
        q = self.actor_rollout_wg.compute_es_distribution(teacher)
        metrics["es_opd/teacher_forward_seconds"] = perf_counter() - started
        batch.batch["es_support"] = q.batch["es_support"]
        batch.meta_info["es_distribution"] = dist_cfg
        if self.es_cfg.get("state_pilot"):
            batch.meta_info["es_distribution"] = {**dist_cfg, "student_topk": True}
        started = perf_counter()
        p = self.actor_rollout_wg.compute_es_distribution(batch)
        metrics["es_opd/student_forward_seconds"] = perf_counter() - started
        if self.es_cfg.get("state_pilot"):
            # q -> p -> q_on_student_K, all before the optimizer update. Keep
            # original teacher support/logp intact for the unchanged FKL loss.
            teacher.batch["es_support"] = p.batch.pop("es_student_support")
            teacher.meta_info["es_distribution"] = {k: v for k, v in dist_cfg.items() if k != "watch_token_ids"}
            started = perf_counter()
            q_on_student = self.actor_rollout_wg.compute_es_distribution(teacher)
            p.batch["es_compatibility_log"] = q_on_student.batch["es_logp"][..., :-1].logsumexp(-1)
            metrics["es_state/compatibility_forward_seconds"] = perf_counter() - started
        return q, p, metrics

    def _compute_old_log_probs(self, batch):
        if self.es_cfg["method"] != "es_opd" or not self.es_cfg.get("reuse_distribution_forward", False):
            return self.actor_rollout_wg.compute_log_prob(batch)
        from verl import DataProto
        # No intervening update: this forward is also the exact old-policy pass.
        q, p, metrics = self._collect_distributions(batch)
        self._es_forward_cache = (q, p, metrics)
        return DataProto.from_dict(tensors={"old_log_probs": p.batch["es_sample_logp"],
                                            "entropys": p.batch["es_entropy"]},
                                   meta_info={"temperature": self.config.actor_rollout_ref.rollout.temperature})

    def _get_training_teacher_log_probs(self, batch):
        method = self.es_cfg["method"]
        if method == "grpo":
            return batch.batch["old_log_probs"].detach(), {"es_opd/enabled": 0.0}
        if method == "sdar" and self.es_cfg.get("sdar_teacher", "legacy") == "legacy":
            return super()._get_training_teacher_log_probs(batch)
        if method == "sdar":
            texts, metrics = privileged_texts(batch, self.tokenizer, self.skill_provider, self.es_cfg["teacher_source"])
            teacher = build_privileged_batch(batch, self.tokenizer, texts,
                                             int(self.config.data.max_prompt_length), int(self.es_cfg["max_hint_tokens"]))
            result = self.actor_rollout_wg.compute_log_prob(teacher)
            return result.batch["old_log_probs"], metrics
        if self._es_forward_cache is not None:
            q, p, metrics = self._es_forward_cache
            self._es_forward_cache = None
        else:
            q, p, metrics = self._collect_distributions(batch)
        if getattr(self, "_feedback", None):
            return self._feedback.training(batch, q, p, metrics)
        if self.es_cfg.get("state_pilot"):
            # Outcomes are known now, but group advantages/padding still need
            # repair. Cache frozen distributions, never finalize routes early.
            self._state_pending = (q, p)
            return q.batch["es_sample_logp"], metrics
        mask = batch.batch["response_mask"].bool()
        gap = q.batch["es_sample_logp"] - batch.batch["old_log_probs"]
        weights, alpha, zone, route_metrics = build_routes(p.batch["es_entropy"], p.batch["es_logp"],
                                                          q.batch["es_logp"], gap, mask, self.es_cfg,
                                                          teacher_entropy=q.batch["es_entropy"])
        if self.es_cfg.get("successful_episodes_only", False):
            if "es_episode_success" not in batch.non_tensor_batch:
                raise ValueError("ES-OPD success gate requires es_episode_success rollout metadata")
            success = torch.as_tensor(np.asarray(batch.non_tensor_batch["es_episode_success"], dtype=bool),
                                      device=mask.device)
            weights = keep_successful_episodes(weights, mask, success)
            valid_count = mask.sum().clamp_min(1)
            route_metrics["es_opd/successful_token_ratio"] = float((mask & success[:, None]).sum() / valid_count)
            route_metrics["es_opd/active_ratio"] = float(((weights > 0) & mask).sum() / valid_count)
            route_metrics["es_opd/weight_mean"] = float(weights.sum() / valid_count)
            for i in range(1, 5):
                region = zone == i
                route_metrics[f"es_opd/q{i}_weight"] = float(weights[region].sum() / region.sum().clamp_min(1))
        late_mode = self.es_cfg.get("late_stage_mode", "none")
        if late_mode != "none":
            progress = late_stage_progress(self.global_steps, self.es_cfg["late_stage_start"],
                                           self.es_cfg["late_stage_end"])
            route_metrics["es_opd/late_stage_progress"] = progress
            if late_mode == "route_to_uniform":
                route_metrics["es_opd/route_active_ratio"] = route_metrics["es_opd/active_ratio"]
                route_metrics["es_opd/route_weight_mean"] = route_metrics["es_opd/weight_mean"]
                weights = blend_route_with_uniform(weights, mask, progress)
                valid_count = mask.sum().clamp_min(1)
                route_metrics["es_opd/active_ratio"] = float(((weights > 0) & mask).sum() / valid_count)
                route_metrics["es_opd/weight_mean"] = float(weights.sum() / valid_count)
                for i in range(1, 5):
                    region = zone == i
                    route_metrics[f"es_opd/q{i}_weight"] = float(weights[region].sum() / region.sum().clamp_min(1))
        if getattr(self, "_belief_route", None):
            weights = self._belief_route.apply(batch, weights, metrics, token_state={
                'entropy': p.batch['es_entropy'], 'student_logp': p.batch['es_logp'],
                'teacher_logp': q.batch['es_logp']})
        batch.batch["es_teacher_logp"] = q.batch["es_logp"].detach()
        batch.batch["es_weights"], batch.batch["es_alpha"], batch.batch["es_zone"] = weights, alpha, zone
        if getattr(self, "_causal_audit", None) and "es_watch_prob" in q.batch:
            self._causal_audit.training_teacher(batch, q, p, weights, zone)
        entropy = float((p.batch["es_entropy"] * mask).sum() / mask.sum().clamp_min(1))
        metrics.update(self.es_schedule.update(entropy, self.global_steps, self.es_cfg))
        if late_mode == "coef_decay":
            self.es_schedule.coefficient *= 1 - progress
            metrics["es_opd/coef"] = self.es_schedule.coefficient
        metrics.update(route_metrics)
        batch.meta_info["es_opd_coef"] = self.es_schedule.coefficient
        if self.es_cfg.get("scienceworld_audit", False):
            from es_opd.scienceworld_audit import record_actions
            metrics.update(record_actions(self, batch, "train", q, p, weights))
        metrics["es_opd/enabled"] = 1.0
        # One driver JSON per iteration: unrounded, globally aggregated routing.
        path = Path(self.config.trainer.default_local_dir) / "es_opd_metrics.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps({"step": self.global_steps, **metrics}) + "\n")
        return q.batch["es_sample_logp"], metrics

    def _after_advantages(self, batch, metrics):
        # Same existing GRPO estimator, with transport copies removed from its
        # group statistics. This correction also applies to our two baselines.
        keep = np.flatnonzero(~batch.non_tensor_batch["es_padding"])
        idx = torch.as_tensor(keep, device=batch.batch["token_level_rewards"].device)
        adv, ret = compute_grpo_outcome_advantage(
            token_level_rewards=batch.batch["token_level_rewards"][idx],
            response_mask=batch.batch["response_mask"][idx],
            index=batch.non_tensor_batch["uid"][keep], traj_index=batch.non_tensor_batch["traj_uid"][keep],
            norm_adv_by_std_in_grpo=self.config.algorithm.get("norm_adv_by_std_in_grpo", True))
        for key, val in (("advantages", adv), ("returns", ret)):
            batch.batch[key] = torch.zeros_like(batch.batch[key])
            batch.batch[key][idx] = val
        metrics["es_opd/padding_advantage_repaired"] = 1.0
        if getattr(self, "_belief_route", None):
            self._belief_route.advantages(batch, metrics)
        if getattr(self, "es_cfg", {}).get("state_pilot"):
            self._finalize_state_routes(batch, metrics)
        return batch

    def _finalize_state_routes(self, batch, metrics):
        from es_opd.state_router import state_routes
        if self._state_pending is None:
            raise RuntimeError("State routes require frozen teacher/student distributions before advantages")
        q, p = self._state_pending
        self._state_pending = None
        mask = batch.batch["response_mask"].bool()
        scales = self._state_audit.calibration(batch, q, p)
        weights, alpha, zone, route_metrics, features = state_routes(
            p.batch["es_entropy"], p.batch["es_logp"], q.batch["es_logp"],
            q.batch["es_sample_logp"] - batch.batch["old_log_probs"], p.batch["es_compatibility_log"],
            mask, batch.batch["advantages"], batch.non_tensor_batch, self.es_cfg, scales,
            self.global_steps, self.config.env.seed)
        batch.batch["es_teacher_logp"] = q.batch["es_logp"].detach()
        batch.batch["es_weights"], batch.batch["es_alpha"], batch.batch["es_zone"] = weights, alpha, zone
        entropy = float(p.batch["es_entropy"][mask].mean())
        metrics.update(self.es_schedule.update(entropy, self.global_steps, self.es_cfg))
        metrics.update(route_metrics)
        metrics["es_opd/enabled"] = 1.0
        batch.meta_info["es_opd_coef"] = self.es_schedule.coefficient
        self._state_audit.training_features(batch, features, metrics)
        self._state_audit.write("es_opd_metrics.jsonl", {"step": self.global_steps, **metrics})

    def _save_checkpoint(self):
        # Write scheduler first; upstream publishes the latest-checkpoint marker last.
        folder = Path(self.config.trainer.default_local_dir) / f"global_step_{self.global_steps}"
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / "es_opd_state.json.tmp"
        tmp.write_text(json.dumps({"schedule": self.es_schedule.state_dict(),
                                   "health": self.es_health.state_dict(), "config": self.es_cfg}, indent=2))
        tmp.replace(folder / "es_opd_state.json")
        super()._save_checkpoint()

    def _record_iteration_metrics(self, metrics):
        if self._causal_audit and self.global_steps % self.es_cfg["causal_pilot"]["probe_interval"] == 0:
            self._causal_audit.probe()
        if self._state_audit and (self.global_steps % int(self.config.trainer.test_freq) == 0
                                 or self.global_steps == self.es_cfg["state_pilot"]["stop_step"]):
            self._state_audit.probe()
        path = Path(self.config.trainer.default_local_dir) / "iteration_metrics.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps({"step": self.global_steps, **metrics}, default=float) + "\n")

    def _record_initial_validation(self, metrics):
        if getattr(self, "_belief_route", None):
            (Path(self.config.trainer.default_local_dir) / "initial_validation.json").write_text(
                json.dumps({"step": self.global_steps, **metrics}, default=float))
        if self._feedback:
            self._feedback.finish_validation(metrics)
        if self._causal_audit:
            self._causal_audit.probe()
            path = Path(self.config.trainer.default_local_dir) / "initial_validation.json"
            path.write_text(json.dumps({"step": self.global_steps, **metrics}, default=float))
        if self._state_audit:
            self._state_audit.probe()
            path = Path(self.config.trainer.default_local_dir) / "initial_validation.json"
            path.write_text(json.dumps({"step": self.global_steps, **metrics}, default=float))
            if metrics.get("val/success_rate", 0) <= 0:
                raise ValueError("Selected 4B source has zero initial success; choose a healthy Route checkpoint")

    def _audit_validation_batch(self, batch):
        if self._feedback:
            self._feedback.validation(batch)
        if self.es_cfg.get("scienceworld_audit", False):
            from es_opd.scienceworld_audit import record_actions
            record_actions(self, batch, "val")
        if self._causal_audit:
            self._causal_audit.responses(batch, "val")
        if self._state_audit:
            self._state_audit.responses(batch, "val")
            self._state_audit.capture_validation_probe(batch)

    def _after_validation(self, step, val_metrics):
        score = val_metrics.get("val/success_rate")
        if score is None:
            return {}
        try:
            return self.es_health.observe(step, score, self.es_cfg)
        except RuntimeError as exc:
            path = Path(self.config.trainer.default_local_dir) / "collapse_alert.json"
            path.write_text(json.dumps({"step": step, "score": float(score),
                                        "health": self.es_health.state_dict(),
                                        "reason": str(exc)}, indent=2))
            raise

    def _load_checkpoint(self):
        result = super()._load_checkpoint()
        if self.global_steps > 0 and self.es_cfg["method"] == "es_opd":
            folder = (Path(self.config.trainer.resume_from_path) if self.config.trainer.resume_mode == "resume_path"
                      else Path(self.config.trainer.default_local_dir) / f"global_step_{self.global_steps}")
            state = json.loads((folder / "es_opd_state.json").read_text())
            checkpoint_cfg = state["config"]
            # New optional late-stage fields do not invalidate a v2 checkpoint.
            # A changed late-stage experiment still fails the exact comparison.
            for key, default in (("late_stage_mode", "none"), ("late_stage_start", 80),
                                 ("late_stage_end", 130), ("allow_late_stage_fork", False),
                                 ("successful_episodes_only", False), ("abort_on_collapse", False),
                                 ("collapse_min_best", .5), ("collapse_max_current", .1),
                                 ("collapse_patience", 2)):
                checkpoint_cfg.setdefault(key, default)
            if checkpoint_cfg != self.es_cfg:
                late_keys = {"late_stage_mode", "late_stage_start", "late_stage_end", "allow_late_stage_fork"}
                source_base = {k: v for k, v in checkpoint_cfg.items() if k not in late_keys}
                target_base = {k: v for k, v in self.es_cfg.items() if k not in late_keys}
                allowed_fork = (self.es_cfg.get("allow_late_stage_fork", False)
                                and self.config.trainer.resume_mode == "resume_path"
                                and checkpoint_cfg["late_stage_mode"] == "none"
                                and self.es_cfg["late_stage_mode"] in {"route_to_uniform", "coef_decay"}
                                and source_base == target_base)
                if not allowed_fork and self.es_cfg.get("causal_pilot"):
                    from es_opd.causal import allow_causal_restore
                    allowed_fork = allow_causal_restore(checkpoint_cfg, self.es_cfg,
                                                        self.config.trainer.resume_mode,
                                                        self.config.trainer.resume_from_path)
                if not allowed_fork and self.es_cfg.get("state_pilot"):
                    from es_opd.state_pilot import allow_state_restore
                    allowed_fork = allow_state_restore(checkpoint_cfg, self.es_cfg,
                                                       self.config.trainer.resume_mode,
                                                       self.config.trainer.resume_from_path)
                if not allowed_fork:
                    raise ValueError("ES-OPD config differs from checkpoint; use a new run for changed ablations")
            self.es_schedule = EntropySchedule(**state["schedule"])
            self.es_health = ValidationHealth(**state.get("health", {}))
            if self.es_schedule.step != self.global_steps:
                raise ValueError("Checkpoint and entropy schedule have different steps")
        return result
