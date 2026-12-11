"""Use the ES-OPD update path with turn-level group advantages."""
from pathlib import Path

import math

import numpy as np
import torch
from es_opd.trainer import ESOPDRayTrainer
from es_opd.teacher import build_privileged_batch
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
from .collector import OnlineCollector
from .deepseek import DEFAULT_BASE_URL, DeepSeekBackend


class OnlineSearchTrainer(ESOPDRayTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.props_cfg = self.config.algorithm.props
        root = Path(self.config.trainer.default_local_dir)
        self.skill_backend = DeepSeekBackend(root, self.props_cfg.teacher_model, environment="SearchQA",
                                              base_url=self.props_cfg.teacher_base_url)
        self.props_sampling = {}
        self.traj_collector = OnlineCollector(self)
        self._check_panel(root)
        self.envs.envs.close()

    def _after_validation(self, step, val_metrics):
        extra = super()._after_validation(step, val_metrics)
        self._last_panel = (step, val_metrics)
        if step != self.total_training_steps and step % self.config.trainer.save_freq:
            self._save_managed(regular=False, final=False)
        return extra

    def _save_managed(self, *, regular, final):
        from .checkpoint_policy import save_managed
        step, metrics = getattr(self, '_last_panel', (None, None))
        save_managed(self, super()._save_checkpoint, metrics if step == self.global_steps else None,
                     regular=regular, final=final)

    def _save_checkpoint(self):
        self._save_managed(regular=self.global_steps % self.config.trainer.save_freq == 0,
                           final=self.global_steps == self.total_training_steps)

    def _get_training_teacher_log_probs(self,batch):
        mask=batch.batch['response_mask'].float()
        real=torch.as_tensor(~np.asarray(batch.non_tensor_batch['es_padding']),device=mask.device)
        gate = torch.as_tensor(np.asarray(batch.non_tensor_batch['props_gate'], dtype=np.float32), device=mask.device, dtype=mask.dtype)
        token_weights = torch.as_tensor(np.asarray(batch.non_tensor_batch['props_factor'], dtype=np.float32), device=mask.device, dtype=mask.dtype)
        weights = mask * (gate * token_weights * real)[:, None]
        batch.batch['es_weights']=weights
        # Only positive-weight turns contribute to the privileged target. Keep a
        # finite neutral distribution elsewhere for the dense actor loss.
        n, r = mask.shape
        k = int(self.es_cfg["topk"])
        active = torch.nonzero(weights.any(dim=1), as_tuple=True)[0]
        support = torch.zeros((n, r, k), dtype=torch.long, device=mask.device)
        target = torch.full((n, r, k + 1), -math.log(k + 1),
                            dtype=torch.float32, device=mask.device)
        teacher_lp = batch.batch["old_log_probs"].detach().clone()
        if active.numel():
            subset = batch.select(batch_keys=["input_ids", "attention_mask", "responses"],
                                  non_tensor_batch_keys=["props_hint"]).select_idxs(active)
            hint_limit = int(self.props_cfg.max_hint_tokens)
            response_length = subset.batch["responses"].shape[-1]
            base_prompt_length = int(subset.batch["attention_mask"][:, :-response_length].sum(-1).max())
            # Leave room for the skill while preserving the entire Base prompt.
            teacher = build_privileged_batch(
                subset, self.tokenizer, subset.non_tensor_batch["props_hint"],
                max(17, base_prompt_length) + hint_limit, hint_limit)
            teacher.batch["es_weights"] = weights[active]
            teacher.meta_info["es_distribution"] = {
                "topk": k, "micro_batch_size": int(self.es_cfg["forward_micro_batch_size"]),
                "weighted_targets_only": True,
            }
            padded, padding = pad_dataproto_to_divisor(teacher, self.actor_rollout_wg.world_size)
            scored = unpad_dataproto(self.actor_rollout_wg.compute_es_distribution(padded), padding)
            support[active] = scored.batch["es_support"]
            target[active] = scored.batch["es_logp"]
            teacher_lp[active] = torch.where(weights[active] > 0, scored.batch["es_sample_logp"],
                                             teacher_lp[active])
        batch.batch["es_support"] = support
        batch.batch["es_teacher_logp"] = target
        batch.batch['es_alpha']=torch.ones_like(mask)
        batch.batch['es_zone']=torch.ones_like(mask,dtype=torch.long)
        batch.meta_info['es_opd_coef']=float(self.props_cfg.distill_coef)
        self.es_schedule.step=self.global_steps
        self.es_schedule.coefficient=float(self.props_cfg.distill_coef)
        metrics = {'props/positive_weight_turns':float(active.numel()),
                   'props/distill_coef':float(self.props_cfg.distill_coef)}
        if active.numel():
            eligible = weights > 0
            gap = (teacher_lp - batch.batch["old_log_probs"].detach()).abs()[eligible].float()
            metrics['props/sample_logp_gap_abs_p95'] = float(torch.quantile(gap, 0.95))
            metrics['props/sample_logp_gap_abs_p99'] = float(torch.quantile(gap, 0.99))
            metrics['props/sample_logp_gap_abs_max'] = float(gap.max())
        return teacher_lp, metrics

    def _after_advantages(self, batch, metrics):
        mask = batch.batch['response_mask'].float()
        meta = batch.non_tensor_batch
        real_rows = ~np.asarray(meta['es_padding'])
        real = torch.as_tensor(real_rows, device=mask.device)
        # Share the baseline estimator, grouping by both task and rollout arm.
        # A turn without trainable response tokens cannot affect the statistics.
        trainable = real_rows & mask.any(dim=-1).cpu().numpy()
        advantages = torch.zeros_like(mask)
        algorithm = self.config.algorithm
        for arm in ('base', 'guided'):
            keep = np.flatnonzero(trainable & (meta['props_branch'] == arm))
            task_ids = meta['uid'][keep]
            idx = torch.as_tensor(keep, device=mask.device)
            turn_rewards = batch.batch['token_level_rewards'][idx]
            advantages[idx], _ = compute_grpo_outcome_advantage(
                token_level_rewards=turn_rewards,
                response_mask=mask[idx],
                index=task_ids,
                traj_index=meta['traj_uid'][keep],
                norm_adv_by_std_in_grpo=algorithm.norm_adv_by_std_in_grpo,
                compute_mean_std_cross_steps=algorithm.grpo_mean_std_cross_steps,
            )
            rewards_by_task = {}
            for task_id, reward in zip(task_ids, turn_rewards.sum(-1).tolist(), strict=True):
                rewards_by_task.setdefault(task_id, set()).add(reward)
            metrics[f'props/{arm}_flat_reward_tasks'] = float(
                sum(len(rewards) == 1 for rewards in rewards_by_task.values())
            )
        token_weights = torch.as_tensor(np.asarray(meta['props_factor'], dtype=np.float32), device=mask.device, dtype=mask.dtype)
        batch.batch['props_policy_weights'] = mask * (token_weights * real)[:, None]
        batch.batch['advantages'] = advantages
        batch.batch['returns'] = batch.batch['advantages'].clone()
        metrics['episode/valid_action_ratio'] = float(np.asarray(meta['is_action_valid'])[real_rows].mean())
        metrics.update({'props/' + key: float(value) for key, value in self.props_sampling.items()})
        return batch


    def _check_panel(self, root):
        import hashlib
        import json
        from collections import Counter

        manifest = json.loads((root.parent / "data/val497.manifest.json").read_text())
        if self.config.trainer.get("searchqa_eval_kind") == "full":
            expected = list(range(manifest["source_count"]))
            expected_counts = None
            expected_sha = manifest["source_sha256"]
        else:
            expected = manifest["task_ids"]
            expected_counts = manifest["by_data_source"]
            expected_sha = manifest["panel_sha256"]
        with Path(self.config.data.val_files).open("rb") as handle:
            actual_sha = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual_sha != expected_sha:
            raise ValueError("Evaluation parquet differs from the frozen manifest")
        rows = self.val_dataset.dataframe
        if [int(row["index"]) for row in rows["extra_info"]] != expected:
            raise ValueError("Validation must preserve all frozen row IDs in order")
        if expected_counts is not None and Counter(rows["data_source"]) != expected_counts:
            raise ValueError("The validation panel must contain exactly 71 tasks of each type")
