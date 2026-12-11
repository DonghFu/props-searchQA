"""Paper-based StepOPSD trainer with an independently refreshed stale teacher."""

from pprint import pprint
import os
import numpy as np
import ray
import torch
from tqdm import tqdm
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.ray_trainer import (RayPPOTrainer, _timer, apply_invalid_action_penalty,
    apply_kl_penalty, compute_advantage, compute_response_mask)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.step_opsd_utils import (action_token_mask, build_step_teacher_batch,
    compute_step_advantage)
from verl.utils.metric import reduce_metrics
from verl.utils.torch_functional import masked_mean
from verl.trainer.ppo.metric_utils import (compute_data_metrics, compute_throughout_metrics,
    compute_timing_metrics)
from agent_system.multi_turn_rollout import adjust_batch

class StepOPSDRayTrainer(RayPPOTrainer):
    """GRPO trainer with a stale hindsight teacher and step credit shaping."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.config.algorithm.step_opsd
        self.step_lambda_init = float(cfg.get("mix_lambda", .2))
        self.step_warmdown_steps = int(cfg.get("warmdown_steps", 50))
        self.step_clip_eps = float(cfg.get("clip_eps", .2))
        self.stale_refresh_steps = int(cfg.get("stale_refresh_steps", 10))
        if self.stale_refresh_steps < 1:
            raise ValueError("stale_refresh_steps must be positive")
        if self.config.trainer.save_freq != self.stale_refresh_steps:
            raise ValueError("StepOPSD checkpoint and stale refresh cadence must match")

    def _get_step_lambda(self, step):
        return self.step_lambda_init * max(0., 1. - (step - 1) / self.step_warmdown_steps)

    def fit(self):
        """
        The training loop of RLSD, extending the standard PPO/GRPO loop
        with teacher forward pass and token-level advantage computation.
        """
        from omegaconf import OmegaConf
        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self._load_checkpoint()
        if self.global_steps >= self.stale_refresh_steps and self._get_step_lambda(self.global_steps + 1) > 0:
            teacher_step = self.global_steps - self.global_steps % self.stale_refresh_steps
            teacher_dir = os.path.join(self.config.trainer.default_local_dir,
                                       f"global_step_{teacher_step}", "actor")
            print(f"Restoring StepOPSD stale teacher from {teacher_dir}", flush=True)
            self.teacher_policy_wg.load_stale_teacher_shard(teacher_dir)

        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="StepOPSD Training")
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
                if "multi_modal_data" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                if "env_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("env_kwargs")
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                is_last_step = self.global_steps >= self.total_training_steps
                current_lambda = self._get_step_lambda(self.global_steps)

                with _timer("step", timing_raw):
                    with _timer("gen", timing_raw):
                        gen_batch_output = self.traj_collector.multi_turn_loop(
                            gen_batch=gen_batch,
                            actor_rollout_wg=self.actor_rollout_wg,
                            envs=self.envs,
                            is_train=True,
                        )

                    del batch
                    batch = gen_batch_output

                    batch = adjust_batch(self.config, batch)
                    batch.batch["response_mask"] = compute_response_mask(batch)

                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with _timer("reward", timing_raw):
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # Compute student log probs (old_log_probs)
                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                    # ---- StepOPSD: stale teacher forward pass ----
                    if current_lambda > 0:
                        with _timer("teacher_forward", timing_raw):
                            teacher_log_probs = self._compute_teacher_log_probs(batch)
                            batch.batch["teacher_log_probs"] = teacher_log_probs

                    if self.use_reference_policy:
                        with _timer("ref", timing_raw):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor

                        print(f"{list(reward_extra_infos_dict.keys())=}")
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        if self.config.actor_rollout_ref.actor.get('use_invalid_action_penalty', True):
                            batch, invalid_metrics = apply_invalid_action_penalty(
                                batch,
                                invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef,
                            )
                            metrics.update(invalid_metrics)

                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # Compute standard GRPO sequence-level advantages
                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                            use_pf_ppo=self.config.algorithm.use_pf_ppo,
                            pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                            pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                            step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
                            gigpo_mode=self.config.algorithm.gigpo.mode,
                            gigpo_enable_similarity=self.config.algorithm.gigpo.enable_similarity,
                            gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
                        )

                        base_advantages = batch.batch["advantages"]
                        response_mask = batch.batch["response_mask"]
                        selected = (action_token_mask(batch, self.tokenizer, self.config.env.env_name)
                                    if current_lambda > 0 else torch.zeros_like(response_mask, dtype=torch.bool))
                        empty_action_batch = current_lambda > 0 and not bool(selected.any())
                        if empty_action_batch:
                            # Invalid/truncated actions are legitimate policy samples.
                            # With no executable span, Eq.(2)-(4) make no change to
                            # GRPO advantages; never substitute reasoning/prompt tokens.
                            print(
                                f"[stepopsd] step={self.global_steps}: no executable "
                                f"{self.config.env.env_name} spans; keeping GRPO advantages",
                                flush=True,
                            )
                        metrics["step_opsd/empty_action_batch"] = float(empty_action_batch)
                        # Ratios/gap below are measured only while shaping is
                        # active; zeros after warmdown are not failed alignment.
                        metrics["step_opsd/aux_active"] = float(current_lambda > 0)
                        metrics["step_opsd/action_row_ratio"] = selected.any(dim=-1).float().mean().item()
                        batch.batch["advantages"] = compute_step_advantage(
                            base_advantage=base_advantages,
                            student_log_probs=batch.batch["old_log_probs"],
                            teacher_log_probs=batch.batch.get("teacher_log_probs"),
                            response_mask=response_mask, action_mask=selected,
                            trajectory_ids=batch.non_tensor_batch["traj_uid"],
                            mix_lambda=current_lambda, clip_eps=self.step_clip_eps,
                        )
                        metrics["step_opsd/lambda"] = current_lambda
                        metrics["step_opsd/action_token_ratio"] = selected.sum().item() / max(response_mask.sum().item(), 1)
                        metrics["step_opsd/peer_ratio"] = self._peer_ratio if current_lambda > 0 else 0.
                        if current_lambda > 0 and selected.any():
                            gap = (batch.batch["teacher_log_probs"] - batch.batch["old_log_probs"]) * selected
                            metrics["step_opsd/action_gap_mean"] = masked_mean(gap, selected).item()
                        else:
                            metrics["step_opsd/action_gap_mean"] = 0.

                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with _timer("update_actor", timing_raw):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        with _timer("dump_rollout_generations", timing_raw):
                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                            )

                    test_start_step = self.config.trainer.get("test_start_step", 0)
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or (self.global_steps >= test_start_step and self.global_steps % self.config.trainer.test_freq == 0)):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()
                            if (self.global_steps % self.stale_refresh_steps == 0 and not is_last_step
                                    and self._get_step_lambda(self.global_steps + 1) > 0):
                                shard_dir = os.path.join(self.config.trainer.default_local_dir,
                                                         f"global_step_{self.global_steps}", "actor")
                                self.teacher_policy_wg.load_stale_teacher_shard(shard_dir)

                metrics.update({
                    "training/global_step": self.global_steps,
                    "training/epoch": epoch,
                })
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

    def _compute_teacher_log_probs(self, batch: DataProto) -> torch.Tensor:
        teacher_batch, self._peer_ratio = build_step_teacher_batch(
            batch, self.tokenizer, self.config.data.max_prompt_length,
            self.config.env.env_name)
        teacher_output = self.teacher_policy_wg.compute_ref_log_prob(teacher_batch)
        return teacher_output.batch["ref_log_prob"]
