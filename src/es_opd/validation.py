"""Fail early on unsupported configurations instead of silently changing method."""

import math


def validate_config(config):
    cfg = config.algorithm.es_opd
    if cfg.get('belief_route'):
        from es_opd.belief_routes import validate_belief_config
        validate_belief_config(config)
    actor = config.actor_rollout_ref.actor
    rollout = config.actor_rollout_ref.rollout
    if rollout.name == "vllm" and rollout.free_cache_engine and not rollout.enforce_eager:
        raise ValueError("This SDAR vLLM backend requires enforce_eager=True when free_cache_engine=True; "
                         "set actor_rollout_ref.rollout.enforce_eager=True")
    if cfg.method not in {"es_opd", "grpo", "sdar"}:
        raise ValueError("method must be es_opd, grpo or sdar")
    if config.algorithm.adv_estimator != "grpo":
        raise ValueError("This ES-OPD implementation preserves the GRPO backbone; use adv_estimator=grpo")
    if actor.strategy not in {"fsdp", "fsdp2"}:
        raise ValueError("ES-OPD distribution RPC currently supports FSDP/FSDP2")
    if actor.loss_agg_mode != "token-mean" or actor.use_dynamic_bsz:
        raise ValueError("Use token-mean and use_dynamic_bsz=False for exact auxiliary normalization")
    if actor.ulysses_sequence_parallel_size != 1 or config.actor_rollout_ref.model.use_fused_kernels:
        raise ValueError("Use non-fused logits and Ulysses SP=1")
    if config.actor_rollout_ref.model.get("lora_rank", 0) > 0:
        raise ValueError("ES-OPD's validated configuration is full-parameter training (lora_rank=0)")
    if cfg.teacher_source not in {"skills", "peer", "outcome"}:
        raise ValueError("Select a privileged-context teacher: skills, peer or outcome")
    if not isinstance(cfg.get("successful_episodes_only", False), bool):
        raise ValueError("successful_episodes_only must be a boolean")
    if not isinstance(cfg.get("abort_on_collapse", False), bool):
        raise ValueError("abort_on_collapse must be a boolean")
    if not 0 <= cfg.get("collapse_max_current", .1) < cfg.get("collapse_min_best", .5) <= 1:
        raise ValueError("Require 0 <= collapse_max_current < collapse_min_best <= 1")
    if cfg.get("collapse_patience", 2) < 1:
        raise ValueError("collapse_patience must be positive")
    if cfg.sdar_teacher not in {"legacy", "matched"}:
        raise ValueError("sdar_teacher must be legacy or matched")
    if not 0 <= cfg.alpha_min <= cfg.alpha_max <= 1:
        raise ValueError("Require 0 <= alpha_min <= alpha_max <= 1")
    if cfg.alpha_slope < 0 or not 0 <= cfg.fixed_alpha <= 1:
        raise ValueError("alpha_slope must be nonnegative and fixed_alpha in [0,1]")
    for key in ("coef", "gap_beta", "selection_sharpness", "intensity_sharpness", "q1_weight", "q2_weight", "q3_weight", "divergence_floor"):
        if not math.isfinite(float(cfg[key])) or cfg[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if not 0 <= cfg.entropy_threshold <= 1 or not 0 <= cfg.divergence_threshold <= 1:
        raise ValueError("Routing thresholds must lie in [0,1]")
    if cfg.topk < 1 or cfg.forward_micro_batch_size < 1:
        raise ValueError("topk and forward_micro_batch_size must be positive")
    if cfg.schedule not in {"entropy", "fixed"} or not 0 <= cfg.ema_decay < 1 or cfg.delta_scale <= 0:
        raise ValueError("Invalid entropy schedule")
    if any(type(cfg.get(key, 0)) is not int or cfg.get(key, 0) < 0
           for key in ("aux_warmup_steps", "aux_ramp_steps")):
        raise ValueError("Auxiliary warmup/ramp must be nonnegative integer steps")
    if cfg.get("scienceworld_audit", False) and config.env.env_name != "scienceworld":
        raise ValueError("ScienceWorld diagnostics require the ScienceWorld environment")
    if cfg.divergence not in {"ab", "fkl", "rkl", "jsd"}:
        raise ValueError("Invalid training divergence")
    if cfg.routing_divergence not in {"fkl", "rkl", "jsd"}:
        raise ValueError("Invalid routing divergence")
    if cfg.granularity not in {"token", "turn"} or cfg.routing not in {"quadrant", "uniform", "soft_or"}:
        raise ValueError("Invalid granularity or routing mode")
    if cfg.alpha_source not in {"student", "teacher"}:
        raise ValueError("alpha_source must be student or teacher")
    if cfg.max_hint_tokens < 1 or config.data.max_prompt_length <= cfg.max_hint_tokens + 16:
        raise ValueError("Teacher prompt must leave room for hint and student history")
    if cfg.get("aux_normalization", "valid_tokens") not in {"valid_tokens", "weight_sum"}:
        raise ValueError("aux_normalization must be valid_tokens or weight_sum")
    late_mode = cfg.get("late_stage_mode", "none")
    if late_mode not in {"none", "route_to_uniform", "coef_decay"}:
        raise ValueError("late_stage_mode must be none, route_to_uniform or coef_decay")
    if late_mode != "none":
        if cfg.get("aux_warmup_steps", 0) or cfg.get("aux_ramp_steps", 0):
            raise ValueError("Do not combine auxiliary warmup with a late-stage intervention")
        if cfg.get("successful_episodes_only", False):
            raise ValueError("Success-only distillation cannot be blended with the late-stage uniform objective")
        start, end = cfg.late_stage_start, cfg.late_stage_end
        if (not isinstance(start, int) or not isinstance(end, int) or
                not 0 < start < end):
            raise ValueError("Require integer 0 < late_stage_start < late_stage_end")
        if cfg.method != "es_opd" or cfg.routing != "quadrant" or cfg.schedule != "fixed" or cfg.aux_normalization != "weight_sum":
            raise ValueError("Late-stage experiments require fixed-schedule quadrant ES-OPD with weight_sum normalization")
    if cfg.get("allow_late_stage_fork", False):
        if late_mode == "none" or config.trainer.resume_mode != "resume_path" or not config.trainer.resume_from_path:
            raise ValueError("Late-stage fork requires an explicit route checkpoint and a late-stage preset")
    if cfg.get("state_pilot"):
        from es_opd.state_pilot import ARMS
        pilot = cfg.state_pilot
        if (pilot.version != 1 or pilot.arm not in ARMS or cfg.get("causal_pilot")
                or late_mode != "none" or cfg.get("successful_episodes_only", False)
                or cfg.method != "es_opd" or cfg.routing != "quadrant" or cfg.divergence != "fkl"
                or cfg.schedule != "fixed" or cfg.aux_normalization != "weight_sum"
                or cfg.granularity != "token" or not cfg.reuse_distribution_forward):
            raise ValueError("State pilot must use the unchanged FKL Route v2 backbone without other interventions")
    if cfg.get("feedback_pilot"):
        pilot = cfg.feedback_pilot
        if (pilot.version != 1 or pilot.mode not in {"audit", "train"}
                or pilot.arm not in {"P0", "P1", "P2", "P3", "P4"}
                or cfg.get("causal_pilot") or cfg.get("state_pilot")
                or cfg.method != "es_opd" or cfg.teacher_source != "skills"
                or cfg.divergence != "fkl" or cfg.schedule != "fixed"
                or not cfg.reuse_distribution_forward or not cfg.policy_global_token_mean
                or cfg.get("successful_episodes_only", False) or late_mode != "none"
                or cfg.get("aux_warmup_steps", 0) or cfg.get("aux_ramp_steps", 0)
                or config.trainer.resume_mode != "disable"):
            raise ValueError("Feedback pilot requires a fresh fixed-FKL matched-skills backbone without other interventions")
        if pilot.mode == "train" and config.env.env_name not in {"search", "scienceworld"}:
            raise ValueError("First feedback training pilot supports Search/ScienceWorld only")
        if pilot.mode == "audit" and (not config.trainer.get("val_only", False)
                or config.env.rollout.n != 1 or config.data.train_batch_size != 16
                or config.data.val_batch_size != 16):
            raise ValueError("Signal audit uses exactly sixteen training-side environments and no optimizer updates")
        for name in ("observation_slot", "skills_tokens", "observation_tokens", "observation_turns", "record_turns"):
            if type(pilot[name]) is not int or pilot[name] < 1:
                raise ValueError("Invalid feedback token/turn budget: " + name)
        if not 0 <= pilot.obs_coef <= .05 or not 0 < pilot.gate_mean <= 1 or not 0 < pilot.obs_clip < 1:
            raise ValueError("Invalid feedback loss or allocation budget")
    if config.env.alfworld.get("fixed_eval", False):
        if config.env.env_name != "alfworld/AlfredTWEnv":
            raise ValueError("Fixed ALFWorld panel requires the text environment")
        if config.actor_rollout_ref.rollout.val_kwargs.do_sample or config.actor_rollout_ref.rollout.val_kwargs.n != 1:
            raise ValueError("Fixed-panel protocol requires greedy evaluation and val_kwargs.n=1")


def configure_preset(cfg, preset):
    """Named ablations change only their documented factor."""
    patches = {
        "full": {}, "grpo": {"method": "grpo"}, "sdar": {"method": "sdar"},
        "sdar_matched": {"method": "sdar", "sdar_teacher": "matched"},
        "no_intensity": {"use_intensity": False},
        "no_divergence_axis": {"use_divergence_axis": False},
        "no_gap_gate": {"use_gap_gate": False},
        "fixed_alpha": {"adaptive_alpha": False},
        "teacher_alpha": {"alpha_source": "teacher"},
        "fixed_schedule": {"schedule": "fixed"},
        "uniform": {"routing": "uniform"},
        "soft_or": {"routing": "soft_or", "adaptive_alpha": False, "divergence": "rkl", "schedule": "fixed"},
        "fkl": {"divergence": "fkl"}, "rkl": {"divergence": "rkl"},
        "jsd": {"divergence": "jsd"}, "turn": {"granularity": "turn"},
        # v2 controlled sequence: identical coefficient/normalization/teacher.
        "fkl_uniform_v2": {"routing": "uniform", "divergence": "fkl", "schedule": "fixed", "coef": .001,
                           "aux_normalization": "weight_sum", "use_gap_gate": False, "use_intensity": False},
        "fkl_route_v2": {"routing": "quadrant", "divergence": "fkl", "schedule": "fixed", "coef": .001,
                         "aux_normalization": "weight_sum", "use_gap_gate": False, "use_intensity": False},
        # Recovery variant for Qwen3-8B: never distill failed episodes, and
        # downweight tokens the privileged teacher assigns low probability.
        "fkl_route_8b_stable": {"routing": "quadrant", "divergence": "fkl", "schedule": "fixed", "coef": .001,
                                 "aux_normalization": "weight_sum", "use_gap_gate": True,
                                 "use_intensity": False, "successful_episodes_only": True,
                                 "abort_on_collapse": True},
        "ab_route_v2": {"routing": "quadrant", "divergence": "ab", "schedule": "fixed", "coef": .001,
                        "aux_normalization": "weight_sum", "use_gap_gate": False, "use_intensity": False},
        # Only the late-stage intervention differs from fkl_route_v2.
        "fkl_route_to_uniform": {"routing": "quadrant", "divergence": "fkl", "schedule": "fixed", "coef": .001,
                                 "aux_normalization": "weight_sum", "use_gap_gate": False, "use_intensity": False,
                                 "late_stage_mode": "route_to_uniform"},
        "fkl_route_decay_coef": {"routing": "quadrant", "divergence": "fkl", "schedule": "fixed", "coef": .001,
                                 "aux_normalization": "weight_sum", "use_gap_gate": False, "use_intensity": False,
                                 "late_stage_mode": "coef_decay"},
    }
    if preset not in patches:
        raise ValueError(f"Unknown preset {preset}; choose from {list(patches)}")
    cfg.update(patches[preset])
    return cfg
