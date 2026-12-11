"""Strict source-inherited 4B experiment contract, without GPU imports."""
import copy
from pathlib import Path

from es_opd.causal import digest, normalized_es, validate_source

ARMS = ("L", "B1", "B2", "B3", "B4", "P")


def validate_state_source(config, state):
    validate_source(config, state, model_name="Qwen3-4B")
    es = normalized_es(config["algorithm"]["es_opd"])
    if (es.get("state_pilot") or es["successful_episodes_only"] or es["use_gap_gate"]
            or es["use_intensity"] or not es["use_divergence_axis"] or es["granularity"] != "token"
            or es["routing_divergence"] != "fkl" or es["aux_normalization"] != "weight_sum"
            or not es["reuse_distribution_forward"] or es["alpha_source"] != "student"
            or config["actor_rollout_ref"]["actor"]["entropy_coeff"] != 0):
        raise ValueError("Use the original fkl_route_v2 4B source (no success-only/gap/entropy bonus)")


def state_config(saved, source, output, arm, stop_step, shared):
    if arm not in ARMS:
        raise ValueError(f"Unknown state arm: {arm}")
    source, output, shared = map(lambda p: Path(p).resolve(), (source, output, shared))
    start = int(source.name.removeprefix("global_step_"))
    if not start < stop_step <= saved["trainer"]["total_training_steps"]:
        raise ValueError("Stop must follow the source and stay within the original LR horizon")
    cfg = copy.deepcopy(saved)
    es = cfg["algorithm"]["es_opd"] = normalized_es(cfg["algorithm"]["es_opd"])
    es["state_pilot"] = dict(version=1, arm=arm, source=str(source),
        source_es_hash=digest(normalized_es(saved["algorithm"]["es_opd"])),
        start_step=start, stop_step=stop_step, shared=str(shared))
    cfg["trainer"].update(default_local_dir=str(output), experiment_name=f"esopd_state_4b_{arm}",
        resume_mode="resume_path", resume_from_path=str(source), del_local_ckpt_after_load=False,
        val_before_train=True, max_actor_ckpt_to_keep=2)
    # Saving serially limits transient host RAM; this changes no training math.
    cfg["actor_rollout_ref"]["actor"].setdefault("checkpoint", {})["serial_rank_saves"] = True
    return cfg


def validate_state_arm(config, saved):
    pilot = config["algorithm"]["es_opd"]["state_pilot"]
    expected = state_config(saved, pilot["source"], config["trainer"]["default_local_dir"],
                            pilot["arm"], pilot["stop_step"], pilot["shared"])
    if config != expected:
        raise ValueError("State pilot differs beyond the declared router/diagnostics/storage settings")


def allow_state_restore(checkpoint_es, target_es, resume_mode, resume_path):
    pilot = target_es.get("state_pilot")
    if not pilot or pilot.get("version") != 1 or pilot.get("arm") not in ARMS:
        return False
    target = normalized_es(target_es)
    target.pop("state_pilot")
    source = normalized_es(checkpoint_es)
    return (resume_mode == "resume_path" and Path(resume_path).resolve() == Path(pilot["source"]).resolve()
            and digest(source) == pilot["source_es_hash"] and source == target)
