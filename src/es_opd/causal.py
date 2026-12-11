"""Strict, stdlib-only configuration contract for the OPD x entropy pilot."""

import copy
import hashlib
import json
from pathlib import Path

ARMS = {"A": (0.0, 0.0), "B": (.001, 0.0), "C": (0.0, .005), "D": (.001, .005)}
ES_DEFAULTS = dict(late_stage_mode="none", late_stage_start=80, late_stage_end=130,
                   allow_late_stage_fork=False, successful_episodes_only=False,
                   abort_on_collapse=False, collapse_min_best=.5,
                   collapse_max_current=.1, collapse_patience=2)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def normalized_es(value):
    return {**ES_DEFAULTS, **copy.deepcopy(value)}


def checkpoint_inventory(source):
    source = Path(source).resolve()
    step = int(source.name.removeprefix("global_step_"))
    state = json.loads((source / "es_opd_state.json").read_text())
    if not source.name.startswith("global_step_") or step != state["schedule"]["step"]:
        raise ValueError("Checkpoint and ES schedule steps disagree")
    marker = source.parent / "latest_checkpointed_iteration.txt"
    if not marker.is_file() or int(marker.read_text().strip()) < step:
        raise ValueError("Checkpoint has no published completion marker; do not use a failed save")
    paths = [source / "data.pt", source / "es_opd_state.json"]
    paths += [source / "actor" / f"{kind}_world_size_8_rank_{rank}.pt"
              for kind in ("model", "optim", "extra_state") for rank in range(8)]
    inventory = []
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty checkpoint shard: {path}")
        stat = path.stat()
        inventory.append(dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns))
    return step, state, inventory


def validate_source(config, state, model_name="Qwen3-8B"):
    es = normalized_es(config["algorithm"]["es_opd"])
    if normalized_es(state["config"]) != es:
        raise ValueError("Saved resolved configuration differs from checkpoint ES state")
    if not (es["method"] == "es_opd" and es["schedule"] == "fixed"
            and es["routing"] == "quadrant" and es["divergence"] == "fkl"
            and es["teacher_source"] == "skills" and es["late_stage_mode"] == "none"
            and es["coef"] == .001 and not es["allow_late_stage_fork"]
            and not es["abort_on_collapse"] and not es.get("causal_pilot")):
        raise ValueError("Select the original fixed-coef FKL Route checkpoint, not stable/Mix80")
    if (config["trainer"]["n_gpus_per_node"] != 8 or config["trainer"]["nnodes"] != 1
            or Path(config["actor_rollout_ref"]["model"]["path"]).name != model_name):
        raise ValueError(f"Pilot requires the original {model_name} checkpoint on 8 GPUs")
    if not config["env"]["alfworld"]["fixed_eval"]:
        raise ValueError("Pilot requires the original fixed evaluation panel")
    if config["trainer"].get("default_hdfs_dir"):
        raise ValueError("Pilot requires local shared checkpoint storage")


def arm_config(source_config, source, output, arm, stop_step, probes_path, probes_hash):
    """Preserve LR schedule/total steps; stop the fit loop early without changing them."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}")
    start = int(Path(source).name.removeprefix("global_step_"))
    if not start < stop_step <= source_config["trainer"]["total_training_steps"]:
        raise ValueError("Pilot stop step must follow the source and not exceed original total steps")
    cfg = copy.deepcopy(source_config)
    es = normalized_es(cfg["algorithm"]["es_opd"])
    cfg["algorithm"]["es_opd"] = es
    es["coef"], entropy = ARMS[arm]
    es["causal_pilot"] = dict(version=1, arm=arm, source=str(Path(source).resolve()),
                              source_es_hash=digest(normalized_es(source_config["algorithm"]["es_opd"])),
                              start_step=start, stop_step=stop_step, probe_interval=5,
                              probes_path=str(Path(probes_path).resolve()), probes_hash=probes_hash)
    actor = cfg["actor_rollout_ref"]["actor"]
    actor["entropy_coeff"] = entropy
    actor["ppo_micro_batch_size_per_gpu"] = 2  # same in all arms, still 8 GPUs
    actor.setdefault("checkpoint", {})["serial_rank_saves"] = True
    cfg["trainer"].update(default_local_dir=str(Path(output).resolve()),
                           experiment_name=f"esopd_causal_8b_{arm}",
                           resume_mode="resume_path", resume_from_path=str(Path(source).resolve()),
                           del_local_ckpt_after_load=False, val_before_train=True,
                           test_freq=5, save_freq=10, max_actor_ckpt_to_keep=2)
    return cfg


def validate_arm(config, source_config):
    pilot = config["algorithm"]["es_opd"]["causal_pilot"]
    expected = arm_config(source_config, pilot["source"], config["trainer"]["default_local_dir"],
                          pilot["arm"], pilot["stop_step"], pilot["probes_path"], pilot["probes_hash"])
    if config != expected:
        raise ValueError("Pilot configuration was changed beyond the declared factors/common settings")


def allow_causal_restore(checkpoint_es, target_es, resume_mode, resume_path):
    """Only permit the declared coefficient switch from the hashed source ES config."""
    pilot = target_es.get("causal_pilot")
    if not pilot or pilot.get("version") != 1 or pilot.get("arm") not in ARMS:
        return False
    source = normalized_es(checkpoint_es)
    target = normalized_es(target_es)
    previous = source.get("causal_pilot")
    if previous:
        # A continuation may extend ONLY the stop condition, never the loss,
        # routing, probe identity, or original fork provenance.
        old_stop, new_stop = previous.get("stop_step"), pilot.get("stop_step")
        try:
            path = Path(resume_path).resolve()
            step = int(path.name.removeprefix("global_step_"))
        except (TypeError, ValueError):
            return False
        if (resume_mode != "resume_path" or not path.name.startswith("global_step_")
                or path.parent.name != pilot["arm"]
                or not isinstance(old_stop, int) or not isinstance(new_stop, int)
                or not previous["start_step"] < step <= old_stop < new_stop <= 150):
            return False
        target["causal_pilot"]["stop_step"] = old_stop
        return target == source and target_es["coef"] == ARMS[pilot["arm"]][0]
    target.pop("causal_pilot", None)
    target["coef"] = source["coef"]
    return (resume_mode == "resume_path" and Path(resume_path).resolve() == Path(pilot["source"]).resolve()
            and digest(source) == pilot["source_es_hash"] and target == source
            and target_es["coef"] == ARMS[pilot["arm"]][0])


def continuation_config(config, state, checkpoint, stop_step):
    """Resume a saved causal arm, preserving optimizer and its 150-step LR horizon."""
    cfg = copy.deepcopy(config)
    checkpoint = Path(checkpoint).resolve()
    es = normalized_es(cfg["algorithm"]["es_opd"])
    pilot = es.get("causal_pilot", {})
    arm = pilot.get("arm")
    step = state["schedule"]["step"]
    if (arm not in ARMS or pilot.get("version") != 1 or checkpoint.parent.name != arm
            or checkpoint.name != f"global_step_{step}"):
        raise ValueError("Expected a checkpoint from the selected causal arm")
    if normalized_es(state["config"]) != es:
        raise ValueError("Saved arm config differs from checkpoint state")
    actor, trainer = cfg["actor_rollout_ref"]["actor"], cfg["trainer"]
    if (es["coef"], actor["entropy_coeff"]) != ARMS[arm]:
        raise ValueError("Saved arm has different lambda/beta")
    if (trainer["total_training_steps"] != 150 or trainer["n_gpus_per_node"] != 8
            or trainer["nnodes"] != 1 or actor["ppo_micro_batch_size_per_gpu"] != 2):
        raise ValueError("Continuation requires the original 150-step, 8-GPU pilot settings")
    if not step <= pilot["stop_step"] <= stop_step <= 150:
        raise ValueError("Cannot shorten the pilot or exceed the original LR horizon")
    cfg["algorithm"]["es_opd"] = es
    pilot["stop_step"] = stop_step
    trainer.update(resume_mode="resume_path", resume_from_path=str(checkpoint),
                   del_local_ckpt_after_load=False, val_before_train=False)
    return cfg


def protocol_record(response, prompt=""):
    """Mirror first-action extraction; keep empty, missing and pool failures separate."""
    import re
    action = None
    lower = response.lower()
    start, end = lower.find("<action>"), lower.find("</action>")
    if start >= 0 and end >= 0:
        action = lower[start + len("<action>"):end].strip()
    actions = re.findall(r"'([^'\n]+)'", prompt.split("Your admissible actions", 1)[-1]) if "Your admissible actions" in prompt else []
    return dict(missing_action=action is None, empty_action=action == "",
                format_flag=action is not None and "<think>" in response and "</think>" in response
                and not re.search(r"[\u4e00-\u9fff]", response),
                out_of_pool=bool(action) and bool(actions) and action not in [a.lower() for a in actions],
                pool_known=bool(actions), close_think_count=response.count("</think>"),
                repeated_close=response.count("</think>") >= 8, action=action)
