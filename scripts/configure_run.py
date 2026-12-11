"""Resolve the checked-in SearchQA recipe for a specific run."""
import argparse
import json
import os
from pathlib import Path
import shutil
from urllib.parse import urlsplit

from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]


def setup(args):
    run, data, model, retrieval = (path.resolve() for path in
                                   (args.run_dir, args.data_dir, args.model_dir, args.retrieval_dir))
    panel = data / "val497.manifest.json"
    required = (panel, data / "train.parquet", data / "test.parquet", data / "val497.parquet",
                model / "config.json", retrieval / "ready.json")
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Prepare the inputs before launching: {path}")
    frozen = json.loads((REPO / "data/val497.json").read_text())
    local = json.loads(panel.read_text())
    for key in ("panel_id", "task_ids", "task_ids_sha256", "by_data_source", "source_raw_sha256"):
        if local[key] != frozen[key]:
            raise ValueError(f"The prepared panel differs from the frozen recipe: {key}")

    config = OmegaConf.load(args.config)
    if config.env.env_name != "search" or config.trainer.n_gpus_per_node != 4 or config.trainer.nnodes != 1:
        raise ValueError("The checkpoint launcher requires one node with four GPUs")
    if (int(config.trainer.total_training_steps) < 1 or int(config.trainer.test_freq) < 1
            or int(config.trainer.save_freq) < 1 or "profile_stop_step" in config.trainer):
        raise ValueError("Set positive training, validation and save intervals. Select smoke mode on the CLI")
    config.data.train_files = str(data / "train.parquet")
    config.data.val_files = str(data / "val497.parquet")
    config.actor_rollout_ref.model.path = str(model)
    config.critic.model.tokenizer_path = str(model)
    config.reward_model.model.input_tokenizer = str(model)
    config.actor_rollout_ref.actor.es_opd.skills_dir = str(REPO / "skills/search")
    config.algorithm.es_opd.skills_dir = str(REPO / "skills/search")
    props = config.algorithm.props
    props.teacher_model = os.environ.get("DEEPSEEK_MODEL") or props.teacher_model
    props.teacher_base_url = os.environ.get("DEEPSEEK_BASE_URL") or props.teacher_base_url
    url = urlsplit(props.teacher_base_url)
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("Provide a plain DEEPSEEK_BASE_URL and pass credentials separately")
    config.env.search.search_url = f"http://127.0.0.1:{args.port}/retrieve"
    config.trainer.experiment_name = run.name
    config.trainer.rollout_data_dir = str(run / "rollouts")
    config.trainer.validation_data_dir = str(run / "validation")
    config.trainer.default_local_dir = str(run / "checkpoints")
    if args.smoke:
        config.trainer.profile_stop_step = 1
        config.trainer.test_freq = -1
        config.trainer.save_freq = -1
    for directory in ("data", "logs", "recovery"):
        (run / directory).mkdir(parents=True, exist_ok=True)

    resolved = run / "resolved.yaml"
    inputs = run / "data/val497.manifest.json"
    if resolved.exists():
        if OmegaConf.load(resolved) != config or inputs.read_bytes() != panel.read_bytes():
            raise ValueError(f"{run} has a different recipe or data manifest. Use a new run directory")
    else:
        shutil.copyfile(panel, inputs)
        temporary = resolved.with_suffix(".pending")
        OmegaConf.save(config, temporary, resolve=True)
        temporary.replace(resolved)
    print(f"Resolved recipe: {resolved}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--retrieval-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=REPO / "configs/searchqa.yaml")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be a valid TCP port")
    setup(args)


if __name__ == "__main__":
    main()
