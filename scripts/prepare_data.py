# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Rebuild the frozen SearchQA panel and training data from the pinned source."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "PeterJinGo/nq_hotpotqa_train"
REVISION = "b7d80abfee334a7a91cb377544f09180d58b34f6"
SPLITS = {
    "train": (169615, "c3cc21e862a8469105de666101578cbff23cdc77e91a803cef102622c89cc4f6"),
    "test": (51713, "30aa887b6d47e06e8c0f6f5307c88fe4e13461ac25a20ec0a5433ad7a4fe25dc"),
}
PANEL = Path(__file__).resolve().parents[1] / "data/val497.json"
SYSTEM_CONTENT = "You are a helpful and harmless assistant."


def process_single_row(row, current_split_name, row_index):
    """
    Process a single row of data for SearchR1-like format.

    Args:
        row: DataFrame row containing the original data
        current_split_name: Name of the current split (train/test)
        row_index: Index of the row in the DataFrame

    Returns:
        pd.Series: Processed row data in the required format
    """
    question = row.get("question", "")

    # Build prompt structure
    prompt = [{"role": "system", "content": SYSTEM_CONTENT}, {"role": "user", "content": question}]

    # Extract ground truth from reward_model or fallback to golden_answers
    reward_model_data = row.get("reward_model")
    if isinstance(reward_model_data, dict) and "ground_truth" in reward_model_data:
        ground_truth = reward_model_data.get("ground_truth")
    else:
        ground_truth = row.get("golden_answers", [])

    # Process data source
    data_source_tagged = str(row.get("data_source", ""))

    # Build tools kwargs structure
    tools_kwargs = {
        "search": {
            "create_kwargs": {"ground_truth": ground_truth, "question": question, "data_source": data_source_tagged}
        }
    }

    # Build complete extra_info structure
    extra_info = {
        "index": row_index,
        "need_tools_kwargs": True,
        "question": question,
        "split": current_split_name,
        "tools_kwargs": tools_kwargs,
    }

    return pd.Series(
        {
            "data_source": data_source_tagged,
            "prompt": prompt,
            "ability": row.get("ability"),
            "reward_model": reward_model_data,
            "extra_info": extra_info,
            "metadata": row.get("metadata"),
            "env_kwargs": {"ground_truth": ground_truth, "question": question, "data_source": data_source_tagged},
        }
    )


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_parquet(frame, path):
    temporary = path.with_suffix(".pending")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def prepare_split(split, output_dir, raw_dir):
    filename = f"{split}.parquet"
    raw = raw_dir / filename if raw_dir else Path(hf_hub_download(
        REPO, filename, repo_type="dataset", revision=REVISION
    ))
    expected_count, expected_sha = SPLITS[split]
    if sha256(raw) != expected_sha:
        raise ValueError(f"{raw} does not match the pinned upstream SHA-256")

    frame = pd.read_parquet(raw).reset_index(drop=True)
    if len(frame) != expected_count:
        raise ValueError(f"Expected {expected_count} {split} rows, found {len(frame)}")
    processed = frame.apply(lambda row: process_single_row(row, split, row.name), axis=1)
    target = output_dir / filename
    write_parquet(processed, target)
    print(f"{target}: {len(processed)} rows", flush=True)
    return processed, target


def prepare_panel(processed, test_path, output_dir):
    manifest = json.loads(PANEL.read_text())
    ids = manifest["task_ids"]
    if ids != sorted(set(ids)) or len(ids) != manifest["count"]:
        raise ValueError("Validation IDs must be unique and sorted")
    encoded_ids = json.dumps(ids, separators=(",", ":")).encode()
    if hashlib.sha256(encoded_ids).hexdigest() != manifest["task_ids_sha256"]:
        raise ValueError("Frozen validation ID digest mismatch")
    panel = processed.iloc[ids]
    if Counter(panel["data_source"]) != manifest["by_data_source"]:
        raise ValueError("Validation categories differ from the frozen panel")
    panel_path = output_dir / "val497.parquet"
    write_parquet(panel, panel_path)
    manifest["source_sha256"] = sha256(test_path)
    manifest["panel_sha256"] = sha256(panel_path)
    pending = output_dir / "val497.manifest.pending"
    pending.write_text(json.dumps(manifest, indent=2) + "\n")
    pending.replace(output_dir / "val497.manifest.json")
    print(f"{panel_path}: {len(panel)} frozen IDs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("assets/data"))
    parser.add_argument("--raw-dir", type=Path, help="Use verified upstream files from this directory")
    parser.add_argument("--test-only", action="store_true", help="Build only the test split and frozen panel")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.raw_dir and args.raw_dir.resolve() == args.output_dir.resolve():
        parser.error("--raw-dir and --output-dir must differ")
    if not args.test_only:
        prepare_split("train", args.output_dir, args.raw_dir)
    processed, test_path = prepare_split("test", args.output_dir, args.raw_dir)
    prepare_panel(processed, test_path, args.output_dir)


if __name__ == "__main__":
    main()
