"""Frozen AppWorld engine/data identity; no simulator imports in GPU workers."""

from pathlib import Path
import hashlib
import json
import re

ENGINE_VERSION = "0.1.3.post1"
ENGINE_REVISION = "66ad8099e12188ece0d3fe45e661dbc01880813b"
VERL_AGENT_REVISION = "20bd331bdbc9026a5668e11362178e10ab7400c8"
DATA_VERSION = "0.1.0"
BUNDLE_URL = "https://s3.us-west-2.amazonaws.com/appworld.dev/data-0.1.0.bundle"
BUNDLE_BYTES = 34280074
BUNDLE_SHA256 = "fd9f9608c2ec71ed0ac25c3633a738b9129a318a129e31230425b9188e508250"
DATA_TREE_SHA256 = "6b705ea19c34552b9683f86039b4a0043871205e561cd65eb8f6a220e9484a64"
SPLIT_COUNTS = dict(train=90, dev=57, test_normal=168, test_challenge=417)
SPLITS = ("train", "dev", "test_normal", "test_challenge")
PROTOCOL = "appworld_common_v1"


def state_anchor(task_id, transcript):
    """Conservative GiGPO grouping: same output alone need not mean same REPL."""
    return hashlib.sha256(
        json.dumps([task_id, transcript], sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def task_ids(root, split):
    if split not in SPLITS:
        raise ValueError(split)
    ids = [
        line.strip().split(":")[0]
        for line in (Path(root) / "data/datasets" / f"{split}.txt")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    if (
        not ids
        or len(ids) != len(set(ids))
        or any(not re.fullmatch(r"[A-Za-z0-9]+_\d+", x) for x in ids)
    ):
        raise ValueError(f"Invalid AppWorld {split} task IDs")
    for task in ids:
        if not (Path(root) / "data/tasks" / task / "specs.json").is_file():
            raise FileNotFoundError(task)
    return ids


def data_identity(root):
    root = Path(root)
    splits = {s: task_ids(root, s) for s in SPLITS}
    for i, s in enumerate(SPLITS):
        for t in SPLITS[i + 1 :]:
            if set(splits[s]) & set(splits[t]):
                raise ValueError(f"Overlapping {s}/{t}")
    # Only digests/lengths are exported; no task instructions/solutions in Git.
    tree = hashlib.sha256()
    count = 0
    size = 0
    for p in sorted((root / "data").rglob("*")):
        if (
            p.is_file()
            and "__pycache__" not in p.parts
            and p.suffix not in (".pyc", ".pyo")
        ):
            tree.update(
                (str(p.relative_to(root / "data")) + "\0" + sha(p) + "\n").encode()
            )
            count += 1
            size += p.stat().st_size
    if (
        tree.hexdigest() != DATA_TREE_SHA256
        or {s: len(v) for s, v in splits.items()} != SPLIT_COUNTS
    ):
        raise ValueError(
            "AppWorld data differs from the SHA-verified official 0.1.0 bundle"
        )
    return dict(
        protocol=PROTOCOL,
        engine_version=ENGINE_VERSION,
        data_version=DATA_VERSION,
        data_tree_sha256=tree.hexdigest(),
        data_files=count,
        data_bytes=size,
        splits={
            s: dict(
                count=len(ids),
                task_ids_sha256=hashlib.sha256(
                    json.dumps(ids, separators=(",", ":")).encode()
                ).hexdigest(),
                source_sha256=sha(root / "data/datasets" / f"{s}.txt"),
            )
            for s, ids in splits.items()
        },
    )
