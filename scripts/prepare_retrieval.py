"""Download and verify the exact Wikipedia index, corpus and E5 encoder."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

INDEX_REPO = "PeterJinGo/wiki-18-e5-index"
INDEX_REV = "a4d31160a035f30764604f4827cd8f1d0315eb86"
CORPUS_REPO = "PeterJinGo/wiki-18-corpus"
CORPUS_REV = "69c1c00ffe7c5554c68d8548355cb22e46aabc51"
ENCODER_REPO = "intfloat/e5-base-v2"
ENCODER_REV = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
ASSETS = {
    "part_aa": (INDEX_REPO, INDEX_REV, 42_949_672_960,
                "a8a6a246951da4bbc8771a223283ef61963882a32864d9044ec00abb90fc3023"),
    "part_ab": (INDEX_REPO, INDEX_REV, 21_609_402_413,
                "b6d9bc943626fe7cb44de4c849e9379e7f272ab216c0552acbcf2390cc033c11"),
    "wiki-18.jsonl.gz": (CORPUS_REPO, CORPUS_REV, 5_123_307_260,
                         "7abd929223399cd63c52b499f289bf4f9039be1e9f8c43e1cb3938305b2317db"),
}
ENCODER_FILES = (
    "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "vocab.txt",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("assets/retrieval"))
    parser.add_argument("--existing", action="store_true", help="Verify local copies without downloading")
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, (repo, revision, size, sha) in ASSETS.items():
        if not args.existing:
            hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir=root)
        path = root / name
        if path.stat().st_size != size:
            raise ValueError(f"{name} differs from the published size")
        with path.open("rb") as reader:
            if hashlib.file_digest(reader, "sha256").hexdigest() != sha:
                raise ValueError(f"{name} differs from the published SHA-256")
        manifest[name] = {"path": name, "repo": repo, "revision": revision, "size": size, "sha256": sha}
        print(f"Verified {name}", flush=True)

    encoder = root / "e5-base-v2"
    if not args.existing:
        snapshot_download(ENCODER_REPO, revision=ENCODER_REV, local_dir=encoder,
                          allow_patterns=list(ENCODER_FILES))
    for name in ENCODER_FILES:
        if not (encoder / name).is_file():
            raise FileNotFoundError(encoder / name)
    manifest["encoder"] = {"repo": ENCODER_REPO, "revision": ENCODER_REV, "path": encoder.name}
    pending = root / "ready.pending"
    pending.write_text(json.dumps(manifest, indent=2) + "\n")
    pending.replace(root / "ready.json")


if __name__ == "__main__":
    main()
