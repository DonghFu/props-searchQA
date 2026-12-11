"""Fixed ALFWorld validation panels; pure helpers are CPU-testable."""

import hashlib
import json
import random
from pathlib import Path


def select_panel(game_files, count, seed):
    games = sorted(set(map(str, game_files)))
    if count < 1 or count > len(games):
        raise ValueError(f"Fixed evaluation needs {count} unique tasks; split contains {len(games)}")
    random.Random(seed).shuffle(games)
    return games[:count]


def write_panel(path, games, seed):
    payload = {"seed": seed, "count": len(games), "games": games,
               "sha256": hashlib.sha256("\n".join(games).encode()).hexdigest()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and json.loads(path.read_text()) != payload:
        raise ValueError("Validation panel changed in an existing run; use a new experiment name")
    path.write_text(json.dumps(payload, indent=2) + "\n")


def check_fixed_game(infos, expected):
    actual = infos.get("extra.gamefile", [None])[0]
    if str(actual) != str(expected):
        raise RuntimeError(f"Fixed evaluation task mismatch: expected {expected}, got {actual}")
