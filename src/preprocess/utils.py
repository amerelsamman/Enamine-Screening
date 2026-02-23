from __future__ import annotations

import json
import random
from pathlib import Path
import yaml
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def ensure_dir(p: Path) -> None:
    p = Path(p)
    if not p.exists():
        p.mkdir(parents=True, exist_ok=True)


def load_config(path: Path) -> dict:
    p = Path(path)
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(p) -> Path:
    if p is None:
        return None
    p = Path(p)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    try:
        import torch

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
    except Exception:
        pass


def save_json(obj, path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def read_decoy_smiles(path: Path) -> list[str]:
    p = Path(path)
    lines = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            tok = s.split()[0]
            lines.append(tok)
    return lines
