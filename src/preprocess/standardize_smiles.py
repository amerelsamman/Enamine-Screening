#!/usr/bin/env python3
"""Standardize and clean SMILES across dataset files.

Writes cleaned copies under `data/processed/` and reports counts.
Requires RDKit to be installed in the environment.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
import pandas as pd
import sys

# Ensure project root is on sys.path so `src` imports work when script is executed directly
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    from rdkit import Chem
except Exception as e:
    raise ImportError("RDKit is required to run SMILES standardization. Install rdkit in your environment.") from e

from src.preprocess.utils import load_config, ensure_dir


# Filtering defaults
MIN_HEAVY_ATOMS = 3
# Keep sulfur: normalize RDKit atom symbols to uppercase before checking
ALLOWED_ELEMENTS = {"H", "B", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}
ALLOWED_ELEMENTS_UP = {e.upper() for e in ALLOWED_ELEMENTS}


def canonical_smiles(smi: str) -> str | None:
    if not isinstance(smi, str) or not smi.strip():
        return None
    smi = smi.strip()
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    if "." in smi:
        frags = Chem.GetMolFrags(mol, asMols=True)
        if frags:
            frags_sorted = sorted(frags, key=lambda m: m.GetNumHeavyAtoms(), reverse=True)
            mol = frags_sorted[0]
    try:
        atoms = [a.GetSymbol() for a in mol.GetAtoms()]
    except Exception:
        return None
    for sym in atoms:
        if sym.upper() not in ALLOWED_ELEMENTS_UP:
            return None
    if mol.GetNumHeavyAtoms() < MIN_HEAVY_ATOMS:
        return None
    try:
        can = Chem.MolToSmiles(mol, isomericSmiles=True)
        return can
    except Exception:
        return None


def clean_ligands(in_path: Path, out_path: Path) -> tuple[int, int]:
    df = pd.read_csv(in_path)
    if "smiles" not in df.columns:
        raise ValueError(f"Expected 'smiles' column in {in_path}")
    df["smiles_clean"] = df["smiles"].map(canonical_smiles)
    before = len(df)
    df = df[df["smiles_clean"].notnull()].copy()
    df["smiles"] = df["smiles_clean"]
    df = df.drop(columns=["smiles_clean"])
    ensure_dir(out_path.parent)
    df.to_csv(out_path, index=False)
    after = len(df)
    return before, after


def clean_del(in_path: Path, out_path: Path) -> tuple[int, int]:
    df = pd.read_csv(in_path)
    if "SMILES" in df.columns:
        col = "SMILES"
    elif "smiles" in df.columns:
        col = "smiles"
    else:
        raise ValueError(f"No SMILES column found in {in_path}")
    df["s_clean"] = df[col].map(canonical_smiles)
    before = len(df)
    df = df[df["s_clean"].notnull()].copy()
    df[col] = df["s_clean"]
    df = df.drop(columns=["s_clean"])
    ensure_dir(out_path.parent)
    df.to_csv(out_path, index=False)
    after = len(df)
    return before, after


def clean_decoys(in_path: Path, out_path: Path) -> tuple[int, int]:
    lines = []
    with open(in_path, "r", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            smi = s.split()[0]
            if any(c in smi for c in [",", ";"]):
                continue
            can = canonical_smiles(smi)
            if can:
                lines.append(can)
    before = 0
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            before = sum(1 for _ in f if _.strip())
    except Exception:
        before = 0
    uniq = sorted(set(lines))
    ensure_dir(out_path.parent)
    with open(out_path, "w", encoding="utf-8") as f:
        for s in uniq:
            f.write(s + "\n")
    after = len(uniq)
    return before, after


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config_selectivity_preprocess.yaml")
    parser.add_argument("--progress-every", type=int, default=0, help="Print progress every N standardized SMILES")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    # processing range/chunk configuration
    pcfg = cfg.get("processing", {}) or {}
    chunk_size_cfg = int(pcfg.get("chunk_size") or 0)
    start_index_cfg = int(pcfg.get("start_index") or 0)
    end_index_cfg = pcfg.get("end_index")
    if end_index_cfg is not None:
        end_index_cfg = int(end_index_cfg)
    elif chunk_size_cfg:
        end_index_cfg = start_index_cfg + chunk_size_cfg

    pevery = int(getattr(args, "progress_every", 0))
    input_files = cfg.get("input_files", [])
    paths = cfg.get("paths", {})
    combined_out = Path(paths.get("combined_out") or cfg.get("combined_out")) if (paths.get("combined_out") or cfg.get("combined_out")) else None
    if not input_files or combined_out is None:
        raise RuntimeError("config must provide 'input_files' (list) and 'combined_out' path (under paths.combined_out or combined_out)")

    combined_rows = []
    start_time = time.time()
    # counters for deterministic global ordering and for what we include in this run
    valid_counter = 0
    included_counter = 0
    done = False
    for p in input_files:
        pth = Path(p)
        if not pth.exists():
            continue
        if pth.suffix.lower() in (".smi", ".smiles", ".txt"):
            # simple one-SMILES-per-line file
            with open(pth, "r", encoding="utf-8") as f:
                for ln in f:
                    s = ln.strip()
                    if not s:
                        continue
                    smi = s.split()[0]
                    can = canonical_smiles(smi)
                    if can:
                        # count this valid standardized molecule and include only if in the configured range
                        if end_index_cfg is not None and valid_counter >= end_index_cfg:
                            done = True
                            break
                        if valid_counter >= start_index_cfg and (end_index_cfg is None or valid_counter < end_index_cfg):
                            combined_rows.append({"smiles": can, "source": "DECOY"})
                            included_counter += 1
                            if pevery and included_counter % pevery == 0:
                                elapsed = time.time() - start_time
                                rate = elapsed / max(included_counter, 1)
                                print(f"Standardized {included_counter} molecules (in-range) — {rate:.4f} s/SMILES")
                        valid_counter += 1
        else:
            try:
                df = pd.read_csv(pth)
            except Exception:
                continue
            # find SMILES column
            sm_col = next((c for c in ("smiles", "SMILES", "s", "SMI") if c in df.columns), df.columns[0])
            for _, r in df.iterrows():
                s = r.get(sm_col, "")
                if not isinstance(s, str) or not s.strip():
                    continue
                can = canonical_smiles(s)
                if can:
                    # count this valid standardized molecule and include only if in the configured range
                    if end_index_cfg is not None and valid_counter >= end_index_cfg:
                        done = True
                        break
                    if valid_counter >= start_index_cfg and (end_index_cfg is None or valid_counter < end_index_cfg):
                        row = {k: v for k, v in r.items() if k != sm_col}
                        row["smiles"] = can
                        combined_rows.append(row)
                        included_counter += 1
                        if pevery and included_counter % pevery == 0:
                            elapsed = time.time() - start_time
                            rate = elapsed / max(included_counter, 1)
                            print(f"Standardized {included_counter} molecules (in-range) — {rate:.4f} s/SMILES")
                    valid_counter += 1
            # if we reached the requested end index, stop processing further files
            if done:
                break

    if not combined_rows:
        raise RuntimeError("No valid standardized SMILES found in input files")

    combined_df = pd.DataFrame(combined_rows)
    # If processing a chunked range, write to a suffixed file so runs don't clobber each other
    if (chunk_size_cfg or end_index_cfg is not None):
        out_start = start_index_cfg
        out_end = (end_index_cfg if end_index_cfg is not None else (start_index_cfg + chunk_size_cfg))
        combined_out = combined_out.parent / f"{combined_out.stem}.{out_start}-{out_end}{combined_out.suffix}"
    # add mol_id as a stable identifier (relative to the full ordering)
    combined_df.insert(0, "mol_id", range(start_index_cfg, start_index_cfg + len(combined_df)))
    ensure_dir(combined_out.parent)
    combined_df.to_csv(combined_out, index=False)
    # Only output the final combined path
    print(str(combined_out))

    # final rate summary
    if pevery:
        total_done = included_counter if (chunk_size_cfg or end_index_cfg is not None) else len(combined_rows)
        total_time = time.time() - start_time
        print(f"Standardization complete: {total_done} molecules — {total_time/ max(total_done,1):.4f} s/SMILES")


if __name__ == "__main__":
    main()
