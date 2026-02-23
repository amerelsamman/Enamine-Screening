#!/usr/bin/env python3
"""Prune DEL input using binding ensemble predictions.

Reads `models/binding/v2/ensemble_votes_del.csv` to get `mol_id` rows where `pred==1`.
Maps those mol_id -> SMILES via the combined standardized CSV and writes a pruned
DEL file at `data/nonprocessed/DEL_hits_sel.csv` (overwrites if exists).

Usage: python src/preprocess/prune_del_by_binding.py --config config_preprocess.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import sys

from src.preprocess.utils import load_config, resolve_path, ensure_dir
from src.preprocess.standardize_smiles import canonical_smiles


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config_preprocess.yaml")
    p.add_argument("--ensemble", default="models/binding/v2/ensemble_votes_del.csv")
    p.add_argument("--by-mol-id", action="store_true", help="Match and prune by mol_id instead of SMILES")
    p.add_argument("--out", default="data/nonprocessed/DEL_hits_sel.csv")
    args = p.parse_args()

    cfg = load_config(Path(args.config))
    paths = cfg.get("paths", {})
    combined = resolve_path(paths.get("combined_out") or cfg.get("combined_out"))
    ensemble = Path(args.ensemble)
    out_path = Path(args.out)

    if not ensemble.exists():
        print(f"Ensemble votes file not found: {ensemble}")
        sys.exit(2)
    if not combined.exists():
        print(f"Combined standardized file not found: {combined}")
        sys.exit(2)

    ev = pd.read_csv(ensemble)
    if "mol_id" not in ev.columns or "pred" not in ev.columns:
        raise RuntimeError("ensemble file must contain 'mol_id' and 'pred' columns")

    df = pd.read_csv(combined)

    if args.by_mol_id:
        # Use the original mol_id mapping approach
        if "mol_id" not in df.columns:
            raise RuntimeError(f"Combined file {combined} lacks 'mol_id' column")
        keep_ids = set(ev.loc[ev["pred"] == 1, "mol_id"].astype(int).tolist())
        print(f"Keeping {len(keep_ids)} DEL mol_id entries from ensemble predictions (by mol_id)")
        keep_df = df[df["mol_id"].isin(keep_ids)].copy()
        if keep_df.empty:
            print("No matching mol_id rows found in combined file; nothing to write")
            sys.exit(0)

        # normalize output columns
        write_df = keep_df.copy()
        if "smiles" in write_df.columns:
            write_df.rename(columns={"smiles": "SMILES"}, inplace=True)
        cols_to_write = [c for c in ("SMILES", "count_PGK2", "selectivity") if c in write_df.columns]
        if not cols_to_write:
            cols_to_write = [write_df.columns[0]]

        ensure_dir(out_path.parent)
        write_df.to_csv(out_path, index=False, columns=cols_to_write)
        print(f"Wrote pruned DEL file -> {out_path} ({len(write_df)} rows)")
        return

    # Default: SMILES-based pruning (safe when mol_id alignment is uncertain)
    # binding metadata mapping (mol_id -> smiles) - used to map ensemble mol_id -> smiles
    binding_meta_default = Path("data/embeddings_binding/embeddings_clean.metadata.csv")
    binding_meta = resolve_path(cfg.get("binding_meta") or str(binding_meta_default))
    if not Path(binding_meta).exists():
        raise RuntimeError(f"Binding metadata file not found: {binding_meta}")

    meta_df = pd.read_csv(binding_meta)
    sm_col = next((c for c in ("smiles", "SMILES") if c in meta_df.columns), None)
    if "mol_id" not in meta_df.columns or sm_col is None:
        raise RuntimeError("binding metadata must contain 'mol_id' and a SMILES column")
    meta_df["_s_clean"] = meta_df[sm_col].map(canonical_smiles)

    # decide which ensemble predictions to remove: pred == 0
    remove_ids = set(ev.loc[ev["pred"] == 0, "mol_id"].astype(int).tolist())
    print(f"Marking {len(remove_ids)} binding mol_id entries (pred==0) for removal by SMILES")

    # map to canonical SMILES set to remove
    rem_meta = meta_df[meta_df["mol_id"].astype(int).isin(remove_ids)].copy()
    rem_smiles = set(rem_meta["_s_clean"].dropna().tolist())

    # determine selectivity SMILES column
    sel_sm_col = next((c for c in ("smiles", "SMILES") if c in df.columns), None)
    if sel_sm_col is None:
        raise RuntimeError(f"No SMILES column found in combined file {combined}")
    df["_s_clean"] = df[sel_sm_col].map(canonical_smiles)

    # rows to keep are those whose canonical SMILES are not in the removal set
    before = len(df)
    keep_df = df[~df["_s_clean"].isin(rem_smiles)].copy()
    after = len(keep_df)
    print(f"Selectivity combined rows before={before}, after removal={after}")

    if after == 0:
        print("No rows remain after pruning; nothing to write")
        sys.exit(0)

    # produce an audit CSV showing which selectivity rows were removed/kept and which binding mol_id triggered removal
    audit_rows = []
    rem_lookup = {s: [] for s in rem_smiles}
    for _, r in rem_meta.iterrows():
        s = r.get("_s_clean")
        if pd.isna(s):
            continue
        rem_lookup.setdefault(s, []).append(int(r.get("mol_id")))

    for _, r in df.iterrows():
        s = r.get("_s_clean")
        action = "keep"
        linked = []
        if isinstance(s, str) and s in rem_lookup:
            action = "remove"
            linked = rem_lookup.get(s, [])
        audit_rows.append({"smiles": s, "action": action, "linked_binding_mol_ids": ",".join(map(str, linked)) if linked else ""})

    audit_df = pd.DataFrame(audit_rows)
    audit_path = out_path.with_suffix(".audit.csv")
    ensure_dir(audit_path.parent)
    audit_df.to_csv(audit_path, index=False)
    print(f"Wrote pruning audit -> {audit_path} ({len(audit_df)} rows)")

    # prepare output file columns
    write_df = keep_df.copy()
    if sel_sm_col == "smiles":
        write_df.rename(columns={"smiles": "SMILES"}, inplace=True)

    cols_to_write = [c for c in ("SMILES", "count_PGK2", "selectivity") if c in write_df.columns]
    if not cols_to_write:
        cols_to_write = [write_df.columns[0]]

    ensure_dir(out_path.parent)
    write_df.to_csv(out_path, index=False, columns=cols_to_write)
    print(f"Wrote pruned DEL file -> {out_path} ({len(write_df)} rows)")


if __name__ == "__main__":
    main()
