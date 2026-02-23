from pathlib import Path
import pandas as pd
import numpy as np
from typing import Tuple


def load_embeddings(emb_csv: Path, emb_meta: Path) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, list]:
    emb_df = pd.read_csv(emb_csv)
    meta_df = pd.read_csv(emb_meta)

    if "mol_id" not in emb_df.columns or "mol_id" not in meta_df.columns:
        raise ValueError("embeddings CSV and metadata must contain mol_id")

    merged = meta_df.merge(emb_df, on="mol_id", how="inner")
    merged = merged.reset_index(drop=True)

    emb_cols = [c for c in merged.columns if c.startswith("trans_")]
    if not emb_cols:
        raise ValueError("No transformer embedding columns found (prefix trans_)")

    X = merged[emb_cols].values.astype(float)
    if "selectivity" in merged.columns:
        y = merged["selectivity"].astype(int).values
    elif "label" in merged.columns:
        y = merged["label"].astype(int).values
    else:
        raise ValueError("Metadata must contain a selectivity/label column")

    return X, y, merged, emb_cols


def get_pdb_df(merged: pd.DataFrame) -> pd.DataFrame:
    pdb_df = merged[merged["source"].astype(str).str.upper() == "PDB"].copy()
    if pdb_df.empty:
        return pdb_df
    # stable ordering if ligand_id exists
    if "ligand_id" in pdb_df.columns:
        # Prefer a natural numeric ordering for ligand ids like L1..L13
        try:
            # extract numeric part if ligand_id matches pattern L<digits>
            def _num_key(x):
                v = str(x)
                if v.upper().startswith("L") and v[1:].isdigit():
                    return int(v[1:])
                return None

            nums = pdb_df["ligand_id"].map(lambda v: _num_key(v))
            if nums.notnull().all():
                order = nums.argsort().values
                return pdb_df.iloc[order].reset_index()
        except Exception:
            pass
        # fallback: lexicographic sort
        return pdb_df.sort_values("ligand_id").reset_index()
    return pdb_df.reset_index()
