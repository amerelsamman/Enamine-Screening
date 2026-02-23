from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import torch
import joblib

from src.model import MetricLearningModel
from src.config_utils import load_config


def find_embedding_columns(df: pd.DataFrame):
    # Prefer explicit embedding prefixes: transformer (`trans_`) or projections (`proj_`).
    for prefix in ("trans_", "proj_"):
        cols = [c for c in df.columns if c.startswith(prefix)]
        if cols:
            return cols

    # fallback: numeric columns after known metadata (best-effort, risky)
    cols = [c for c in df.columns if c not in ("mol_id", "smiles", "Catalog ID") and df[c].dtype in ("float64", "int64")]
    return cols


def load_ensemble(path: Path):
    data = torch.load(path, map_location="cpu")
    if not isinstance(data, dict) or "members" not in data:
        raise ValueError(f"Ensemble file {path} does not appear to be a saved ensemble container")
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config_enamine_screen.yaml", help="Path to enamine screen config YAML")
    args = p.parse_args()

    cfg = load_config(args.config)
    en_cfg = cfg.get("enamine_screen", {})

    # required: output dir must be set in config to avoid accidental overwrites
    if "output_dir" not in en_cfg or not en_cfg.get("output_dir"):
        raise RuntimeError("enamine_screen.output_dir must be provided in the config (no default allowed)")

    ensemble_path = Path(en_cfg.get("ensemble")) if en_cfg.get("ensemble") is not None else None
    if ensemble_path is None:
        raise RuntimeError("enamine_screen.ensemble must be set in config")

    out_dir = Path(en_cfg.get("output_dir"))
    out_dir.mkdir(parents=True, exist_ok=True)

    ensemble = load_ensemble(ensemble_path)
    members = ensemble.get("members", [])
    metadata = ensemble.get("metadata", {})
    if not members:
        raise RuntimeError("No members found in ensemble file")

    input_dim = metadata.get("input_dim", None)
    projection_dim = int(metadata.get("projection_dim", 128))
    hidden_dim = int(metadata.get("hidden_dim", 256))
    num_classes = int(metadata.get("num_classes", 2))

    # instantiate member models
    models = []
    for sd in members:
        try:
            # infer input_dim if missing
            if input_dim is None and "projection.0.weight" in sd:
                input_dim = int(sd["projection.0.weight"].shape[1])
            m = MetricLearningModel(input_dim, projection_dim, hidden_dim, num_classes, dropout=0.0)
            m.load_state_dict(sd)
            m.eval()
            models.append(m)
        except Exception as e:
            print(f"Failed to load ensemble member: {e}")

    if not models:
        raise RuntimeError("No valid ensemble members loaded")

    # load scaler preference: config scaler > ensemble dir scaler > no scaler
    scaler = None
    if en_cfg.get("scaler"):
        try:
            scaler = joblib.load(en_cfg.get("scaler"))
        except Exception:
            scaler = None
    else:
        candidate = ensemble_path.parent / "scaler.pkl"
        if candidate.exists():
            try:
                scaler = joblib.load(candidate)
            except Exception:
                scaler = None

    # load embeddings + metadata from config
    emb_cfg = en_cfg.get("embeddings", {})
    if not emb_cfg.get("csv") or not emb_cfg.get("meta"):
        raise RuntimeError("enamine_screen.embeddings.csv and .meta must be set in config")
    emb_csv = Path(emb_cfg.get("csv"))
    emb_meta = Path(emb_cfg.get("meta"))
    emb_df = pd.read_csv(emb_csv)
    meta_df = pd.read_csv(emb_meta)

    # Try to find a common identifier column. Older Enamine metadata uses
    # 'Catalog ID' rather than 'mol_id'. Be permissive: if we can locate a
    # matching column in either file, normalize it to 'mol_id' before merging.
    def _set_mol_id_from_candidates(df):
        candidates = ["mol_id", "mol id", "Catalog ID", "catalog_id", "catalog id", "CatalogID", "catalogid", "id"]
        for c in candidates:
            if c in df.columns:
                df["mol_id"] = df[c]
                return True
        return False

    emb_has = _set_mol_id_from_candidates(emb_df)
    meta_has = _set_mol_id_from_candidates(meta_df)

    # normalize mol_id types to string to avoid pandas merge dtype errors
    if "mol_id" in emb_df.columns:
        emb_df["mol_id"] = emb_df["mol_id"].astype(str).astype(object)
    if "mol_id" in meta_df.columns:
        meta_df["mol_id"] = meta_df["mol_id"].astype(str).astype(object)

    if emb_has and meta_has:
        # Detect the common case where the embeddings file used row indices
        # as `mol_id` (0..N) while the metadata contains Catalog IDs like
        # 'Z55164926'. In that situation prefer positional merge to align
        # rows, and preserve the metadata's catalog `mol_id` as the true id.
        try:
            emb_is_index = emb_df["mol_id"].astype(str).str.match(r"^\d+$").all()
        except Exception:
            emb_is_index = False
        try:
            meta_is_index = meta_df["mol_id"].astype(str).str.match(r"^\d+$").all()
        except Exception:
            meta_is_index = False

        if emb_is_index and not meta_is_index and len(emb_df) == len(meta_df):
            merged = pd.concat([meta_df.reset_index(drop=True), emb_df.reset_index(drop=True)], axis=1)
            # prefer the metadata mol_id (catalog id) as the canonical identifier
            if "mol_id" in meta_df.columns:
                merged["mol_id"] = merged["mol_id"]
        else:
            merged = meta_df.merge(emb_df, on="mol_id", how="inner")
    elif emb_has and not meta_has and "Catalog ID" in meta_df.columns:
        meta_df["mol_id"] = meta_df["Catalog ID"].astype(str).astype(object)
        merged = meta_df.merge(emb_df, on="mol_id", how="inner")
    elif meta_has and not emb_has and "Catalog ID" in emb_df.columns:
        emb_df["mol_id"] = emb_df["Catalog ID"].astype(str).astype(object)
        merged = meta_df.merge(emb_df, on="mol_id", how="inner")
    else:
        # As last resort, if the two files have the same number of rows, merge
        # by positional order (reset index and concat). This is risky but
        # practical when embeddings and metadata are aligned by row.
        if len(meta_df) == len(emb_df):
            merged = pd.concat([meta_df.reset_index(drop=True), emb_df.reset_index(drop=True)], axis=1)
            # ensure there is a mol_id column
            if "mol_id" not in merged.columns:
                merged["mol_id"] = merged.index.astype(int)
        else:
            raise RuntimeError(
                "Could not find a common 'mol_id' or 'Catalog ID' column to join embeddings and metadata. "
                "Please provide files that share a common identifier column (mol_id or Catalog ID), or ensure the files have the same row order so positional merge can be used."
            )
    if merged.shape[0] == 0:
        # diagnostic info to help user fix identifier mismatch
        print(f"Merged dataframe is empty after joining embeddings and metadata.")
        print(f"emb_csv rows: {len(emb_df)}, emb columns: {list(emb_df.columns)[:20]}")
        print(f"meta_csv rows: {len(meta_df)}, meta columns: {list(meta_df.columns)[:20]}")
        # show first few candidate id values
        for df_name, df in (("emb_df", emb_df), ("meta_df", meta_df)):
            for c in ("mol_id", "Catalog ID", "catalog_id", "CatalogID", "id"):
                if c in df.columns:
                    print(f"{df_name} sample {c}:", df[c].head(5).tolist())
        raise RuntimeError(
            "No rows matched between embeddings and metadata after attempting to join on 'mol_id'/'Catalog ID'. "
            "Please ensure the two files share a common identifier or have aligned row order."
        )

    emb_cols = find_embedding_columns(merged)
    if not emb_cols:
        raise RuntimeError("No embedding columns found in Enamine embeddings (expect prefix 'trans_')")

    X = merged[emb_cols].astype(float).values

    if scaler is not None:
        try:
            X = scaler.transform(X)
        except Exception:
            pass

    # Projection extraction will be performed after hits are identified
    proj_cfg = en_cfg.get("projections", {})

    # device selection from config: 'auto'|'cuda'|'cpu'
    dev_cfg = en_cfg.get("device", "auto")
    if isinstance(dev_cfg, str) and dev_cfg.lower() == "cpu":
        device = torch.device("cpu")
    elif isinstance(dev_cfg, str) and dev_cfg.lower() == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [m.to(device) for m in models]
    print(f"Loaded {len(models)} ensemble members; running inference on {X.shape[0]} compounds using device {device}")

    batch = int(en_cfg.get("batch_size", 2048))
    n = X.shape[0]
    all_preds_members = []  # list of arrays (n,) per member

    for m in models:
        preds = np.zeros(n, dtype=int)
        # compute batched
        for i in range(0, n, batch):
            xb = torch.from_numpy(X[i : i + batch]).float().to(device)
            with torch.no_grad():
                logits = m(xb)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds[i : i + batch] = probs.argmax(axis=1)
        all_preds_members.append(preds)

    # verify we produced per-member predictions
    if not all_preds_members:
        raise RuntimeError("No predictions were produced by ensemble members. Check that ensemble members loaded correctly and that forward passes succeed on the current device.")
    # stack and majority vote
    mat = np.vstack(all_preds_members)  # (n_members, n)
    majority = np.apply_along_axis(lambda x: np.bincount(x).argmax(), 0, mat)

    # assemble output DataFrame
    df_out = merged.copy().reset_index(drop=True)
    df_out["ensemble_pred"] = majority

    # votes for binding (non-zero class)
    votes_for_binding = (mat != 0).sum(axis=0)
    df_out["votes_binding"] = votes_for_binding
    df_out["n_members"] = mat.shape[0]

    # write full predictions
    df_out.to_csv(out_dir / "enamine_predictions.csv", index=False)

    # hits: consider ensemble_pred != 0 as predicted binder
    hit_mask_global = df_out["ensemble_pred"] != 0
    hits = df_out[hit_mask_global].copy()
    # sort hits by votes_binding (descending) so outputs are ordered by consensus
    if "votes_binding" in hits.columns:
        hits = hits.sort_values("votes_binding", ascending=False).reset_index(drop=True)
    hits.to_csv(out_dir / "enamine_hits.csv", index=False)

    print(f"Wrote predictions: {out_dir / 'enamine_predictions.csv'} ({n} rows)")
    print(f"Wrote hits: {out_dir / 'enamine_hits.csv'} ({len(hits)} rows)")

    # If projections.mode == from_binding, compute projections only for hits using the chosen fold
    if proj_cfg and str(proj_cfg.get("mode", "")).lower() == "from_binding":
        fold_name = proj_cfg.get("fold")
        if not fold_name:
            raise RuntimeError("enamine_screen.projections.fold must be provided when mode=='from_binding'")
        member_ids = ensemble.get("member_ids", None)
        if member_ids is None:
            raise RuntimeError("Ensemble does not contain 'member_ids'; cannot select fold for projection extraction")
        if fold_name not in member_ids:
            raise RuntimeError(f"Requested fold '{fold_name}' not found in ensemble member_ids: {member_ids}")
        member_idx = int(member_ids.index(fold_name))
        try:
            m_proj = models[member_idx]
        except Exception:
            raise RuntimeError(f"Could not locate model for fold '{fold_name}' at index {member_idx}")

        # select hit rows from the pre-scaled X used for inference
        hit_mask = df_out["ensemble_pred"] != 0
        hit_idx_all = np.where(hit_mask.values)[0]
        if hit_idx_all.size == 0:
            print("No hits found; skipping projection extraction")
        else:
            # order hits by votes_binding descending so projections align with sorted hits
            if "votes_binding" in df_out.columns:
                votes_arr = df_out.loc[hit_idx_all, "votes_binding"].values
                order = np.argsort(-votes_arr)
                hit_idx = hit_idx_all[order]
            else:
                hit_idx = hit_idx_all
            X_hits = X[hit_idx]
            batch = int(en_cfg.get("batch_size", 2048))
            proj_list = []
            m_proj.eval()
            with torch.no_grad():
                for i in range(0, X_hits.shape[0], batch):
                    xb = torch.from_numpy(X_hits[i : i + batch]).float()
                    logits, proj = m_proj(xb, return_projection=True)
                    proj_list.append(proj.cpu().numpy())
            X_proj = np.vstack(proj_list)

            proj_dim = X_proj.shape[1]
            proj_cols = [f"proj_{i}" for i in range(proj_dim)]
            proj_df = pd.DataFrame(X_proj, columns=proj_cols)

            # attach metadata for hits only
            meta_cols = [c for c in merged.columns if c not in emb_cols]
            out_proj = pd.concat([proj_df, df_out.loc[hit_idx, meta_cols].reset_index(drop=True)], axis=1)

            proj_out_dir = out_dir
            proj_name = proj_cfg.get("output_name", f"projections_{fold_name}_hits.csv")
            out_path = proj_out_dir / proj_name
            out_proj.to_csv(out_path, index=False)
            print(f"Wrote projections for fold {fold_name} (hits only): {out_path} ({out_proj.shape[0]} rows, {proj_dim} dims)")

    # Also write embeddings + metadata for hits only so they can be used
    # downstream in selectivity screening. We write two files:
    # - <out_dir>/hits_embeddings.csv : columns [mol_id, trans_*...]
    # - <out_dir>/hits_embeddings.metadata.csv : metadata columns (everything except embedding cols)
    try:
        emb_cols_hits = emb_cols
        # ensure mol_id first
        emb_out_cols = ["mol_id"] + [c for c in emb_cols_hits if c != "mol_id"]
        hits_emb_df = hits.loc[:, emb_out_cols]
        hits_emb_df.to_csv(out_dir / "hits_embeddings.csv", index=False)

        # metadata: prefer original meta columns (all columns not in emb_cols)
        # but also include ensemble-derived columns so votes/preds are present
        meta_cols = [c for c in merged.columns if c not in emb_cols_hits]
        extra_cols = [c for c in ("ensemble_pred", "votes_binding", "n_members") if c in hits.columns]
        hits_meta_df = hits.loc[:, meta_cols + extra_cols]
        hits_meta_df.to_csv(out_dir / "hits_embeddings.metadata.csv", index=False)

        # convenience: save embeddings as a numpy array and metadata for older tools
        try:
            import numpy as _np

            X_hits = hits_emb_df[[c for c in hits_emb_df.columns if c != "mol_id"]].astype(float).values
            _np.save(str(out_dir / "hits_embeddings.npy"), X_hits)
            hits_meta_df.to_csv(out_dir / "merged_embeddings_meta.csv", index=False)
        except Exception:
            pass

        print(f"Wrote hit embeddings CSV: {out_dir / 'hits_embeddings.csv'} ({len(hits)} rows)")
        print(f"Wrote hit metadata CSV: {out_dir / 'hits_embeddings.metadata.csv'} ({len(hits)} rows)")
    except Exception as e:
        print(f"Failed to write hit-specific embeddings/metadata: {e}")


if __name__ == "__main__":
    main()
