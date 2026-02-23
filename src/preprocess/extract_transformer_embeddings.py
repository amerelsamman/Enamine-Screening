#!/usr/bin/env python3
"""
Extract transformer embeddings from SMILES (project-local copy of PT-CTL logic).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer
import joblib

# Ensure project root is on sys.path so `src` imports work when script is executed directly
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess.utils import ensure_dir, load_config, resolve_path, save_json


def select_device(device_pref: str) -> torch.device:
    if device_pref == "cpu":
        return torch.device("cpu")
    if device_pref == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pool_embeddings(last_hidden: torch.Tensor, attention_mask: torch.Tensor, pooling: str) -> torch.Tensor:
    if pooling == "mean":
        mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
        masked = last_hidden * mask
        summed = masked.sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1.0)
        return summed / counts
    return last_hidden[:, 0, :]


def run(config_path: Path, only_enamine: bool = False, enamine_limit: int | None = None, progress_every: int = 0) -> None:
    config = load_config(config_path)
    paths = config.get("paths", {})

    # processing range/chunk configuration (for chunked runs)
    pcfg = config.get("processing", {}) or {}
    chunk_size_cfg = int(pcfg.get("chunk_size") or 0)
    start_index_cfg = int(pcfg.get("start_index") or 0)
    end_index_cfg = pcfg.get("end_index")
    if end_index_cfg is not None:
        end_index_cfg = int(end_index_cfg)
    elif chunk_size_cfg:
        end_index_cfg = start_index_cfg + chunk_size_cfg

    # Support simplified selectivity preprocess config keys
    dataset_path = resolve_path(paths.get("combined_out") or paths.get("dataset_out"))
    emb_paths = paths.get("embeddings") or {}
    emb_csv = resolve_path(emb_paths.get("csv") or paths.get("embeddings_csv"))
    emb_meta = resolve_path(emb_paths.get("meta") or paths.get("embeddings_meta"))
    enamine_dataset = resolve_path(paths.get("enamine_standardized")) if paths.get("enamine_standardized") else None
    enamine_emb = resolve_path(emb_paths.get("enamine")) if emb_paths.get("enamine") else resolve_path(paths.get("enamine_embeddings")) if paths.get("enamine_embeddings") else None

    tcfg = config.get("transformer", {})
    model_name = tcfg.get("model_name")
    pooling = str(tcfg.get("pooling", "cls")).lower()
    max_length = int(tcfg.get("max_length", 256))
    batch_size = int(tcfg.get("batch_size", 16))
    device = select_device(str(tcfg.get("device", "auto")).lower())

    if emb_csv is not None:
        # If running a chunked range, write to suffixed files so runs don't clobber each other
        if (chunk_size_cfg or end_index_cfg is not None):
            out_start = start_index_cfg
            out_end = end_index_cfg
            emb_csv = emb_csv.parent / f"{emb_csv.stem}.{out_start}-{out_end}{emb_csv.suffix}"
            emb_meta = emb_meta.parent / f"{emb_meta.stem}.{out_start}-{out_end}{emb_meta.suffix}"
        ensure_dir(emb_csv.parent)

    dataset = None
    # we'll stream the dataset for chunked processing to avoid loading entire file
    if not only_enamine:
        if (not chunk_size_cfg) and emb_csv.exists() and emb_meta.exists():
            print(f"Embeddings already exist at {emb_csv} and metadata at {emb_meta}; skipping main dataset embedding")
        else:
            # For chunked runs we'll read in chunks later after model is ready
            dataset = dataset_path

    model_start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()
    model_time = time.time() - model_start
    # model loaded

    if not only_enamine and dataset:
        # stream the dataset in chunks and only process the configured range (if any)
        # prefer a chunked standardized file if the processing range was used during standardization
        if (chunk_size_cfg or end_index_cfg is not None):
            suff = dataset_path.parent / f"{dataset_path.stem}.{start_index_cfg}-{end_index_cfg}{dataset_path.suffix}"
            if suff.exists():
                dataset = suff
            elif dataset_path.exists():
                dataset = dataset_path
            else:
                raise FileNotFoundError(
                    f"Chunked standardized dataset not found: {suff}. Run standardization for the configured range first."
                )
        else:
            dataset = dataset_path
        ensure_dir(emb_csv.parent)
        reader = pd.read_csv(dataset, chunksize=5000)
        first_write = True
        first_meta_write = True
        emb_dim = None
        processed = 0
        pevery = int(progress_every or 0)
        start_time_ds = time.time()
        for chunk_df in reader:
            if "mol_id" not in chunk_df.columns:
                raise RuntimeError("Dataset must include 'mol_id' column for chunked embedding")
            if end_index_cfg is not None:
                sel = chunk_df[(chunk_df["mol_id"] >= start_index_cfg) & (chunk_df["mol_id"] < end_index_cfg)]
            else:
                sel = chunk_df[chunk_df["mol_id"] >= start_index_cfg]
            if sel.empty:
                continue
            # write metadata rows for this selection
            sel.to_csv(emb_meta, index=False, mode="w" if first_meta_write else "a", header=first_meta_write)
            first_meta_write = False
            smiles_local = sel["smiles"].astype(str).tolist()
            ids_local = sel["mol_id"].values
            for i in range(0, len(smiles_local), batch_size):
                batch = smiles_local[i:i + batch_size]
                encoded = tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}
                with torch.no_grad():
                    outputs = model(**encoded)
                    pooled = pool_embeddings(outputs.last_hidden_state, encoded["attention_mask"], pooling)
                arr = pooled.cpu().numpy()
                if emb_dim is None:
                    emb_dim = arr.shape[1]
                    cols = [f"trans_{j}" for j in range(emb_dim)]
                df_chunk = pd.DataFrame(arr, columns=cols)
                df_chunk.insert(0, "mol_id", ids_local[i:i + len(df_chunk)])
                df_chunk.to_csv(emb_csv, index=False, mode="w" if first_write else "a", header=first_write)
                first_write = False
                processed += len(df_chunk)
                if pevery and processed % pevery == 0:
                    elapsed_now = time.time() - start_time_ds
                    rate = elapsed_now / max(processed, 1)
                    print(f"Main dataset embedding progress: {processed} molecules processed — {rate:.4f} s/emb")
                # free intermediate tensors
                del encoded
                del outputs
                del pooled
                del arr
                try:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                except Exception:
                    pass
        elapsed = time.time() - start_time_ds
        if processed:
            metrics = {
                "model_name": model_name,
                "pooling": pooling,
                "max_length": max_length,
                "batch_size": batch_size,
                "device": str(device),
                "num_molecules": int(processed),
                "embedding_dim": int(emb_dim or 0),
                "elapsed_seconds": elapsed,
                "molecules_per_second": float(processed / max(elapsed, 1e-6)),
                "output_embeddings": str(emb_csv),
            }
            save_json(metrics, emb_csv.parent / "transformer_benchmark.json")
            print(f"Embeddings saved: {emb_csv}")
            print(f"Metadata saved: {emb_meta}")
        else:
            print("No embeddings were produced for the main dataset")

    if enamine_dataset and enamine_emb:
        try:
            if not enamine_dataset.exists():
                print(f"Configured Enamine dataset not found: {enamine_dataset}; skipping enamine embedding")
            else:
                print(f"Embedding Enamine dataset {enamine_dataset} -> {enamine_emb}")
                enamine_df = pd.read_csv(enamine_dataset)
                if "smiles" not in enamine_df.columns:
                    sm_col = next((c for c in enamine_df.columns if c.lower() in ("smiles", "smile", "smi", "sm")), enamine_df.columns[0])
                else:
                    sm_col = "smiles"
                enamine_df = enamine_df.rename(columns={sm_col: "smiles"})
                enamine_df = enamine_df.dropna(subset=["smiles"]).copy()
                enamine_df = enamine_df.drop_duplicates(subset=["smiles"]).reset_index(drop=True)
                if enamine_limit is not None and enamine_limit > 0:
                    enamine_df = enamine_df.head(enamine_limit)
                smiles_list2 = enamine_df["smiles"].astype(str).tolist()
                total2 = len(smiles_list2)
                start2 = time.time()
                ensure_dir(enamine_emb.parent)
                first_write = True
                emb_dim = None
                processed = 0
                for i in range(0, total2, batch_size):
                    batch = smiles_list2[i:i + batch_size]
                    encoded = tokenizer(
                        batch,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                    )
                    encoded = {k: v.to(device) for k, v in encoded.items()}
                    with torch.no_grad():
                        outputs = model(**encoded)
                        pooled = pool_embeddings(outputs.last_hidden_state, encoded["attention_mask"], pooling)
                    arr = pooled.cpu().numpy()
                    if emb_dim is None:
                        emb_dim = arr.shape[1]
                        cols = [f"trans_{j}" for j in range(emb_dim)]
                    df_chunk = pd.DataFrame(arr, columns=cols)
                    if "mol_id" in enamine_df.columns:
                        df_chunk.insert(0, "mol_id", enamine_df.iloc[i:i+len(df_chunk)]["mol_id"].values)
                    else:
                        df_chunk.insert(0, "mol_id", range(i, i + len(df_chunk)))
                    df_chunk.to_csv(enamine_emb, index=False, mode="w" if first_write else "a", header=first_write)
                    first_write = False
                    processed += len(df_chunk)
                    pevery2 = int(progress_every or 0)
                    if pevery2 and processed % pevery2 == 0:
                        elapsed_now2 = time.time() - start2
                        rate2 = elapsed_now2 / max(processed, 1)
                        print(f"Enamine embedding progress: {processed}/{total2} molecules processed — {rate2:.4f} s/emb")
                    pass
                elapsed2 = time.time() - start2
                if emb_dim is None:
                    hid = getattr(model.config, "hidden_size", None) or 0
                    cols = [f"trans_{j}" for j in range(int(hid))]
                    emb_df2 = pd.DataFrame(columns=["mol_id"] + cols)
                    emb_df2.to_csv(enamine_emb, index=False)
                enamine_df.to_csv(enamine_emb.parent / (enamine_emb.stem + ".metadata.csv"), index=False)
                print(f"Enamine embeddings saved: {enamine_emb}")
        except Exception as e:
            print(f"Failed embedding Enamine dataset: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract transformer embeddings")
    parser.add_argument("--config", type=str, default="config_selectivity_embeddings.yaml")
    parser.add_argument("--only-enamine", action="store_true", help="Only embed the configured enamine_standardized file and skip main dataset embedding")
    parser.add_argument("--progress-every", type=int, default=0, help="Print progress every N molecules processed")
    args = parser.parse_args()

    run(Path(args.config), only_enamine=bool(getattr(args, "only_enamine", False)), progress_every=getattr(args, "progress_every", 0))


if __name__ == "__main__":
    main()
