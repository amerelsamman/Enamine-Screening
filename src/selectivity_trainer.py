from pathlib import Path
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
import pandas as pd
from .config_utils import ensure_dir, set_seed
from .data import load_embeddings, get_pdb_df
from .model import MetricLearningModel, compute_triplet_loss, sample_indices_by_class
from .eval import save_ligand_outputs
from .trainer import Trainer
import json
import yaml
import argparse
import sys


class SelectivityTrainer:
    def __init__(self, config: dict):
        self.cfg = config

    def make_scaler(self, scale_features: bool):
        return StandardScaler() if scale_features else None

    def apply_scaler(self, scaler, X, fit=False):
        if scaler is None:
            return X
        if fit:
            return scaler.fit_transform(X)
        return scaler.transform(X)

    def run_selectivity(self, emb_csv: Path, emb_meta: Path, out_dir: Path, init_checkpoint=None, init_scaler=None):
        """
        Compute frozen projections by running `emb_csv` through the provided binding
        `init_checkpoint` (with `init_scaler`) and then run the identical LOO finetune
        procedure used by `Trainer` on those frozen projections.

        Parameters:
        - emb_csv / emb_meta: original transformer embeddings + metadata (same format as load_embeddings expects)
        - init_checkpoint / init_scaler: binding model checkpoint and scaler used to produce frozen projections
        """
        ensure_dir(out_dir)
        cfg = self.cfg
        sel = cfg.get("selectivity", {})
        training = cfg.get("training", {})
        ml = cfg.get("metric_learning", {})

        set_seed(int(sel.get("random_seed") or training.get("random_seed", 42)))

        # require checkpoint+scaler to compute frozen projections
        if init_checkpoint is None or init_scaler is None:
            raise RuntimeError("Selectivity finetune requires both `init_checkpoint` and `init_scaler` to compute frozen projections")

        # load original embeddings
        X_orig, y, merged, emb_cols = load_embeddings(Path(emb_csv), Path(emb_meta))

        # metadata must have a `source` column (values like 'PDB', 'DECOY', 'DEL').
        # Do not infer it automatically; require the user to provide correct labels.
        if "source" not in merged.columns:
            raise RuntimeError(
                "Embeddings metadata missing required 'source' column. "
                "Please add a 'source' column (values like 'PDB', 'DECOY', 'DEL') to the metadata CSV before running selectivity."
            )

        # load scaler and checkpoint used by binding
        try:
            scaler_bind = joblib.load(init_scaler)
        except Exception as e:
            raise RuntimeError(f"Failed to load init scaler: {e}")

        try:
            st = torch.load(init_checkpoint, map_location="cpu")
            state_dict = st
            if isinstance(st, dict) and not any(k.startswith("net.") for k in st.keys()):
                for key in ("model_state", "state_dict", "model"):
                    if key in st:
                        state_dict = st[key]
                        break
        except Exception as e:
            raise RuntimeError(f"Failed to load init checkpoint: {e}")

        # instantiate binding model architecture to extract projections
        cp_proj_dim = int(sel.get("checkpoint_projection_dim", sel.get("projection_dim", 128)))
        hidden_dim = int(sel.get("hidden_dim", ml.get("hidden_dim", 256)))
        dropout = float(sel.get("dropout", ml.get("dropout", 0.3)))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model_bind = MetricLearningModel(X_orig.shape[1], cp_proj_dim, hidden_dim, int(max(y) + 1), dropout).to(device)
        try:
            model_bind.load_state_dict(state_dict)
        except Exception:
            try:
                stripped = {k.replace("module.", ""): v for k, v in state_dict.items()}
                model_bind.load_state_dict(stripped)
            except Exception:
                # continue without failing; projection extractor may still work for parts
                pass

        # compute frozen projections
        model_bind.eval()
        X_scaled = self.apply_scaler(scaler_bind, X_orig, fit=False)
        with torch.no_grad():
            xb = torch.from_numpy(X_scaled).float().to(device)
            try:
                _, proj = model_bind(xb, return_projection=True)
            except Exception:
                # fallback if model returns single tensor
                proj = model_bind(xb)
            proj_np = proj.cpu().numpy()

        # optional scaling of projections
        proj_scaler = StandardScaler() if bool(sel.get("scale_projections", True)) else None
        if proj_scaler is not None:
            proj_np = proj_scaler.fit_transform(proj_np)

        # now run identical LOO finetune loop as Trainer but using proj_np as features
        # We'll mostly mirror Trainer.run_loo_metric behavior here.

        include_pdb = True
        scale_features = bool(sel.get("scale_projections", True))

        pdb_df = get_pdb_df(merged)
        if pdb_df.empty:
            print("No PDB ligands found for selectivity LOO")
            return

        fin_cfg = cfg.get("finetune", {})
        train_sources = fin_cfg.get("train_set_sources") or ["PDB", "DECOY"]
        test_source = fin_cfg.get("test_set_source") or "DEL"
        min_pdb_per_batch = int(fin_cfg.get("min_pdb_per_batch") or 2)
        min_pgk1sel_per_batch = int(fin_cfg.get("min_pgk1sel_per_batch") or 0)
        min_pgk2sel_per_batch = int(fin_cfg.get("min_pgk2sel_per_batch") or 0)
        train_sources_up = [s.upper() for s in train_sources]

        epochs = int(ml.get("epochs") or 50)
        lr = float(ml.get("lr") or 1e-3)
        projection_dim = int(ml.get("projection_dim") or proj_np.shape[1])
        hidden_dim = int(ml.get("hidden_dim") or 256)
        dropout = float(ml.get("dropout") or 0.3)
        alpha = float(ml.get("alpha") or 0.3)
        margin = float(ml.get("margin") or 1.0)
        batch_size = int(ml.get("batch_size") or 64)
        max_per_class = int(ml.get("triplet_max_per_class") or 0)
        use_batch_hard = bool(ml.get("use_batch_hard") or False)

        results = []

        pdb_indices_all = merged.index[merged["source"].astype(str).str.upper() == "PDB"].to_numpy()

        validation_on = ml.get("validation_on", "heldout")

        for _, row in pdb_df.iterrows():
            held_idx = int(row["index"]) if "index" in row else int(row.name)
            ligand_id = str(row.get("ligand_id", held_idx))

            src_up = merged["source"].astype(str).str.upper()
            train_mask = src_up.isin(train_sources_up)
            if "PDB" in train_sources_up:
                train_mask &= (merged.index != held_idx) | (src_up != "PDB")

            train_idx = np.where(train_mask)[0]
            if train_idx.size == 0:
                print(f"No training data for LOO {ligand_id}, skipping")
                continue

            val_decoy_fraction = float(fin_cfg.get("val_decoy_fraction") or 0.0)
            val_decoy_idx = np.array([], dtype=int)
            if val_decoy_fraction > 0.0:
                src_train_up = merged.loc[train_idx, "source"].astype(str).str.upper()
                candidate_mask = src_train_up != "PDB"
                candidate_idx = train_idx[candidate_mask.to_numpy()]
                if candidate_idx.size > 0:
                    n_val = int(round(candidate_idx.size * val_decoy_fraction))
                    n_val = max(0, min(n_val, candidate_idx.size))
                    if n_val > 0:
                        rng_local = np.random.default_rng(int(sel.get("random_seed") or 42) + held_idx + 12345)
                        if n_val < candidate_idx.size:
                            val_decoy_idx = rng_local.choice(candidate_idx, size=n_val, replace=False)
                        else:
                            val_decoy_idx = candidate_idx.copy()
                if val_decoy_idx.size > 0:
                    train_idx = np.setdiff1d(train_idx, val_decoy_idx)

            # For selectivity we use proj_np as X
            if proj_scaler is not None:
                scaler = proj_scaler
                X_train = self.apply_scaler(scaler, proj_np[train_idx], fit=False)
                X_test = self.apply_scaler(scaler, proj_np[[held_idx]], fit=False)
            else:
                scaler = None
                X_train = proj_np[train_idx]
                X_test = proj_np[[held_idx]]

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            X_train_t = torch.from_numpy(X_train).float().to(device)
            y_train_t = torch.from_numpy(y[train_idx]).long().to(device)
            X_test_t = torch.from_numpy(X_test).float().to(device)

            num_classes = int(max(y_train_t.max().item(), int(y_train_t.min().item())) + 1) if y_train_t.numel() else int(max(y) + 1)

            model = MetricLearningModel(proj_np.shape[1], projection_dim, hidden_dim, num_classes, dropout).to(device)
            # try to initialize from checkpoint if it fits
            try:
                model.load_state_dict(state_dict)
            except Exception:
                try:
                    stripped = {k.replace("module.", ""): v for k, v in state_dict.items()}
                    model.load_state_dict(stripped)
                except Exception:
                    pass

            # compute class weights (match Trainer behavior)
            method = str(ml.get('class_weight_method', 'ptctl')).lower()
            max_w = ml.get('max_class_weight', None)
            try:
                if method in ('balanced', 'sklearn'):
                    from sklearn.utils.class_weight import compute_class_weight

                    cw = compute_class_weight('balanced', classes=np.arange(num_classes), y=y[train_idx])
                    if max_w is not None:
                        cw = np.clip(cw, None, float(max_w))
                    weights = torch.tensor(cw, dtype=torch.float32).to(device)
                else:
                    # ptctl / inverse-frequency weighting
                    class_counts = np.bincount(y[train_idx], minlength=num_classes)
                    total = len(train_idx)
                    weights = torch.tensor(
                        [total / (num_classes * class_counts[i]) if class_counts[i] > 0 else 1.0 for i in range(num_classes)],
                        dtype=torch.float32,
                    ).to(device)
            except Exception:
                weights = torch.ones(num_classes, dtype=torch.float32).to(device)

            crit = nn.CrossEntropyLoss(weight=weights)
            opt = optim.Adam(model.parameters(), lr=lr, weight_decay=float(ml.get("weight_decay", 1e-4)))

            rng = np.random.default_rng(int(sel.get("random_seed") or 42) + held_idx)
            pdb_train_mask = np.isin(train_idx, train_idx[(merged.loc[train_idx, "source"].astype(str).str.upper() == "PDB").to_numpy()])
            pdb_train_indices = train_idx[pdb_train_mask] if pdb_train_mask.size > 0 else np.array([], dtype=int)

            best_state = None
            patience = int(ml.get("patience") or 20)
            no_imp = 0
            best = float("inf")

            for ep in range(epochs):
                model.train()
                num_train = len(train_idx)
                num_batches = int(np.ceil(num_train / float(batch_size)))
                for b in range(num_batches):
                    if pdb_train_indices.size > 0 and min_pdb_per_batch > 0:
                        n_pdb_avail = int(pdb_train_indices.size)
                        n_choose = min(n_pdb_avail, int(min_pdb_per_batch))
                        if n_choose == n_pdb_avail:
                            base = pdb_train_indices
                        else:
                            base = rng.choice(pdb_train_indices, size=n_choose, replace=False)

                        # ensure PGK1-selective (class 0) samples are present in every batch
                        if min_pgk1sel_per_batch > 0:
                            pgk1_idxs = train_idx[y[train_idx] == 0]
                            if pgk1_idxs.size > 0:
                                # avoid selecting ones already in base
                                avail_pgk1 = np.setdiff1d(pgk1_idxs, base, assume_unique=False)
                                n_pgk = min(int(min_pgk1sel_per_batch), int(avail_pgk1.size))
                                if n_pgk > 0:
                                    if n_pgk == avail_pgk1.size:
                                        chosen_pgk1 = avail_pgk1
                                    else:
                                        chosen_pgk1 = rng.choice(avail_pgk1, size=n_pgk, replace=False)
                                    base = np.concatenate((base, chosen_pgk1))

                        # ensure PGK2-selective (class 1) samples are present in every batch
                        if min_pgk2sel_per_batch > 0:
                            pgk2_idxs = train_idx[y[train_idx] == 1]
                            if pgk2_idxs.size > 0:
                                avail_pgk2 = np.setdiff1d(pgk2_idxs, base, assume_unique=False)
                                n_pgk2 = min(int(min_pgk2sel_per_batch), int(avail_pgk2.size))
                                if n_pgk2 > 0:
                                    if n_pgk2 == avail_pgk2.size:
                                        chosen_pgk2 = avail_pgk2
                                    else:
                                        chosen_pgk2 = rng.choice(avail_pgk2, size=n_pgk2, replace=False)
                                    base = np.concatenate((base, chosen_pgk2))

                        pool = train_idx[~np.isin(train_idx, base)]
                        needed = int(batch_size - base.size)
                        if needed > 0:
                            if pool.size >= needed:
                                rest = rng.choice(pool, size=needed, replace=False)
                            else:
                                rest = rng.choice(pool, size=needed, replace=True) if pool.size > 0 else np.array([], dtype=int)
                            batch_idx = np.concatenate((base, rest))
                        else:
                            batch_idx = base
                    else:
                        # No enforced PDB sampling — but still ensure PGK1/PGK2-selective inclusion if requested
                        chosen_parts = []
                        if min_pgk1sel_per_batch > 0:
                            pgk1_idxs = train_idx[y[train_idx] == 0]
                            n_pgk = min(int(min_pgk1sel_per_batch), int(pgk1_idxs.size))
                            if n_pgk > 0:
                                if pgk1_idxs.size >= n_pgk:
                                    chosen_pgk1 = rng.choice(pgk1_idxs, size=n_pgk, replace=False)
                                else:
                                    chosen_pgk1 = rng.choice(pgk1_idxs, size=n_pgk, replace=True)
                                chosen_parts.append(chosen_pgk1)

                        if min_pgk2sel_per_batch > 0:
                            pgk2_idxs = train_idx[y[train_idx] == 1]
                            n_pgk2 = min(int(min_pgk2sel_per_batch), int(pgk2_idxs.size))
                            if n_pgk2 > 0:
                                if pgk2_idxs.size >= n_pgk2:
                                    chosen_pgk2 = rng.choice(pgk2_idxs, size=n_pgk2, replace=False)
                                else:
                                    chosen_pgk2 = rng.choice(pgk2_idxs, size=n_pgk2, replace=True)
                                chosen_parts.append(chosen_pgk2)

                        if chosen_parts:
                            chosen = np.concatenate(chosen_parts)
                            chosen = np.unique(chosen)
                            rest_n = batch_size - len(chosen)
                            rest_pool = np.setdiff1d(train_idx, chosen)
                            if rest_n > 0:
                                if rest_pool.size >= rest_n:
                                    rest = rng.choice(rest_pool, size=rest_n, replace=False)
                                else:
                                    rest = rng.choice(rest_pool, size=rest_n, replace=True) if rest_pool.size > 0 else np.array([], dtype=int)
                            else:
                                rest = np.array([], dtype=int)
                            batch_idx = np.concatenate((chosen, rest))
                        else:
                            if train_idx.size >= batch_size:
                                batch_idx = rng.choice(train_idx, size=batch_size, replace=False)
                            else:
                                batch_idx = rng.choice(train_idx, size=batch_size, replace=True)

                    xb = torch.from_numpy(self.apply_scaler(scaler, proj_np[batch_idx], fit=False)).float().to(device)
                    yb = torch.from_numpy(y[batch_idx]).long().to(device)

                    opt.zero_grad()
                    logits, proj = model(xb, return_projection=True)
                    c_loss = crit(logits, yb)
                    if use_batch_hard:
                        trip_loss = compute_triplet_loss(proj, yb, margin=margin)
                    else:
                        trip_idx = sample_indices_by_class(yb, max_per_class, int(sel.get("random_seed", 42)) + ep)
                        trip_proj = proj[trip_idx]
                        trip_lbl = yb[trip_idx]
                        trip_loss = compute_triplet_loss(trip_proj, trip_lbl, margin=margin)
                    loss = alpha * trip_loss + (1 - alpha) * c_loss
                    loss.backward()
                    opt.step()

                # validation (use same logic as Trainer: holdout / pdb / combined)
                model.eval()
                if val_decoy_idx.size > 0:
                    val_indices_for_eval = np.concatenate(([held_idx], val_decoy_idx))
                else:
                    val_indices_for_eval = None

                try:
                    if validation_on == "pdb":
                        if val_indices_for_eval is not None:
                            eval_idx = val_indices_for_eval
                        else:
                            eval_idx = pdb_indices_all
                        if eval_idx.size == 0:
                            val_loss = float("inf")
                        else:
                            X_pdb_val = self.apply_scaler(scaler, proj_np[eval_idx], fit=False)
                            xb_pdb = torch.from_numpy(X_pdb_val).float().to(device)
                            y_pdb = torch.from_numpy(y[eval_idx]).long().to(device)
                            crit_val = nn.CrossEntropyLoss()
                            batch_val = int(max(32, batch_size))
                            losses = []
                            for i in range(0, xb_pdb.size(0), batch_val):
                                xb_b = xb_pdb[i : i + batch_val]
                                yb_b = y_pdb[i : i + batch_val]
                                with torch.no_grad():
                                    logits_b = model(xb_b)
                                    l = float(crit_val(logits_b, yb_b).item())
                                losses.append(l * xb_b.size(0))
                            val_loss = sum(losses) / float(xb_pdb.size(0)) if xb_pdb.size(0) > 0 else float("inf")
                    elif validation_on == "holdout":
                        if val_indices_for_eval is not None:
                            eval_idx = val_indices_for_eval
                            X_eval = torch.from_numpy(self.apply_scaler(scaler, proj_np[eval_idx], fit=False)).float().to(device)
                            y_eval = torch.from_numpy(y[eval_idx]).long().to(device)
                            crit_hold = nn.CrossEntropyLoss()
                            with torch.no_grad():
                                logits_eval = model(X_eval)
                                val_loss = float(crit_hold(logits_eval, y_eval).item())
                        else:
                            xb_test = X_test_t
                            y_test_t = torch.from_numpy(np.array([y[held_idx]])).long().to(device)
                            crit_hold = nn.CrossEntropyLoss()
                            with torch.no_grad():
                                logits_test = model(xb_test)
                                val_loss = float(crit_hold(logits_test, y_test_t).item())
                    else:
                        if val_indices_for_eval is not None:
                            eval_idx = val_indices_for_eval
                            X_tr_val = torch.from_numpy(self.apply_scaler(scaler, proj_np[eval_idx], fit=False)).float().to(device)
                            y_tr_val = torch.from_numpy(y[eval_idx]).long().to(device)
                        else:
                            X_tr_val = torch.from_numpy(self.apply_scaler(scaler, proj_np[train_idx], fit=False)).float().to(device)
                            y_tr_val = torch.from_numpy(y[train_idx]).long().to(device)
                        with torch.no_grad():
                            val_logits, val_proj = model(X_tr_val, return_projection=True)
                            crit_val = nn.CrossEntropyLoss()
                            val_class_loss = crit_val(val_logits, y_tr_val)
                            val_trip_idx = sample_indices_by_class(y_tr_val, max_per_class, int(sel.get("random_seed", 42)) + ep)
                            val_trip_proj = val_proj[val_trip_idx]
                            val_trip_lbl = y_tr_val[val_trip_idx]
                            val_triplet_loss = compute_triplet_loss(val_trip_proj, val_trip_lbl, margin=margin)
                            val_loss = float((alpha * val_triplet_loss + (1 - alpha) * val_class_loss).item())
                except Exception:
                    val_loss = float("inf")

                improved = val_loss < best
                if improved:
                    best = val_loss
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    no_imp = 0
                else:
                    no_imp += 1

                if no_imp >= int(ml.get("patience", 20)):
                    break

            if best_state is not None:
                model.load_state_dict(best_state)

            # save per-LOO outputs in same layout as Trainer
            run_dir = out_dir / "loo" / ligand_id
            ensure_dir(run_dir)
            torch.save(model.state_dict(), run_dir / "best_model_finetuned.pth")
            try:
                joblib.dump(scaler, run_dir / "scaler.pkl")
            except Exception:
                pass

            # evaluate on all PDB and on non-PDB (DEL/decoys)
            model.eval()
            with torch.no_grad():
                pdb_inds_all = merged.index[merged["source"].astype(str).str.upper() == "PDB"].to_numpy()
                X_pdb_all = self.apply_scaler(scaler, proj_np[pdb_inds_all], fit=False)
                xb = torch.from_numpy(X_pdb_all).float().to(device)
                logits = model(xb)
                probs_pdb = torch.softmax(logits, dim=1).cpu().numpy()
                preds_pdb = probs_pdb.argmax(axis=1)

                save_ligand_outputs(merged.loc[pdb_inds_all].reset_index(drop=True), y[pdb_inds_all], preds_pdb, probs_pdb, run_dir / "reports", class_names=None, plot_dpi=int(cfg.get("evaluation", {}).get("plot_dpi", 150)))

            # test set (configured test source, e.g., DEL)
            non_pdb_mask = merged["source"].astype(str).str.upper() == test_source.upper()
            non_pdb_idx = np.where(non_pdb_mask)[0]
            if non_pdb_idx.size > 0:
                X_non = self.apply_scaler(scaler, proj_np[non_pdb_idx], fit=False)
                with torch.no_grad():
                    xb = torch.from_numpy(X_non).float().to(device)
                    logits = model(xb)
                    probs_non = torch.softmax(logits, dim=1).cpu().numpy()
                    preds_non = probs_non.argmax(axis=1)
                rows = []
                for j, di in enumerate(non_pdb_idx):
                    rows.append({
                        "mol_id": int(merged.iloc[di].get("mol_id", -1)),
                        "smiles": merged.iloc[di].get("smiles", ""),
                        "true": int(merged.iloc[di].get("selectivity", 0)) if "selectivity" in merged.columns else None,
                        "pred": int(preds_non[j]),
                        "prob_max": float(probs_non[j].max()),
                        "probabilities": probs_non[j].tolist(),
                    })

                pd.DataFrame(rows).to_csv(run_dir / "del_predictions.csv", index=False)
                del_summary = {"n_total": int(len(rows)), "n_pred_binding": int(sum(1 for r in rows if r["pred"] != 0))}
                import json

                with open(run_dir / "del_summary.json", "w", encoding="utf-8") as f:
                    json.dump(del_summary, f, indent=2)

                try:
                    true_vals = [r["true"] for r in rows if r["true"] is not None]
                    pred_vals = [r["pred"] for r in rows if r["true"] is not None]
                    if len(true_vals) > 0:
                        from sklearn.metrics import confusion_matrix

                        cm = confusion_matrix(true_vals, pred_vals)
                        pd.DataFrame(cm).to_csv(run_dir / "del_confusion_matrix.csv", index=False)
                        class_names = [str(i) for i in range(cm.shape[0])]
                        import matplotlib.pyplot as plt
                        import seaborn as sns

                        fig, ax = plt.subplots(figsize=(4 + cm.shape[0], 4))
                        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
                        ax.set_xlabel("Predicted")
                        ax.set_ylabel("True")
                        plt.tight_layout()
                        plt.savefig(run_dir / "del_confusion_matrix.png", dpi=int(cfg.get("evaluation", {}).get("plot_dpi", 150)))
                        plt.close()
                except Exception:
                    pass

                # decoys
                try:
                    decoy_mask = merged["source"].astype(str).str.upper() == "DECOY"
                    decoy_idx = np.where(decoy_mask)[0]
                    if decoy_idx.size > 0:
                        X_dec = self.apply_scaler(scaler, proj_np[decoy_idx], fit=False)
                        with torch.no_grad():
                            xb = torch.from_numpy(X_dec).float().to(device)
                            logits = model(xb)
                            probs_dec = torch.softmax(logits, dim=1).cpu().numpy()
                            preds_dec = probs_dec.argmax(axis=1)

                        dec_rows = []
                        for j, di in enumerate(decoy_idx):
                            dec_rows.append({
                                "mol_id": int(merged.iloc[di].get("mol_id", -1)),
                                "smiles": merged.iloc[di].get("smiles", ""),
                                "true": int(merged.iloc[di].get("selectivity", 0)) if "selectivity" in merged.columns else None,
                                "pred": int(preds_dec[j]),
                                "prob_max": float(probs_dec[j].max()),
                                "probabilities": probs_dec[j].tolist(),
                            })

                        reports_dir = run_dir / "reports"
                        try:
                            pd.DataFrame(dec_rows).to_csv(reports_dir / "decoy_predictions.csv", index=False)
                        except Exception:
                            pd.DataFrame(dec_rows).to_csv(run_dir / "decoy_predictions.csv", index=False)

                        try:
                            from sklearn.metrics import confusion_matrix

                            true_vals_d = [r["true"] for r in dec_rows if r["true"] is not None]
                            pred_vals_d = [r["pred"] for r in dec_rows if r["true"] is not None]
                            if len(true_vals_d) > 0:
                                cm_d = confusion_matrix(true_vals_d, pred_vals_d)
                                pd.DataFrame(cm_d).to_csv(reports_dir / "decoy_confusion_matrix.csv", index=False)
                                class_names_d = [str(i) for i in range(cm_d.shape[0])]
                                import matplotlib.pyplot as plt
                                import seaborn as sns

                                fig, ax = plt.subplots(figsize=(4 + cm_d.shape[0], 4))
                                sns.heatmap(cm_d, annot=True, fmt="d", cmap="Blues", xticklabels=class_names_d, yticklabels=class_names_d, ax=ax)
                                ax.set_xlabel("Predicted")
                                ax.set_ylabel("True")
                                plt.tight_layout()
                                plt.savefig(reports_dir / "decoy_confusion_matrix.png", dpi=int(cfg.get("evaluation", {}).get("plot_dpi", 150)))
                                plt.close()
                        except Exception:
                            pass
                except Exception:
                    pass

            # final prediction on held-out
            model.eval()
            with torch.no_grad():
                logits = model(X_test_t)
                probs_test = torch.softmax(logits, dim=1).cpu().numpy()
                pred_test = int(probs_test.argmax(axis=1)[0])

            results.append({"ligand_id": ligand_id, "true": int(y[held_idx]), "pred": pred_test, "prob": probs_test.tolist()})
            print(f"LOO {ligand_id}: true={int(y[held_idx])} pred={pred_test} p_max={max(probs_test[0]):.3f}")

        # save artifacts
        ensure_dir(out_dir)
        torch.save(model.state_dict(), Path(out_dir) / "best_model_selectivity.pth")
        try:
            if proj_scaler is not None:
                joblib.dump(proj_scaler, Path(out_dir) / "scaler_proj.pkl")
        except Exception:
            pass

        # save projections and LOO summary
        try:
            dfp = pd.DataFrame(proj_np)
            dfp["mol_id"] = merged["mol_id"].values
            dfp["selectivity"] = y
            dfp.to_csv(Path(out_dir) / "projections_all.csv", index=False)
        except Exception:
            pass

        loo_out = Path(out_dir) / "loo_results.csv"
        pd.DataFrame(results).to_csv(loo_out, index=False)
        # summary
        if results:
            df_res = pd.DataFrame(results)
            acc = (df_res['true'] == df_res['pred']).mean()
            summary = {"accuracy": float(acc), "n": int(len(df_res))}
        else:
            summary = {"accuracy": None, "n": 0}
        with open(Path(out_dir) / "loo_summary.json", "w") as fh:
            json.dump(summary, fh, indent=2)

        # aggregate per-LOO majority votes and build ensemble artifact (same as Trainer)
        try:
            Trainer(self.cfg).aggregate_majority_votes(out_dir)
        except Exception:
            pass

        print(f"Selectivity LOO complete. Wrote projections and LOO results to {out_dir}")


def load_config(path: Path):
    if not Path(path).exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def run_from_config(config_path: str):
    cfg = load_config(Path(config_path))
    # required finetune keys
    fin = cfg.get("finetune", {})
    init_checkpoint = fin.get("init_checkpoint")
    init_scaler = fin.get("init_scaler")
    if init_checkpoint is None or init_scaler is None:
        raise RuntimeError("`finetune.init_checkpoint` and `finetune.init_scaler` must be set in the config")
    if not Path(init_checkpoint).exists():
        raise FileNotFoundError(f"Initial checkpoint not found: {init_checkpoint}")
    if not Path(init_scaler).exists():
        raise FileNotFoundError(f"Initial scaler not found: {init_scaler}")

    data_cfg = cfg.get("data", {})
    emb_csv = data_cfg.get("embeddings_csv")
    emb_meta = data_cfg.get("embeddings_meta")
    if emb_csv is None or emb_meta is None:
        raise RuntimeError("`data.embeddings_csv` and `data.embeddings_meta` must be set in the config")
    if not Path(emb_csv).exists():
        raise FileNotFoundError(f"Embeddings CSV not found: {emb_csv}")
    if not Path(emb_meta).exists():
        raise FileNotFoundError(f"Embeddings metadata not found: {emb_meta}")

    out_dir = Path(fin.get("output_dir", "models/selectivity/"))
    ensure_dir(out_dir)

    trainer = SelectivityTrainer(cfg)
    trainer.run_selectivity(Path(emb_csv), Path(emb_meta), out_dir, init_checkpoint=init_checkpoint, init_scaler=init_scaler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run selectivity finetune from config YAML")
    parser.add_argument("--config", required=True, help="Path to config_selectivity.yaml")
    args = parser.parse_args()
    try:
        run_from_config(args.config)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        raise
