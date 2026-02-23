from pathlib import Path
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from .config_utils import ensure_dir, set_seed
from .data import load_embeddings, get_pdb_df
from .model import MetricLearningModel, compute_triplet_loss, sample_indices_by_class
from .eval import save_ligand_outputs
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class Trainer:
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

    def run_loo_metric(self, emb_csv: Path, emb_meta: Path, out_dir: Path, init_checkpoint=None, init_scaler=None):
        ensure_dir(out_dir)
        cfg = self.cfg
        training = cfg.get("training", {})
        ml = cfg.get("metric_learning", {})
        set_seed(int(training.get("random_seed", 42)))
        seed_base = int(training.get("random_seed", 42))

        # enforce strict requirement: finetune must be initialized from a pretrainer
        # artifact to avoid data-leakage. Do not fallback to searching or defaults.
        if init_checkpoint is None or init_scaler is None:
            raise RuntimeError(
                "LOO finetune requires both `init_checkpoint` and `init_scaler` paths to be provided. "
                "Set them in config under `finetune.init_checkpoint` and `finetune.init_scaler`, "
                "or pass `--init-checkpoint` and `--init-scaler` on the CLI. Refusing to run without these."
            )

        X, y, merged, emb_cols = load_embeddings(emb_csv, emb_meta)

        # optionally load initial checkpoint and scaler provided by user
        scaler_pre = None
        if init_scaler is not None:
            try:
                scaler_pre = joblib.load(init_scaler)
                print(f"Using provided scaler: {init_scaler}")
            except Exception:
                print(f"Failed to load provided scaler: {init_scaler}")

        checkpoint_state = None
        if init_checkpoint is not None:
            try:
                st = torch.load(init_checkpoint, map_location="cpu")
                # unwrap common dict wrappers
                state_dict = st
                if isinstance(st, dict) and not any(k.startswith("net.") for k in st.keys()):
                    for key in ("model_state", "state_dict", "model"):
                        if key in st:
                            state_dict = st[key]
                            break
                checkpoint_state = state_dict
                print(f"Loaded checkpoint: {init_checkpoint}")
            except Exception:
                print(f"Failed to load checkpoint: {init_checkpoint}")

        include_pdb = bool(training.get("include_pdb_in_training", True))
        scale_features = bool(training.get("scale_features", True))

        pdb_df = get_pdb_df(merged)
        if pdb_df.empty:
            print("No PDB ligands found")
            return

        # finetune data source selection: allow config to restrict which sources
        fin_cfg = cfg.get("finetune", {})
        train_sources = fin_cfg.get("train_set_sources", ["PDB", "DECOY"]) or ["PDB", "DECOY"]
        test_source = fin_cfg.get("test_set_source", "DEL")
        # minimum number of non-held-out PDB ligands to include in each batch
        min_pdb_per_batch = int(fin_cfg.get("min_pdb_per_batch", 2))
        # normalize to uppercase for comparisons
        train_sources_up = [s.upper() for s in train_sources]
        test_source_up = str(test_source).upper()

        epochs = int(ml.get("epochs", 50))
        lr = float(ml.get("lr", 1e-3))
        projection_dim = int(ml.get("projection_dim", 128))
        hidden_dim = int(ml.get("hidden_dim", 256))
        dropout = float(ml.get("dropout", 0.3))
        alpha = float(ml.get("alpha", 0.3))
        margin = float(ml.get("margin", 1.0))
        batch_size = int(ml.get("batch_size", 64))
        max_per_class = int(ml.get("triplet_max_per_class", 0))
        use_batch_hard = bool(ml.get("use_batch_hard", False))

        results = []

        # prepare PDB indices for validation (all PDB ligand positions)
        pdb_indices_all = merged.index[merged["source"].astype(str).str.upper() == "PDB"].to_numpy()
        if pdb_indices_all.size == 0:
            print("Warning: no PDB ligands found for validation pool")

        # validation mode: 'heldout' (default) uses held-out ligand prob_true,
        # 'pdb' uses average cross-entropy loss on whole PDB set (including held-out)
        validation_on = ml.get("validation_on", "heldout")

        for _, row in pdb_df.iterrows():
            held_idx = int(row["index"]) if "index" in row else int(row.name)
            ligand_id = str(row.get("ligand_id", held_idx))

            # Build training mask from configured train sources (case-insensitive)
            src_up = merged["source"].astype(str).str.upper()
            train_mask = src_up.isin(train_sources_up)
            # exclude the held-out ligand from training
            if "PDB" in train_sources_up:
                train_mask &= (merged.index != held_idx) | (src_up != "PDB")

            train_idx = np.where(train_mask)[0]
            if train_idx.size == 0:
                print(f"No training data for LOO {ligand_id}, skipping")
                continue

            # Optionally carve out a validation set from non-PDB (decoys) to
            # be used together with the held-out PDB ligand for early stopping.
            # Controlled by `finetune.val_decoy_fraction` (0.0 means no split).
            val_decoy_fraction = float(fin_cfg.get("val_decoy_fraction", 0.0))
            val_decoy_idx = np.array([], dtype=int)
            if val_decoy_fraction > 0.0:
                # candidate decoy indices among the current training indices
                src_train_up = merged.loc[train_idx, "source"].astype(str).str.upper()
                candidate_mask = src_train_up != "PDB"
                candidate_idx = train_idx[candidate_mask.to_numpy()]
                if candidate_idx.size > 0:
                    n_val = int(round(candidate_idx.size * val_decoy_fraction))
                    n_val = max(0, min(n_val, candidate_idx.size))
                    if n_val > 0:
                        rng_local = np.random.default_rng(seed_base + held_idx + 12345)
                        if n_val < candidate_idx.size:
                            val_decoy_idx = rng_local.choice(candidate_idx, size=n_val, replace=False)
                        else:
                            val_decoy_idx = candidate_idx.copy()
                if val_decoy_idx.size > 0:
                    # remove validation decoys from the training indices
                    train_idx = np.setdiff1d(train_idx, val_decoy_idx)
                    print(f"LOO {ligand_id}: held-out + {len(val_decoy_idx)} decoys reserved for validation")

            # use provided precomputed scaler if available to avoid leakage
            if scaler_pre is not None:
                scaler = scaler_pre
                print(f"Using provided scaler for LOO {ligand_id}")
                X_train = self.apply_scaler(scaler, X[train_idx], fit=False)
                X_test = self.apply_scaler(scaler, X[[held_idx]], fit=False)
            else:
                scaler = self.make_scaler(scale_features)
                X_train = self.apply_scaler(scaler, X[train_idx], fit=True)
                X_test = self.apply_scaler(scaler, X[[held_idx]], fit=False)

            # tensors
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            X_train_t = torch.from_numpy(X_train).float().to(device)
            y_train_t = torch.from_numpy(y[train_idx]).long().to(device)
            X_test_t = torch.from_numpy(X_test).float().to(device)

            num_classes = int(max(y_train_t.max().item(), int(y_train_t.min().item())) + 1) if y_train_t.numel() else int(max(y) + 1)

            model = MetricLearningModel(X.shape[1], projection_dim, hidden_dim, num_classes, dropout).to(device)
            # If an initial checkpoint was provided, try to load it into the model
            if checkpoint_state is not None:
                try:
                    model.load_state_dict(checkpoint_state)
                    print(f"Loaded init checkpoint state into model for LOO {ligand_id}")
                except Exception:
                    # try stripping common module prefixes
                    try:
                        stripped = {k.replace("module.", ""): v for k, v in checkpoint_state.items()}
                        model.load_state_dict(stripped)
                        print(f"Loaded init checkpoint (stripped module.) into model for LOO {ligand_id}")
                    except Exception:
                        # try keys wrapped under 'model_state' or 'model'
                        if isinstance(checkpoint_state, dict):
                            for key in ("model_state", "state_dict", "model"):
                                if key in checkpoint_state:
                                    try:
                                        model.load_state_dict(checkpoint_state[key])
                                        print(f"Loaded init checkpoint from key '{key}' for LOO {ligand_id}")
                                        break
                                    except Exception:
                                        continue
            # weighted CE: support multiple methods via config `metric_learning.class_weight_method`
            method = str(ml.get('class_weight_method', 'ptctl')).lower()
            max_w = ml.get('max_class_weight', None)
            try:
                if method in ('balanced', 'sklearn'):
                    cw = compute_class_weight('balanced', classes=np.arange(num_classes), y=y[train_idx])
                    if max_w is not None:
                        cw = np.clip(cw, None, float(max_w))
                    weights = torch.tensor(cw, dtype=torch.float32).to(device)
                else:
                    # 'ptctl' or 'inverse' use original inverse-frequency weighting
                    class_counts = np.bincount(y[train_idx], minlength=num_classes)
                    total = len(train_idx)
                    weights = torch.tensor([total / (num_classes * class_counts[i]) if class_counts[i] > 0 else 1.0 for i in range(num_classes)], dtype=torch.float32).to(device)
            except Exception:
                # as a final fallback use equal weights
                weights = torch.ones(num_classes, dtype=torch.float32).to(device)
            crit = nn.CrossEntropyLoss(weight=weights)
            opt = optim.Adam(model.parameters(), lr=lr, weight_decay=float(ml.get("weight_decay", 1e-4)))

            seed_base = int(training.get("random_seed", 42))
            rng = np.random.default_rng(seed_base + held_idx)
            pdb_train_mask = np.isin(train_idx, train_idx[(merged.loc[train_idx, "source"].astype(str).str.upper() == "PDB").to_numpy()])
            pdb_train_indices = train_idx[pdb_train_mask] if pdb_train_mask.size > 0 else np.array([], dtype=int)

            # best metric tracking: three modes supported:
            # - "pdb": minimize CE on full PDB set
            # - "holdout": minimize CE on the single held-out ligand
            # - otherwise: maximize probability assigned to true class for held-out ligand
            best_state = None
            patience = int(ml.get("patience", 20))
            no_imp = 0
            if validation_on == "pdb":
                best = float("inf")
                higher_is_better = False
            elif validation_on == "holdout":
                best = float("inf")
                higher_is_better = False
            else:
                # default: match PT-CTL behavior — minimize combined val loss
                best = float("inf")
                higher_is_better = False

            for ep in range(epochs):
                model.train()
                # simple batching while ensuring a minimum number of PDBs if configured
                num_train = len(train_idx)
                num_batches = int(np.ceil(num_train / float(batch_size)))
                for b in range(num_batches):
                    if pdb_train_indices.size > 0 and min_pdb_per_batch > 0:
                        # choose up to `min_pdb_per_batch` PDB indices (without replacement when possible)
                        n_pdb_avail = int(pdb_train_indices.size)
                        n_choose = min(n_pdb_avail, int(min_pdb_per_batch))
                        if n_choose == n_pdb_avail:
                            base = pdb_train_indices
                        else:
                            base = rng.choice(pdb_train_indices, size=n_choose, replace=False)

                        pool = train_idx[~np.isin(train_idx, base)]
                        needed = int(batch_size - base.size)
                        if needed > 0:
                            if pool.size >= needed:
                                rest = rng.choice(pool, size=needed, replace=False)
                            else:
                                rest = rng.choice(pool, size=needed, replace=True) if pool.size > 0 else np.array([], dtype=int)
                            batch_idx = np.concatenate((base, rest))
                        else:
                            # base already meets or exceeds desired batch size
                            batch_idx = base
                    else:
                        if train_idx.size >= batch_size:
                            batch_idx = rng.choice(train_idx, size=batch_size, replace=False)
                        else:
                            batch_idx = rng.choice(train_idx, size=batch_size, replace=True)

                    xb = torch.from_numpy(self.apply_scaler(scaler, X[batch_idx], fit=False)).float().to(device)
                    yb = torch.from_numpy(y[batch_idx]).long().to(device)

                    opt.zero_grad()
                    logits, proj = model(xb, return_projection=True)
                    c_loss = crit(logits, yb)
                    if use_batch_hard:
                        trip_loss = compute_triplet_loss(proj, yb, margin=margin)
                    else:
                        trip_idx = sample_indices_by_class(yb, max_per_class, int(training.get("random_seed", 42)) + ep)
                        trip_proj = proj[trip_idx]
                        trip_lbl = yb[trip_idx]
                        trip_loss = compute_triplet_loss(trip_proj, trip_lbl, margin=margin)
                    loss = alpha * trip_loss + (1 - alpha) * c_loss
                    loss.backward()
                    opt.step()

                # evaluate according to chosen validation mode
                model.eval()
                # if we carved out decoys for validation, build the validation indices
                if val_decoy_idx.size > 0:
                    val_indices_for_eval = np.concatenate(([held_idx], val_decoy_idx))
                else:
                    val_indices_for_eval = None
                if validation_on == "pdb":
                    # compute CE loss over all PDB ligands (including held-out)
                    try:
                        if val_indices_for_eval is not None:
                            eval_idx = val_indices_for_eval
                        else:
                            eval_idx = pdb_indices_all
                        if eval_idx.size == 0:
                            val_loss = float("inf")
                        else:
                            X_pdb_val = self.apply_scaler(scaler, X[eval_idx], fit=False)
                            xb_pdb = torch.from_numpy(X_pdb_val).float().to(device)
                            y_pdb = torch.from_numpy(y[eval_idx]).long().to(device)
                            # compute in batches to avoid OOM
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
                    except Exception:
                        val_loss = float("inf")

                    improved = val_loss < best
                    if improved:
                        best = val_loss
                        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                        no_imp = 0
                    else:
                        no_imp += 1
                elif validation_on == "holdout":
                    # compute CE loss on the single held-out ligand
                    try:
                        if val_indices_for_eval is not None:
                            eval_idx = val_indices_for_eval
                            X_eval = torch.from_numpy(self.apply_scaler(scaler, X[eval_idx], fit=False)).float().to(device)
                            y_eval = torch.from_numpy(y[eval_idx]).long().to(device)
                            crit_hold = nn.CrossEntropyLoss()
                            # average CE across the evaluation set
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
                    except Exception:
                        val_loss = float("inf")

                    improved = val_loss < best
                    if improved:
                        best = val_loss
                        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                        no_imp = 0
                    else:
                        no_imp += 1

                else:
                    # default / PT-CTL: compute combined val loss on training set (triplet + CE)
                    try:
                        if val_indices_for_eval is not None:
                            eval_idx = val_indices_for_eval
                            X_tr_val = torch.from_numpy(self.apply_scaler(scaler, X[eval_idx], fit=False)).float().to(device)
                            y_tr_val = torch.from_numpy(y[eval_idx]).long().to(device)
                        else:
                            X_tr_val = torch.from_numpy(self.apply_scaler(scaler, X[train_idx], fit=False)).float().to(device)
                            y_tr_val = torch.from_numpy(y[train_idx]).long().to(device)
                        with torch.no_grad():
                            val_logits, val_proj = model(X_tr_val, return_projection=True)
                            crit_val = nn.CrossEntropyLoss()
                            val_class_loss = crit_val(val_logits, y_tr_val)
                            val_trip_idx = sample_indices_by_class(y_tr_val, max_per_class, int(training.get("random_seed", 42)) + ep)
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

                if no_imp >= patience:
                    break

            if best_state is not None:
                model.load_state_dict(best_state)

            # save per-LOO outputs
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
                # all PDB (use DataFrame index positions)
                pdb_inds_all = merged.index[merged["source"].astype(str).str.upper() == "PDB"].to_numpy()
                X_pdb_all = self.apply_scaler(scaler, X[pdb_inds_all], fit=False)
                xb = torch.from_numpy(X_pdb_all).float().to(device)
                logits = model(xb)
                probs_pdb = torch.softmax(logits, dim=1).cpu().numpy()
                preds_pdb = probs_pdb.argmax(axis=1)

                # ensure ordering matches preds by indexing with pdb_inds_all
                save_ligand_outputs(merged.loc[pdb_inds_all].reset_index(drop=True), y[pdb_inds_all], preds_pdb, probs_pdb, run_dir / "reports", class_names=None, plot_dpi=int(cfg.get("evaluation", {}).get("plot_dpi", 150)))

            # test set (configured test source, e.g., DEL)
            non_pdb_mask = merged["source"].astype(str).str.upper() == test_source_up
            non_pdb_idx = np.where(non_pdb_mask)[0]
            if non_pdb_idx.size > 0:
                X_non = self.apply_scaler(scaler, X[non_pdb_idx], fit=False)
                with torch.no_grad():
                    xb = torch.from_numpy(X_non).float().to(device)
                    logits = model(xb)
                    probs_non = torch.softmax(logits, dim=1).cpu().numpy()
                    preds_non = probs_non.argmax(axis=1)
                # write DEL predictions csv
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
                import json

                # save predictions
                pd.DataFrame(rows).to_csv(run_dir / "del_predictions.csv", index=False)
                del_summary = {"n_total": int(len(rows)), "n_pred_binding": int(sum(1 for r in rows if r["pred"] != 0))}
                with open(run_dir / "del_summary.json", "w", encoding="utf-8") as f:
                    json.dump(del_summary, f, indent=2)

                # confusion matrix for DEL + decoys (non-PDB)
                try:
                    true_vals = [r["true"] for r in rows if r["true"] is not None]
                    pred_vals = [r["pred"] for r in rows if r["true"] is not None]
                    if len(true_vals) > 0:
                        cm = confusion_matrix(true_vals, pred_vals)
                        pd.DataFrame(cm).to_csv(run_dir / "del_confusion_matrix.csv", index=False)
                        # plot
                        class_names = [str(i) for i in range(cm.shape[0])]
                        fig, ax = plt.subplots(figsize=(4 + cm.shape[0], 4))
                        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
                        ax.set_xlabel("Predicted")
                        ax.set_ylabel("True")
                        plt.tight_layout()
                        plt.savefig(run_dir / "del_confusion_matrix.png", dpi=int(self.cfg.get("evaluation", {}).get("plot_dpi", 150)))
                        plt.close()
                except Exception:
                    pass

                # Also evaluate decoys separately and save their predictions/confusion into the same reports folder
                try:
                    decoy_mask = merged["source"].astype(str).str.upper() == "DECOY"
                    decoy_idx = np.where(decoy_mask)[0]
                    if decoy_idx.size > 0:
                        X_dec = self.apply_scaler(scaler, X[decoy_idx], fit=False)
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

                        # save decoy predictions next to pdb reports
                        reports_dir = run_dir / "reports"
                        try:
                            pd.DataFrame(dec_rows).to_csv(reports_dir / "decoy_predictions.csv", index=False)
                        except Exception:
                            pd.DataFrame(dec_rows).to_csv(run_dir / "decoy_predictions.csv", index=False)

                        # confusion matrix for decoys saved in reports folder so it sits with pdb outputs
                        try:
                            true_vals_d = [r["true"] for r in dec_rows if r["true"] is not None]
                            pred_vals_d = [r["pred"] for r in dec_rows if r["true"] is not None]
                            if len(true_vals_d) > 0:
                                cm_d = confusion_matrix(true_vals_d, pred_vals_d)
                                pd.DataFrame(cm_d).to_csv(reports_dir / "decoy_confusion_matrix.csv", index=False)
                                class_names_d = [str(i) for i in range(cm_d.shape[0])]
                                fig, ax = plt.subplots(figsize=(4 + cm_d.shape[0], 4))
                                sns.heatmap(cm_d, annot=True, fmt="d", cmap="Blues", xticklabels=class_names_d, yticklabels=class_names_d, ax=ax)
                                ax.set_xlabel("Predicted")
                                ax.set_ylabel("True")
                                plt.tight_layout()
                                plt.savefig(reports_dir / "decoy_confusion_matrix.png", dpi=int(self.cfg.get("evaluation", {}).get("plot_dpi", 150)))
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

        # write summary
        import json

        with open(out_dir / "loo_summary.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        # After all LOO runs, aggregate majority-vote across per-LOO prediction CSVs
        try:
            self.aggregate_majority_votes(out_dir)
        except Exception:
            pass

    def aggregate_majority_votes(self, out_dir: Path):
        """Aggregate majority-vote across LOO prediction CSVs for PDB, DECOY, and DEL.

        Writes outputs under `out_dir/`:
          - ensemble_votes_pdb.csv and confusion matrices
          - ensemble_votes_decoy.csv and confusion matrices
          - ensemble_votes_del.csv and confusion matrices
        """
        out_dir = Path(out_dir)
        loo_root = out_dir / "loo"
        if not loo_root.exists():
            return

        loo_dirs = [d for d in sorted(loo_root.iterdir()) if d.is_dir()]

        # PDB voting: use reports/pdb_preds_vs_true.csv per LOO
        pdb_preds = []
        ligand_ids = None
        for d in loo_dirs:
            p = d / "reports" / "pdb_preds_vs_true.csv"
            if not p.exists():
                continue
            try:
                df = pd.read_csv(p)
            except Exception:
                continue
            if ligand_ids is None:
                ligand_ids = df["ligand_id"].astype(str).tolist()
            pdb_preds.append(df["pred"].astype(int).tolist())

        if pdb_preds and ligand_ids:
            preds_arr = np.array(pdb_preds)
            maj = np.apply_along_axis(lambda x: np.bincount(x).argmax(), 0, preds_arr)
            true = pd.read_csv(loo_dirs[0] / "reports" / "pdb_preds_vs_true.csv")["true"].astype(int).to_numpy()
            df_out = pd.DataFrame({"ligand_id": ligand_ids, "true": true, "pred": maj})
            df_out.to_csv(out_dir / "ensemble_votes_pdb.csv", index=False)
            try:
                cm = confusion_matrix(true, maj)
                pd.DataFrame(cm).to_csv(out_dir / "ensemble_votes_pdb_confusion_matrix.csv", index=False)
                class_names = [str(i) for i in range(cm.shape[0])]
                fig, ax = plt.subplots(figsize=(4 + cm.shape[0], 4))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("True")
                plt.tight_layout()
                plt.savefig(out_dir / "ensemble_votes_pdb_confusion_matrix.png", dpi=int(self.cfg.get("evaluation", {}).get("plot_dpi", 150)))
                plt.close()
            except Exception:
                pass

        # Helper to aggregate non-PDB (decoy/del) by mol_id
        def aggregate_nonpdb(key_name, out_prefix):
            all_mols = set()
            per_model = []
            for d in loo_dirs:
                p = d / "reports" / key_name
                if not p.exists():
                    p = d / key_name
                if not p.exists():
                    continue
                try:
                    df = pd.read_csv(p)
                except Exception:
                    continue
                df["mol_id"] = df["mol_id"].astype(int)
                all_mols.update(df["mol_id"].tolist())
                per_model.append(df.set_index("mol_id")["pred"])

            if not per_model:
                return
            all_mols = sorted(all_mols)
            mat = np.full((len(per_model), len(all_mols)), -1, dtype=int)
            for i, s in enumerate(per_model):
                for j, m in enumerate(all_mols):
                    if m in s.index:
                        mat[i, j] = int(s.loc[m])

            majority = []
            for col in range(mat.shape[1]):
                vals = mat[:, col]
                vals = vals[vals >= 0]
                if len(vals) == 0:
                    majority.append(-1)
                else:
                    majority.append(int(np.bincount(vals).argmax()))

            true = []
            for m in all_mols:
                t = None
                for d in loo_dirs:
                    p = d / "reports" / key_name
                    if not p.exists():
                        p = d / key_name
                    if not p.exists():
                        continue
                    df = pd.read_csv(p)
                    df["mol_id"] = df["mol_id"].astype(int)
                    sub = df[df["mol_id"] == m]
                    if not sub.empty:
                        t = int(sub.iloc[0]["true"]) if "true" in sub.columns else None
                        break
                true.append(t)

            df_out = pd.DataFrame({"mol_id": all_mols, "true": true, "pred": majority})
            df_out.to_csv(out_dir / f"ensemble_votes_{out_prefix}.csv", index=False)
            try:
                valid_idx = [i for i, t in enumerate(true) if t is not None]
                if valid_idx:
                    y_true = np.array([true[i] for i in valid_idx])
                    y_pred = np.array([majority[i] for i in valid_idx])
                    cm = confusion_matrix(y_true, y_pred)
                    pd.DataFrame(cm).to_csv(out_dir / f"ensemble_votes_{out_prefix}_confusion_matrix.csv", index=False)
                    class_names = [str(i) for i in range(cm.shape[0])]
                    fig, ax = plt.subplots(figsize=(4 + cm.shape[0], 4))
                    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("True")
                    plt.tight_layout()
                    plt.savefig(out_dir / f"ensemble_votes_{out_prefix}_confusion_matrix.png", dpi=int(self.cfg.get("evaluation", {}).get("plot_dpi", 150)))
                    plt.close()
            except Exception:
                pass

        aggregate_nonpdb("decoy_predictions.csv", "decoy")
        aggregate_nonpdb("del_predictions.csv", "del")

        # Save an ensemble container built from per-LOO finetuned checkpoints so
        # it can be used directly for inference (screening Enamine etc.). The
        # container stores each member's state_dict and minimal metadata.
        try:
            members = []
            member_ids = []
            for d in loo_dirs:
                pth = d / "best_model_finetuned.pth"
                if not pth.exists():
                    continue
                try:
                    st = torch.load(pth, map_location="cpu")
                    state_dict = st
                    # If the saved checkpoint wraps the state dict under common keys,
                    # try to unwrap to the actual parameter dict.
                    if isinstance(st, dict) and not any(k.startswith("projection.") for k in st.keys()):
                        for key in ("model_state", "state_dict", "model"):
                            if key in st and isinstance(st[key], dict):
                                state_dict = st[key]
                                break
                    if isinstance(state_dict, dict):
                        members.append(state_dict)
                        member_ids.append(d.name)
                except Exception:
                    continue

            if members:
                # Infer model dimensions from first member's parameter shapes when possible
                sd0 = members[0]
                input_dim = None
                hidden_dim = None
                projection_dim = None
                num_classes = None
                try:
                    input_dim = int(sd0["projection.0.weight"].shape[1])
                    hidden_dim = int(sd0["projection.0.weight"].shape[0])
                    projection_dim = int(sd0["projection.6.weight"].shape[0])
                    num_classes = int(sd0["classifier.weight"].shape[0])
                except Exception:
                    # best-effort fallback to config values
                    projection_dim = int(self.cfg.get("metric_learning", {}).get("projection_dim", 128))
                    hidden_dim = int(self.cfg.get("metric_learning", {}).get("hidden_dim", 256))
                    num_classes = int(self.cfg.get("metric_learning", {}).get("num_classes", 2))

                ensemble = {
                    "members": members,
                    "member_ids": member_ids,
                    "metadata": {
                        "input_dim": input_dim,
                        "hidden_dim": hidden_dim,
                        "projection_dim": projection_dim,
                        "num_classes": num_classes,
                        "n_members": len(members),
                    },
                }

                try:
                    torch.save(ensemble, out_dir / "best_model_ensemble.pth")
                    # copy the first available scaler next to the ensemble for convenience
                    for d in loo_dirs:
                        s = d / "scaler.pkl"
                        if s.exists():
                            try:
                                scaler_obj = joblib.load(s)
                                joblib.dump(scaler_obj, out_dir / "scaler.pkl")
                            except Exception:
                                try:
                                    import shutil

                                    shutil.copyfile(str(s), str(out_dir / "scaler.pkl"))
                                except Exception:
                                    pass
                            break
                except Exception:
                    pass
        except Exception:
            pass

    def run_pretrainer(self, emb_csv: Path, emb_meta: Path, out_dir: Path):
        """Run n-fold pretraining on non-PDB data (DEL + decoys).

        Ensures each batch contains at least one DEL compound when available.
        Saves per-fold best model state and scaler under `out_dir/fold_{i}`.
        """
        ensure_dir(out_dir)
        cfg = self.cfg
        pre_cfg = cfg.get("pretrainer", {})
        n_folds = int(pre_cfg.get("n_folds", 5))
        # whether to force one DEL per batch during pretraining
        enforce_del = bool(pre_cfg.get("ensure_del_in_batch", False))
        epochs = int(pre_cfg.get("epochs", 100))
        batch_size = int(pre_cfg.get("batch_size", 64))
        patience = int(pre_cfg.get("patience", 20))
        lr = float(cfg.get("metric_learning", {}).get("lr", 1e-4))
        projection_dim = int(cfg.get("metric_learning", {}).get("projection_dim", 128))
        hidden_dim = int(cfg.get("metric_learning", {}).get("hidden_dim", 256))
        dropout = float(cfg.get("metric_learning", {}).get("dropout", 0.3))
        alpha = float(cfg.get("metric_learning", {}).get("alpha", 0.3))
        margin = float(cfg.get("metric_learning", {}).get("margin", 1.0))
        max_per_class = int(cfg.get("metric_learning", {}).get("triplet_max_per_class", 0))
        use_batch_hard = bool(cfg.get("metric_learning", {}).get("use_batch_hard", False))

        X, y, merged, emb_cols = load_embeddings(emb_csv, emb_meta)

        # seed RNGs for reproducibility
        seed_base = int(cfg.get("training", {}).get("random_seed", 42))
        set_seed(seed_base)

        # restrict to non-PDB rows
        non_pdb_mask = merged["source"].astype(str).str.upper() != "PDB"
        non_pdb_idx = np.where(non_pdb_mask)[0]
        if non_pdb_idx.size == 0:
            print("No non-PDB data found for pretraining; aborting")
            return

        X_non = X[non_pdb_idx]
        y_non = y[non_pdb_idx]

        # stratified k-fold
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=int(cfg.get("training", {}).get("random_seed", 42)))

        fold = 0
        for tr_idx_rel, val_idx_rel in skf.split(non_pdb_idx, y_non):
            fold_dir = Path(out_dir) / f"fold_{fold}"
            ensure_dir(fold_dir)

            train_idx = non_pdb_idx[tr_idx_rel]
            val_idx = non_pdb_idx[val_idx_rel]

            scaler = self.make_scaler(bool(cfg.get("training", {}).get("scale_features", True)))
            X_train = self.apply_scaler(scaler, X[train_idx], fit=True)
            X_val = self.apply_scaler(scaler, X[val_idx], fit=False)

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            num_classes = int(max(y[train_idx].max(), 0)) + 1

            model = MetricLearningModel(X.shape[1], projection_dim, hidden_dim, num_classes, dropout).to(device)

            # weighted loss (configurable method)
            method = str(cfg.get('metric_learning', {}).get('class_weight_method', 'ptctl')).lower()
            max_w = cfg.get('metric_learning', {}).get('max_class_weight', None)
            try:
                if method in ('balanced', 'sklearn'):
                    cw = compute_class_weight('balanced', classes=np.arange(num_classes), y=y[train_idx])
                    if max_w is not None:
                        cw = np.clip(cw, None, float(max_w))
                    weights = torch.tensor(cw, dtype=torch.float32).to(device)
                else:
                    class_counts = np.bincount(y[train_idx], minlength=num_classes)
                    total = len(train_idx)
                    weights = torch.tensor([total / (num_classes * class_counts[i]) if class_counts[i] > 0 else 1.0 for i in range(num_classes)], dtype=torch.float32).to(device)
            except Exception:
                weights = torch.ones(num_classes, dtype=torch.float32).to(device)
            crit = nn.CrossEntropyLoss(weight=weights)
            opt = optim.Adam(model.parameters(), lr=lr, weight_decay=float(cfg.get("metric_learning", {}).get("weight_decay", 1e-4)))

            # prepare DEL indices within training set for batch constraint
            is_del = merged["source"].astype(str).str.upper() == "DEL"
            del_train_mask = np.isin(train_idx, np.where(is_del)[0])
            del_train_indices = train_idx[del_train_mask]

            rng = np.random.default_rng(seed_base + fold)

            best_val = float("inf")
            best_state = None
            epochs_no_imp = 0

            for ep in range(epochs):
                model.train()
                num_train = len(train_idx)
                num_batches = int(np.ceil(num_train / float(batch_size)))

                for b in range(num_batches):
                    # ensure one DEL in batch if available (only when enabled)
                    if enforce_del and del_train_indices.size > 0:
                        del_choice = int(rng.choice(del_train_indices))
                        pool = train_idx[train_idx != del_choice]
                        if pool.size >= (batch_size - 1):
                            rest = rng.choice(pool, size=batch_size - 1, replace=False)
                        else:
                            rest = rng.choice(pool, size=max(0, batch_size - 1), replace=True) if pool.size > 0 else np.array([], dtype=int)
                        batch_idx = np.concatenate(([del_choice], rest))
                    else:
                        if train_idx.size >= batch_size:
                            batch_idx = rng.choice(train_idx, size=batch_size, replace=False)
                        else:
                            batch_idx = rng.choice(train_idx, size=batch_size, replace=True)

                    xb = torch.from_numpy(self.apply_scaler(scaler, X[batch_idx], fit=False)).float().to(device)
                    yb = torch.from_numpy(y[batch_idx]).long().to(device)

                    opt.zero_grad()
                    logits, proj = model(xb, return_projection=True)
                    c_loss = crit(logits, yb)
                    if use_batch_hard:
                        trip_loss = compute_triplet_loss(proj, yb, margin=margin)
                    else:
                        trip_idx = sample_indices_by_class(yb, max_per_class, int(cfg.get("training", {}).get("random_seed", 42)) + ep)
                        trip_proj = proj[trip_idx]
                        trip_lbl = yb[trip_idx]
                        trip_loss = compute_triplet_loss(trip_proj, trip_lbl, margin=margin)
                    loss = alpha * trip_loss + (1 - alpha) * c_loss
                    loss.backward()
                    opt.step()

                # validation loss on val_idx
                model.eval()
                with torch.no_grad():
                    X_val_t = torch.from_numpy(X_val).float().to(device)
                    y_val_t = torch.from_numpy(y[val_idx]).long().to(device)
                    # compute val loss in batches
                    batch_val = max(32, batch_size)
                    val_losses = []
                    for i in range(0, X_val_t.size(0), batch_val):
                        xb_v = X_val_t[i : i + batch_val]
                        yb_v = y_val_t[i : i + batch_val]
                        logits_v = model(xb_v)
                        val_losses.append(float(crit(logits_v, yb_v).item()) * xb_v.size(0))
                    val_loss = sum(val_losses) / float(X_val_t.size(0)) if X_val_t.size(0) > 0 else float("inf")

                if val_loss < best_val:
                    best_val = val_loss
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    epochs_no_imp = 0
                else:
                    epochs_no_imp += 1

                if epochs_no_imp >= patience:
                    break

            # save best fold model and scaler
            if best_state is not None:
                try:
                    model.load_state_dict(best_state)
                except Exception:
                    pass

            # also save training-set predictions + confusion matrix for this fold
            try:
                model.eval()
                with torch.no_grad():
                    X_train_scaled = self.apply_scaler(scaler, X[train_idx], fit=False)
                    xb_tr = torch.from_numpy(X_train_scaled).float().to(device)
                    logits_tr = model(xb_tr)
                    probs_tr = torch.softmax(logits_tr, dim=1).cpu().numpy()
                    preds_tr = probs_tr.argmax(axis=1)

                tr_rows = []
                for j, di in enumerate(train_idx):
                    tr_rows.append({"mol_id": int(merged.iloc[di].get("mol_id", -1)), "smiles": merged.iloc[di].get("smiles", ""), "true": int(merged.iloc[di].get("selectivity", 0)) if "selectivity" in merged.columns else None, "pred": int(preds_tr[j]), "prob_max": float(probs_tr[j].max())})
                pd.DataFrame(tr_rows).to_csv(fold_dir / "train_predictions.csv", index=False)
                # train confusion matrix
                try:
                    tr_true = [r["true"] for r in tr_rows if r["true"] is not None]
                    tr_pred = [r["pred"] for r in tr_rows if r["true"] is not None]
                    if tr_true:
                        cm_tr = confusion_matrix(tr_true, tr_pred)
                        pd.DataFrame(cm_tr).to_csv(fold_dir / "train_confusion_matrix.csv", index=False)
                        class_names_tr = [str(i) for i in range(cm_tr.shape[0])]
                        fig, ax = plt.subplots(figsize=(4 + cm_tr.shape[0], 4))
                        sns.heatmap(cm_tr, annot=True, fmt="d", cmap="Blues", xticklabels=class_names_tr, yticklabels=class_names_tr, ax=ax)
                        ax.set_xlabel("Predicted")
                        ax.set_ylabel("True")
                        plt.tight_layout()
                        plt.savefig(fold_dir / "train_confusion_matrix.png", dpi=int(self.cfg.get("evaluation", {}).get("plot_dpi", 150)))
                        plt.close()
                except Exception:
                    pass
            except Exception:
                pass

            try:
                torch.save(model.state_dict(), fold_dir / "best_model.pth")
            except Exception:
                torch.save(best_state, fold_dir / "best_model.pth")
            try:
                joblib.dump(scaler, fold_dir / "scaler.pkl")
            except Exception:
                pass

            # evaluation on validation fold: preds & confusion matrix
            try:
                model.eval()
                with torch.no_grad():
                    X_val_scaled = self.apply_scaler(scaler, X[val_idx], fit=False)
                    xb = torch.from_numpy(X_val_scaled).float().to(device)
                    logits = model(xb)
                    probs = torch.softmax(logits, dim=1).cpu().numpy()
                    preds = probs.argmax(axis=1)

                rows = []
                for j, di in enumerate(val_idx):
                    rows.append({"mol_id": int(merged.iloc[di].get("mol_id", -1)), "smiles": merged.iloc[di].get("smiles", ""), "true": int(merged.iloc[di].get("selectivity", 0)) if "selectivity" in merged.columns else None, "pred": int(preds[j]), "prob_max": float(probs[j].max())})
                pd.DataFrame(rows).to_csv(fold_dir / "val_predictions.csv", index=False)
                # confusion matrix
                try:
                    tr = [r["true"] for r in rows if r["true"] is not None]
                    pr = [r["pred"] for r in rows if r["true"] is not None]
                    if tr:
                        cm = confusion_matrix(tr, pr)
                        pd.DataFrame(cm).to_csv(fold_dir / "confusion_matrix.csv", index=False)
                        class_names = [str(i) for i in range(cm.shape[0])]
                        fig, ax = plt.subplots(figsize=(4 + cm.shape[0], 4))
                        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
                        ax.set_xlabel("Predicted")
                        ax.set_ylabel("True")
                        plt.tight_layout()
                        plt.savefig(fold_dir / "confusion_matrix.png", dpi=int(self.cfg.get("evaluation", {}).get("plot_dpi", 150)))
                        plt.close()
                except Exception:
                    pass
            except Exception:
                pass

            fold += 1
        # end folds

        # Optional final tuning: train once on the full non-PDB set (no validation)
        final_cfg = pre_cfg.get("final_tuning", {}) or {}
        if bool(final_cfg.get("enabled", False)):
            final_epochs = int(final_cfg.get("epochs", 50))
            print(f"Final tuning enabled: training on full non-PDB data for {final_epochs} epochs")

            # fit scaler on all non-PDB data
            scaler_full = self.make_scaler(bool(cfg.get("training", {}).get("scale_features", True)))
            X_full = self.apply_scaler(scaler_full, X_non, fit=True)
            y_full = y_non

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            num_classes_full = int(max(y_full.max(), 0)) + 1
            model_full = MetricLearningModel(X.shape[1], projection_dim, hidden_dim, num_classes_full, dropout).to(device)

            # weighted loss for full data
            try:
                method_full = str(cfg.get('metric_learning', {}).get('class_weight_method', 'ptctl')).lower()
                max_w_full = cfg.get('metric_learning', {}).get('max_class_weight', None)
                if method_full in ('balanced', 'sklearn'):
                    cw = compute_class_weight('balanced', classes=np.arange(num_classes_full), y=y_full)
                    if max_w_full is not None:
                        cw = np.clip(cw, None, float(max_w_full))
                    weights_full = torch.tensor(cw, dtype=torch.float32).to(device)
                else:
                    class_counts_full = np.bincount(y_full, minlength=num_classes_full)
                    total_full = len(y_full)
                    weights_full = torch.tensor([total_full / (num_classes_full * class_counts_full[i]) if class_counts_full[i] > 0 else 1.0 for i in range(num_classes_full)], dtype=torch.float32).to(device)
            except Exception:
                weights_full = torch.ones(num_classes_full, dtype=torch.float32).to(device)

            crit_full = nn.CrossEntropyLoss(weight=weights_full)
            opt_full = optim.Adam(model_full.parameters(), lr=lr, weight_decay=float(cfg.get("metric_learning", {}).get("weight_decay", 1e-4)))

            # prepare DEL positions within X_full for batch constraint (only if enabled)
            del_mask_full = merged.loc[non_pdb_idx, "source"].astype(str).str.upper() == "DEL"
            if enforce_del:
                del_pos = np.where(del_mask_full.to_numpy())[0]
            else:
                del_pos = np.array([], dtype=int)

            rng_full = np.random.default_rng(seed_base + 1000)
            num_samples = X_full.shape[0]

            for ep in range(final_epochs):
                model_full.train()
                num_batches = int(np.ceil(num_samples / float(batch_size)))
                for b in range(num_batches):
                    if del_pos.size > 0:
                        del_choice_pos = int(rng_full.choice(del_pos))
                        pool_pos = np.setdiff1d(np.arange(num_samples), np.array([del_choice_pos], dtype=int))
                        if pool_pos.size >= (batch_size - 1):
                            rest_pos = rng_full.choice(pool_pos, size=batch_size - 1, replace=False)
                        else:
                            rest_pos = rng_full.choice(pool_pos, size=max(0, batch_size - 1), replace=True) if pool_pos.size > 0 else np.array([], dtype=int)
                        batch_pos = np.concatenate(([del_choice_pos], rest_pos))
                    else:
                        if num_samples >= batch_size:
                            batch_pos = rng_full.choice(np.arange(num_samples), size=batch_size, replace=False)
                        else:
                            batch_pos = rng_full.choice(np.arange(num_samples), size=batch_size, replace=True)

                    xb = torch.from_numpy(X_full[batch_pos]).float().to(device)
                    yb = torch.from_numpy(y_full[batch_pos]).long().to(device)

                    opt_full.zero_grad()
                    logits, proj = model_full(xb, return_projection=True)
                    c_loss = crit_full(logits, yb)
                    if use_batch_hard:
                        trip_loss = compute_triplet_loss(proj, yb, margin=margin)
                    else:
                        trip_idx = sample_indices_by_class(yb, max_per_class, int(cfg.get("training", {}).get("random_seed", 42)) + ep)
                        trip_proj = proj[trip_idx]
                        trip_lbl = yb[trip_idx]
                        trip_loss = compute_triplet_loss(trip_proj, trip_lbl, margin=margin)
                    loss = alpha * trip_loss + (1 - alpha) * c_loss
                    loss.backward()
                    opt_full.step()

            # save final tuned model and scaler next to fold outputs
            try:
                torch.save(model_full.state_dict(), Path(out_dir) / "best_model_full.pth")
                try:
                    joblib.dump(scaler_full, Path(out_dir) / "scaler.pkl")
                except Exception:
                    pass
                print("Saved final tuned model ->", Path(out_dir) / "best_model_full.pth")
            except Exception:
                try:
                    torch.save({'model_state': model_full.state_dict()}, Path(out_dir) / "best_model_full.pth")
                except Exception:
                    pass

        print("Pretraining complete; fold outputs ->", out_dir)
