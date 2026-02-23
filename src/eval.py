from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def save_ligand_outputs(pdb_rows, true_arr, preds, probs, out_reports: Path, class_names=None, plot_dpi=150):
    ensure_dir(out_reports)
    # pdb_rows is a DataFrame with one or more PDB rows
    try:
        rows = []
        for i, r in enumerate(pdb_rows.itertuples(index=False)):
            lid = getattr(r, "ligand_id", None)
            true = int(true_arr[i]) if true_arr is not None and len(true_arr) > i else None
            pred = int(preds[i]) if len(preds) > i else None
            prob_max = float(probs[i].max()) if probs is not None and len(probs) > i else None
            rows.append({"ligand_id": lid, "true": true, "pred": pred, "prob_max": prob_max, "probabilities": probs[i].tolist() if probs is not None else []})
        pd.DataFrame(rows).to_csv(out_reports / "pdb_preds_vs_true.csv", index=False)

        # confusion matrix if true labels present
        tr = [r["true"] for r in rows if r["true"] is not None]
        pr = [r["pred"] for r in rows if r["true"] is not None]
        if tr:
            cm = confusion_matrix(tr, pr)
            pd.DataFrame(cm).to_csv(out_reports / "confusion_matrix.csv", index=False)
            if class_names is None:
                class_names = [str(i) for i in range(cm.shape[0])]
            fig, ax = plt.subplots(figsize=(4 + cm.shape[0], 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            plt.tight_layout()
            plt.savefig(out_reports / "confusion_matrix.png", dpi=plot_dpi)
            plt.close()
    except Exception:
        pass
