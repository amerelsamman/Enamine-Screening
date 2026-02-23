import argparse
from pathlib import Path
import yaml
import pickle
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import sys

# ensure repo root on path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.ligand_projection import LigandProjection
from src.pocket_trainer import _score_with_prototypes


def load_projection_cache(path: Path):
    with path.open('rb') as f:
        cache = pickle.load(f)
    # expect dict id -> numpy array
    return cache


def build_ligand_embeddings(cache, cfg, device=torch.device('cpu')):
    # optionally load scaler
    scaler = None
    if cfg.get('scaler_path'):
        scaler = joblib.load(cfg['scaler_path'])

    # infer in_dim
    first = next(iter(cache.values()))
    in_dim = int(np.array(first).ravel().shape[0])
    emb_dim = int(cfg['emb_dim'])
    lig_proj = LigandProjection(in_dim=in_dim, out_dim=emb_dim)
    # load ligand_proj state if checkpoint provided
    ckpt = cfg.get('checkpoint')
    if ckpt:
        ckpt_p = Path(ckpt)
        if ckpt_p.exists():
            d = torch.load(ckpt_p, map_location='cpu')
            if 'ligand_proj' in d:
                lig_proj.load_state_dict(d['ligand_proj'])
    lig_proj.eval()

    emb_dict = {}
    for id_, vec in cache.items():
        v = np.array(vec).reshape(-1)
        if scaler is not None:
            v = scaler.transform(v.reshape(1, -1)).reshape(-1)
        t = torch.from_numpy(v).float()
        with torch.no_grad():
            out = lig_proj(t.unsqueeze(0)).squeeze(0)
        emb = F.normalize(out, dim=0).cpu().numpy()
        emb_dict[id_] = emb
    return emb_dict


def compute_supports_from_meta(emb_dict, meta_df, id_col='mol_id', label_col='target'):
    # meta_df maps id -> label; only keep ids present in emb_dict
    supports = {}
    for _, row in meta_df.iterrows():
        mid = str(row[id_col])
        if mid not in emb_dict:
            continue
        lab = row[label_col]
        supports.setdefault(lab, []).append(emb_dict[mid])
    return supports


def proto_from_supports(supports):
    prot = {}
    for lab, vecs in supports.items():
        arr = np.vstack(vecs)
        arr_n = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)
        centroid = arr_n.mean(axis=0)
        prot[lab] = centroid / (np.linalg.norm(centroid) + 1e-12)
    return prot


def score_all(emb_dict, supports, prototypes, cfg):
    ids = sorted(emb_dict.keys())
    label_list = sorted(list(supports.keys())) if supports else []
    rows = []
    tau = float(cfg.get('tau', 0.05))
    for id_ in ids:
        emb = emb_dict[id_]
        row = {'id': id_}
        # per-class proto cosine (if prototypes provided)
        proto_scores = {}
        if prototypes:
            for lab, pvec in prototypes.items():
                proto_scores[lab] = float(np.dot(emb, pvec))
        # nearest similarity per class and global nearest (only if supports available)
        nearest_sim = {}
        global_best_sim = -1.0
        global_best_label = None
        if supports:
            for lab, vecs in supports.items():
                arr = np.vstack(vecs)
                sims = arr @ emb
                best = float(np.max(sims)) if sims.size else float('-inf')
                nearest_sim[lab] = best
                if best > global_best_sim:
                    global_best_sim = best; global_best_label = lab

        # distance-weighted scores (only if supports available)
        dw_scores = {}
        if supports:
            for lab, vecs in supports.items():
                arr = np.vstack(vecs)
                sims = arr @ emb
                exps = np.exp(sims / (tau + 1e-12))
                dw_scores[lab] = float(np.sum(exps))

        # classifier-based scoring (if checkpoint provided and classifier exists)
        clf_probs = None
        if cfg.get('use_classifier', False) and cfg.get('checkpoint'):
            ckpt_p = Path(cfg['checkpoint'])
            if ckpt_p.exists():
                d = torch.load(ckpt_p, map_location='cpu')
                if 'classifier' in d:
                    # lazy load classifier here to avoid heavy deps at top
                    from src.pocket_trainer import PocketLigandClassifier
                    emb_dim = int(cfg['emb_dim'])
                    # infer n_classes from supports
                    labels = list(supports.keys())
                    n_classes = len(labels)
                    clf = PocketLigandClassifier(emb_dim=emb_dim, n_classes=n_classes)
                    clf.load_state_dict(d['classifier'])
                    clf.eval()
                    # pass zero pocket embedding
                    zeros = torch.zeros((1, emb_dim))
                    l_t = torch.from_numpy(emb).float().unsqueeze(0)
                    with torch.no_grad():
                        logits = clf(zeros, l_t)
                        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                    clf_probs = {labels[i]: float(probs[i]) for i in range(len(labels))}

        # assemble row
        row.update({f'proto_{k}': v for k, v in proto_scores.items()})
        row.update({f'nearest_{k}': v for k, v in nearest_sim.items()})
        row.update({f'dw_{k}': v for k, v in dw_scores.items()})
        if clf_probs:
            row.update({f'clf_{k}': v for k, v in clf_probs.items()})
        # summary preds
        # prefer classifier if requested, else distance-weighted, else proto, else nearest
        pred = None
        if cfg.get('scoring') == 'classifier' and clf_probs:
            pred = max(clf_probs.items(), key=lambda x: x[1])[0]
        elif cfg.get('scoring') == 'distance_weighted':
            pred = max(dw_scores.items(), key=lambda x: x[1])[0]
        elif cfg.get('scoring') == 'prototype' and prototypes:
            pred = max(proto_scores.items(), key=lambda x: x[1])[0]
        else:
            pred = global_best_label
        row['pred'] = pred
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description='Screen ligand projection cache using trained models/prototypes (config-only).')
    p.add_argument('--config', default='config/screen_projections.yaml')
    args = p.parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise RuntimeError(f'Config file not found: {cfg_path}')
    cfg = yaml.safe_load(cfg_path.read_text()) or {}

    # required keys
    req = ['projection_cache', 'metadata_csv', 'emb_dim', 'scoring', 'output_csv']
    miss = [k for k in req if k not in cfg]
    if miss:
        raise RuntimeError(f'Missing keys in config: {miss}')

    cache = load_projection_cache(Path(cfg['projection_cache']))
    meta = pd.read_csv(Path(cfg['metadata_csv']))
    emb_dict = build_ligand_embeddings(cache, cfg)
    # build supports from metadata (labels -> embeddings) - only if label_col exists
    id_col = cfg.get('id_col', 'mol_id')
    label_col = cfg.get('label_col', 'target')
    supports = {}
    if label_col in meta.columns:
        supports = compute_supports_from_meta(emb_dict, meta, id_col=id_col, label_col=label_col)
    else:
        print(f"No label column '{label_col}' found in metadata. Skipping supports computation (using precomputed prototypes only).")
        supports = {}
    # if prototypes provided, load
    prototypes = None
    if cfg.get('prototypes'):
        with Path(cfg['prototypes']).open('rb') as f:
            pdict = pickle.load(f)
            # prototypes saved by trainer may use numeric class indices as keys
            # also save `idx_to_label` in the pickle. If present, map numeric
            # prototype keys to the corresponding label strings so downstream
            # scoring uses the same label names as `supports`.
            raw_protos = pdict.get('prototypes')
            idx_to_label = pdict.get('idx_to_label')
            if raw_protos is None:
                prototypes = None
            else:
                # convert numeric or numeric-string keys to label strings when possible
                prototypes = {}
                for k, v in raw_protos.items():
                    mapped_label = None
                    if idx_to_label is not None:
                        try:
                            ik = int(k)
                            mapped_label = idx_to_label.get(ik)
                        except Exception:
                            # k may already be an index or a string label; ignore
                            mapped_label = None
                    if mapped_label is None:
                        # fallback: use the key as-is (likely a label string)
                        mapped_label = str(k)
                    prototypes[mapped_label] = v
        # validate prototype dimensionality matches ligand embeddings; if not, ignore and compute from supports
        if prototypes:
            first_proto = next(iter(prototypes.values()))
            if len(first_proto) != int(cfg['emb_dim']):
                print(f"Loaded prototypes dimension {len(first_proto)} != emb_dim {cfg['emb_dim']}; recomputing prototypes from supports (ligand-only)")
                prototypes = None

    # If no prototypes loaded, compute from supports (ligand-only prototypes)
    if prototypes is None:
        if supports:
            prototypes = proto_from_supports(supports)
        else:
            prototypes = {}

    rows = score_all(emb_dict, supports, prototypes, cfg)
    out_df = pd.DataFrame(rows)
    out_path = Path(cfg['output_csv'])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print('Wrote', out_path)


if __name__ == '__main__':
    main()
