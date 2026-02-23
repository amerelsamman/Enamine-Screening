import yaml
from pathlib import Path
import pickle
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from src.ligand_projection import LigandProjection


def load_cache(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def build_embs(cache, ckpt_path, scaler_path, emb_dim):
    # load scaler
    scaler = None
    if scaler_path and Path(scaler_path).exists():
        scaler = joblib.load(scaler_path)

    # ligand projector
    first = next(iter(cache.values()))
    in_dim = int(np.array(first).ravel().shape[0])
    lig_proj = LigandProjection(in_dim=in_dim, out_dim=emb_dim)
    if ckpt_path and Path(ckpt_path).exists():
        d = torch.load(ckpt_path, map_location='cpu')
        if 'ligand_proj' in d:
            lig_proj.load_state_dict(d['ligand_proj'])
    lig_proj.eval()

    emb = {}
    for k, v in cache.items():
        arr = np.array(v).reshape(1, -1)
        if scaler is not None:
            arr = scaler.transform(arr)
        t = torch.from_numpy(arr).float()
        with torch.no_grad():
            out = lig_proj(t).squeeze(0)
        emb[k] = F.normalize(out, dim=0).cpu().numpy()
    return emb


def compute_prototypes(emb_dict, meta_df, id_col='mol_id', label_col='target'):
    supports = {}
    for _, row in meta_df.iterrows():
        mid = str(row[id_col])
        if mid in emb_dict:
            supports.setdefault(row[label_col], []).append(emb_dict[mid])
    prototypes = {}
    for lab, vecs in supports.items():
        arr = np.vstack(vecs)
        arr_n = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)
        cen = arr_n.mean(axis=0)
        prototypes[lab] = cen / (np.linalg.norm(cen) + 1e-12)
    return prototypes, supports


def score_and_compare(cfg_path='config/screen_projections.yaml'):
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    cache = load_cache(cfg['projection_cache'])
    meta = pd.read_csv(cfg['metadata_csv'])
    emb_dim = int(cfg['emb_dim'])
    emb_dict = build_embs(cache, cfg.get('checkpoint'), cfg.get('scaler_path'), emb_dim)
    prototypes, supports = compute_prototypes(emb_dict, meta, id_col=cfg.get('id_col','mol_id'), label_col=cfg.get('label_col','target'))

    # compute scores for each id
    rows = []
    tau = float(cfg.get('tau', 0.05))
    for id_, emb in emb_dict.items():
        proto_scores = {lab: float(np.dot(emb, prototypes[lab])) for lab in prototypes}
        # nearest
        nearest = {}
        global_best = (None, -1.0)
        for lab, vecs in supports.items():
            arr = np.vstack(vecs)
            sims = arr @ emb
            best = float(np.max(sims)) if sims.size else float('-inf')
            nearest[lab] = best
            if best > global_best[1]:
                global_best = (lab, best)
        # dw
        dw = {}
        for lab, vecs in supports.items():
            arr = np.vstack(vecs)
            sims = arr @ emb
            exps = np.exp(sims / (tau + 1e-12))
            dw[lab] = float(np.sum(exps))
        rows.append({'id': id_, 'proto': proto_scores, 'nearest': nearest, 'dw': dw, 'pred_proto': max(proto_scores, key=proto_scores.get) if proto_scores else None, 'pred_nearest': global_best[0], 'pred_dw': max(dw, key=dw.get) if dw else None})

    df_new = pd.DataFrame([{'id': r['id'], **{f'proto_{k}': v for k,v in r['proto'].items()}, **{f'nearest_{k}': v for k,v in r['nearest'].items()}, **{f'dw_{k}': v for k,v in r['dw'].items()}} for r in rows])

    # read screening outputs
    outp = Path(cfg.get('output_csv','outputs/screen_results.csv'))
    if not outp.exists():
        print('No screening CSV found at', outp); return
    df_scr = pd.read_csv(outp)

    # normalize id types to string then join on id and compare numeric differences
    df_scr['id'] = df_scr['id'].astype(str)
    df_new['id'] = df_new['id'].astype(str)
    merged = df_scr.merge(df_new, on='id', suffixes=('_scr', '_re'))
    report = []
    for lab in prototypes.keys():
        col_scr = f'proto_{lab}_scr'
        col_re = f'proto_{lab}_re'
        if col_scr in merged.columns and col_re in merged.columns:
            diffs = (merged[col_scr] - merged[col_re]).abs()
            report.append((lab, diffs.max(), diffs.mean()))
    print('Prototype score differences per class (max, mean):')
    for lab, mx, mn in report:
        print(f' - {lab}: max={mx:.6e}, mean={mn:.6e}')

    # show rows where predictions differ
    if 'pred' in df_scr.columns:
        # derive pred_re from proto columns
        proto_cols_re = [c for c in merged.columns if c.endswith('_re') and c.startswith('proto_')]
        if proto_cols_re:
            merged['pred_re'] = merged[[c for c in proto_cols_re]].idxmax(axis=1).str.replace('_re','').str.replace('proto_','')
    diffpred = merged[merged['pred'] != merged['pred_re']] if 'pred' in merged.columns and 'pred_re' in merged.columns else pd.DataFrame()
    print('Number of differing predictions:', len(diffpred))
    if len(diffpred) > 0:
        print(diffpred[['id','pred','pred_re']].to_string(index=False))


if __name__ == '__main__':
    score_and_compare()
