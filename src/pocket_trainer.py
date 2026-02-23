import argparse
from pathlib import Path
import pickle
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from typing import List

# ensure repo root is in sys.path when running script directly
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.pocket_model import GNNPocketEncoder, l2_normalize
from src.ligand_projection import LigandProjection, deterministic_ligand_vector
import random
import numpy as np


class PocketLigandClassifier(nn.Module):
    def __init__(self, emb_dim: int, n_classes: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, p_emb, l_emb):
        x = torch.cat([p_emb, l_emb], dim=-1)
        return self.net(x)


def load_pockets(pockets_dir: Path):
    paths = sorted(Path(pockets_dir).glob('*.pt'))
    data = []
    for p in paths:
        d = torch.load(p)
        x = d['x']
        ligand_ids = d.get('ligand_ids')
        key = p.stem
        data.append({'pdb': d.get('pdb'), 'x': x, 'key': key, 'ligand_ids': ligand_ids})
    return data


def info_nce_loss(p_emb, l_emb, temperature=0.1):
    p = F.normalize(p_emb, dim=1)
    l = F.normalize(l_emb, dim=1)
    logits = torch.matmul(p, l.t()) / temperature
    labels = torch.arange(p.size(0), device=p.device)
    loss = F.cross_entropy(logits, labels)
    return loss, logits


def run_train(cfg: dict):
    # cfg must explicitly contain all required keys; no fallbacks allowed
    required = ['pockets_dir', 'ligand_proj_cache', 'meta_path', 'epochs', 'lr', 'emb_dim', 'info_nce_weight',
                'mode', 'score_method', 'hybrid_weight', 'lolo', 'retrain_lolo', 'lolo_epochs', 'strict_lolo', 'batch_size', 'tau']
    missing = [k for k in required if k not in cfg]
    if missing:
        raise RuntimeError(f'Missing required config keys: {missing} in provided config')

    pockets_dir = cfg['pockets_dir']
    data = load_pockets(Path(pockets_dir))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if len(data) == 0:
        print('No pocket .pt files found in', pockets_dir)
        return

    node_feat_dim = data[0]['x'].size(1)

    cache_default = Path(cfg['ligand_proj_cache'])
    mapping = {}
    meta_path = Path(cfg['meta_path'])
    if meta_path.exists():
        try:
            import csv
            with meta_path.open('r', encoding='utf-8') as f:
                rdr = csv.DictReader(f)
                for r in rdr:
                    mol = r.get('mol_id')
                    pt = r.get('pt_filename') or r.get('pt_filename'.lower())
                    if pt and mol is not None and pt.strip():
                        mapping[pt.strip()] = mol.strip()
        except Exception:
            pass

    molid_to_target = {}
    if meta_path.exists():
        try:
            import csv
            with meta_path.open('r', encoding='utf-8') as f:
                rdr = csv.DictReader(f)
                for r in rdr:
                    mol = r.get('mol_id')
                    targ = r.get('target')
                    if mol is not None and targ is not None and str(mol).strip():
                        molid_to_target[str(mol).strip()] = targ.strip()
        except Exception:
            pass

    all_targets = sorted(list({t for t in molid_to_target.values() if t}))
    preferred = ['PGK1', 'PGK2']
    ordered = [p for p in preferred if p in all_targets] + [t for t in all_targets if t not in preferred]
    label_idx = {lab: i for i, lab in enumerate(ordered)}
    idx_to_label = {i: lab for lab, i in label_idx.items()}
    n_classes = max(1, len(label_idx))

    # require ligand projection cache to exist (no fallbacks allowed)
    if not cache_default.exists():
        raise RuntimeError(f'Ligand projection cache not found: {cache_default} - please generate projections before training')
    try:
        with cache_default.open('rb') as f:
            cache = pickle.load(f)
        print(f'Loaded projection cache with {len(cache)} entries')
    except Exception as e:
        raise RuntimeError(f'Failed to load ligand projection cache: {e}')

    lig_vectors = {}
    for item in data:
        key = item['key']
        p1 = f"{key}.pt"
        mol_id = None
        if p1 in mapping:
            mol_id = mapping[p1]
        else:
            for kmap, mv in mapping.items():
                if kmap.replace('.pt', '') == key:
                    mol_id = mv
                    break
        if mol_id is None:
            raise RuntimeError(f'No ligand mapping found for pocket key "{key}". Provide mapping in {meta_path} or precomputed projections.')
        else:
            if str(mol_id) in cache:
                lig_vectors[key] = torch.from_numpy(cache[str(mol_id)]).float().to(device)
            else:
                raise RuntimeError(f'Projection for mol_id {mol_id} not found in cache {cache_default}. Please recompute projections.')

    # configuration-driven hyperparameters
    epochs = int(cfg['epochs'])
    lr = float(cfg['lr'])
    emb_dim = int(cfg['emb_dim'])
    # create models now that emb_dim is known
    pocket_model = GNNPocketEncoder(node_feat_dim=node_feat_dim, emb_dim=emb_dim).to(device)
    ligand_proj = LigandProjection(in_dim=128, out_dim=emb_dim).to(device)
    info_w = float(cfg['info_nce_weight'])
    mode = str(cfg['mode'])
    score_method = str(cfg['score_method'])
    hybrid_weight = float(cfg['hybrid_weight'])
    tau = float(cfg.get('tau', 0.1))
    lolo = bool(cfg['lolo'])
    retrain_lolo = bool(cfg['retrain_lolo'])
    lolo_epochs = int(cfg['lolo_epochs'])
    strict_lolo = bool(cfg['strict_lolo'])
    batch_size = int(cfg['batch_size'])

    classifier = PocketLigandClassifier(emb_dim=emb_dim, n_classes=n_classes).to(device)
    # When mode is ligand-only we can avoid optimizing pocket_model parameters
    params = list(ligand_proj.parameters()) + list(classifier.parameters())
    if mode in ('both', 'pocket'):
        params = list(pocket_model.parameters()) + params
    optim = torch.optim.AdamW(params, lr=lr)

    print('Starting classifier training: N_samples=', len(data), 'classes=', n_classes)

    # ensure prototypes variable exists for later evaluation paths
    prototypes = {}
    # output base for models and artifacts
    ckpt = Path('models/pocketmodel')
    ckpt.mkdir(parents=True, exist_ok=True)

    keys = [it['key'] for it in data]
    labels = []
    for key in keys:
        p1 = f"{key}.pt"
        mol_id = None
        if p1 in mapping:
            mol_id = mapping[p1]
        else:
            for kmap, mv in mapping.items():
                if kmap.replace('.pt', '') == key:
                    mol_id = mv
                    break
        targ = molid_to_target.get(str(mol_id), None) if mol_id is not None else None
        labels.append(label_idx.get(targ, -1))
    labels = torch.tensor(labels, dtype=torch.long, device=device)

    if not strict_lolo:
        for epoch in range(1, epochs + 1):
            pocket_model.train(); ligand_proj.train(); classifier.train()
            perm = list(range(len(keys)))
            random.shuffle(perm)
            total_loss = 0.0
            correct = 0
            seen = 0
            for i in range(0, len(perm), batch_size):
                inds = perm[i:i+batch_size]
                batch_x = [next(it['x'] for it in data if it['key'] == keys[j]).to(device) for j in inds]
                batch_lvecs = torch.stack([lig_vectors[keys[j]] for j in inds], dim=0)
                batch_labels = labels[inds]

                p_emb = pocket_model(batch_x)
                l_emb = ligand_proj(batch_lvecs)

                mask = (batch_labels >= 0)
                if mask.sum() == 0:
                    continue
                p_sel = p_emb[mask]
                l_sel = l_emb[mask]
                y = batch_labels[mask]

                logits = classifier(p_sel, l_sel)
                loss_ce = F.cross_entropy(logits, y)
                loss = loss_ce
                if info_w > 0.0 and p_sel.size(0) == l_sel.size(0):
                    loss_info, _ = info_nce_loss(p_sel, l_sel, temperature=0.1)
                    loss = loss + info_w * loss_info

                optim.zero_grad(); loss.backward(); optim.step()

                total_loss += float(loss.item()) * int(mask.sum())
                pred = logits.argmax(dim=1)
                correct += int((pred == y).sum().item())
                seen += int(y.size(0))

            if seen > 0:
                acc = correct / seen
            else:
                acc = 0.0
            avg_loss = total_loss / seen if seen else 0.0
            print(f'Epoch {epoch}/{epochs} loss={avg_loss:.4f} acc={acc:.3f} seen={seen}')

        try:
            ckpt = Path('models/pocketmodel')
            ckpt.mkdir(parents=True, exist_ok=True)
            torch.save({'pocket_model': pocket_model.state_dict(), 'ligand_proj': ligand_proj.state_dict(), 'classifier': classifier.state_dict()}, ckpt / 'pocket_gnn_classifier.pth')
            print('Saved checkpoint to', ckpt / 'pocket_gnn_classifier.pth')
        except Exception as e:
            print('Failed to save checkpoint:', e)

        # ----- Prototype computation (class centroids) -----
        try:
            pocket_model.eval(); ligand_proj.eval(); classifier.eval()
            with torch.no_grad():
                all_p = pocket_model([it['x'].to(device) for it in data])
                all_l = ligand_proj(torch.stack([lig_vectors[it['key']] for it in data], dim=0))

                # build concatenated embeddings according to mode
                if mode == 'both':
                    all_z = torch.cat([all_p, all_l], dim=1)
                elif mode == 'pocket':
                    all_z = all_p
                elif mode == 'ligand':
                    all_z = all_l
                else:
                    raise RuntimeError(f'Unknown mode: {mode}')

                # L2 normalize embeddings before prototype averaging
                all_z_norm = F.normalize(all_z, dim=1)

                # compute prototypes from known labels
                mask_known = (labels >= 0)
                if mask_known.any():
                    y_idx = labels[mask_known].cpu().tolist()
                    z_known = all_z_norm[mask_known]
                    prototypes = {}
                    for lab in sorted(set(y_idx)):
                        inds = [i for i, v in enumerate(y_idx) if v == lab]
                        if not inds:
                            continue
                        proto = z_known[inds].mean(dim=0)
                        prototypes[lab] = F.normalize(proto, dim=0).detach().cpu().numpy()

                    # save prototypes
                    proto_path = ckpt / 'prototypes.pkl'
                    with proto_path.open('wb') as f:
                        pickle.dump({'mode': mode, 'prototypes': prototypes, 'idx_to_label': idx_to_label}, f)
                    print('Saved prototypes to', proto_path)
                    # ALSO save ligand-only prototypes (useful when screening ligand projection caches)
                    try:
                        all_l_norm_np = F.normalize(all_l, dim=1).detach().cpu().numpy()
                        ligand_protos = {}
                        y_known_idx = labels[mask_known].cpu().tolist()
                        if len(y_known_idx) > 0:
                            l_known = all_l_norm_np[mask_known.cpu().numpy()]
                            for lab in sorted(set(y_known_idx)):
                                inds = [i for i, v in enumerate(y_known_idx) if v == lab]
                                if not inds:
                                    continue
                                vec = l_known[inds].mean(axis=0)
                                ligand_protos[lab] = vec / (np.linalg.norm(vec) + 1e-12)

                        ligand_proto_path = ckpt / 'prototypes_ligand.pkl'
                        with ligand_proto_path.open('wb') as f:
                            pickle.dump({'mode': 'ligand', 'prototypes': ligand_protos, 'idx_to_label': idx_to_label}, f)
                        print('Saved ligand-only prototypes to', ligand_proto_path)
                    except Exception as _e:
                        print('Failed to save ligand-only prototypes:', _e)
                else:
                    prototypes = {}
        except Exception as e:
            print('Prototype computation failed:', e)

    # ----- LOLO evaluation -----
    if lolo:
        try:
            print('Running LOLO (leave-one-out) evaluation...')
            n = len(data)
            lolo_rows = []
            # normalized full embeddings
            if strict_lolo:
                print('Running strict LOLO: retraining encoders per fold (this may take longer)')
            # compute a baseline all_z_norm if not strict (comes from full-trained encoders)
            if not strict_lolo:
                if mode == 'both':
                    all_z = torch.cat([all_p, all_l], dim=1)
                elif mode == 'pocket':
                    all_z = all_p
                elif mode == 'ligand':
                    all_z = all_l
                else:
                    raise RuntimeError(f'Unknown mode for LOLO: {mode}')
                all_z_norm = F.normalize(all_z, dim=1).detach().cpu().numpy()

            for i in range(n):
                left_key = keys[i]
                left_label = int(labels[i].item()) if labels[i] >= 0 else -1

                # training keys exclude left-out
                train_inds = [j for j in range(n) if j != i and labels[j] >= 0]
                if not train_inds:
                    print('No training samples for LOLO fold', i)
                    continue

                proto_scores = None
                proto_pred = None
                cls_pred = None
                cls_probs = None

                if strict_lolo:
                    # retrain encoders+classifier on fold-specific training set
                    node_feat_dim = data[0]['x'].size(1)
                    fold_pocket = GNNPocketEncoder(node_feat_dim=node_feat_dim, emb_dim=emb_dim).to(device)
                    fold_ligand = LigandProjection(in_dim=128, out_dim=emb_dim).to(device)
                    fold_clf = PocketLigandClassifier(emb_dim=emb_dim, n_classes=n_classes).to(device)
                    fold_params = list(fold_pocket.parameters()) + list(fold_ligand.parameters()) + list(fold_clf.parameters())
                    fold_opt = torch.optim.AdamW(fold_params, lr=lr)

                    # prepare fold training tensors
                    X_train = [data[j]['x'].to(device) for j in train_inds]
                    L_train = torch.stack([lig_vectors[data[j]['key']] for j in train_inds], dim=0)
                    Y_train = labels[train_inds].to(device)

                    # train for lolo_epochs
                    for e in range(1, max(1, lolo_epochs) + 1):
                        fold_pocket.train(); fold_ligand.train(); fold_clf.train()
                        # full-batch on small N
                        p_embs = fold_pocket(X_train)
                        l_embs = fold_ligand(L_train)
                        logits = fold_clf(p_embs, l_embs)
                        loss = F.cross_entropy(logits, Y_train)
                        fold_opt.zero_grad(); loss.backward(); fold_opt.step()

                    # eval: compute prototype from training embeddings
                    fold_pocket.eval(); fold_ligand.eval(); fold_clf.eval()
                    with torch.no_grad():
                        p_train_emb = fold_pocket(X_train)
                        l_train_emb = fold_ligand(L_train)
                        if mode == 'both':
                            z_train = torch.cat([p_train_emb, l_train_emb], dim=1)
                        elif mode == 'pocket':
                            z_train = p_train_emb
                        elif mode == 'ligand':
                            z_train = l_train_emb
                        z_train_n = F.normalize(z_train, dim=1).detach().cpu().numpy()
                        # prototypes
                        prot = {}
                        y_tr = Y_train.cpu().tolist()
                        for lab in sorted(set(y_tr)):
                            inds = [k for k, v in enumerate(y_tr) if v == lab]
                            if not inds:
                                continue
                            vec = z_train_n[inds].mean(axis=0)
                            prot[lab] = vec / (np.linalg.norm(vec) + 1e-12)

                        # left-out embedding
                        x_left = data[i]['x'].to(device)
                        l_left = lig_vectors[data[i]['key']].unsqueeze(0).to(device)
                        p_left = fold_pocket([x_left])
                        l_left_emb = fold_ligand(l_left)
                        if mode == 'both':
                            z_left = torch.cat([p_left, l_left_emb], dim=1)
                        elif mode == 'pocket':
                            z_left = p_left
                        else:
                            z_left = l_left_emb
                        z_left_n = F.normalize(z_left, dim=1).detach().cpu().numpy()[0]
                        # scoring options: prototype / nearest / distance_weighted
                        if prot and score_method == 'prototype':
                            proto_scores = {lab: float(np.dot(z_left_n, prot[lab])) for lab in prot}
                            ordered = [proto_scores.get(k, float('-inf')) for k in range(len(idx_to_label))]
                            proto_pred = int(np.array(ordered).argmax())
                        elif score_method in ('nearest', 'distance_weighted', 'distance-weighted'):
                            sims = z_train_n @ z_left_n
                            if score_method == 'nearest':
                                best = int(np.argmax(sims))
                                proto_pred = int(y_tr[best]) if y_tr else None
                                proto_scores = {}
                                for lab in sorted(set(y_tr)):
                                    inds = [k for k, v in enumerate(y_tr) if v == lab]
                                    if not inds:
                                        continue
                                    proto_scores[lab] = float(np.max(sims[inds]))
                            else:
                                exps = np.exp(sims / (tau + 1e-12))
                                proto_scores = {}
                                for lab in sorted(set(y_tr)):
                                    inds = [k for k, v in enumerate(y_tr) if v == lab]
                                    if not inds:
                                        continue
                                    proto_scores[lab] = float(np.sum(exps[inds]))
                                ordered = [proto_scores.get(k, float('-inf')) for k in range(len(idx_to_label))]
                                proto_pred = int(np.array(ordered).argmax())

                        # classifier prediction
                        with torch.no_grad():
                            logits_left = fold_clf(p_left, l_left_emb)
                            probs = F.softmax(logits_left, dim=1).detach().cpu().numpy()[0]
                            cls_probs = probs.tolist()
                            cls_pred = int(np.argmax(probs))

                else:
                    # non-strict: use embeddings from full-trained encoders
                    z_train = all_z_norm[train_inds]
                    y_train = labels[train_inds].cpu().tolist()
                    prot = {}
                    for lab in sorted(set(y_train)):
                        inds = [k for k, v in enumerate(y_train) if v == lab]
                        if not inds:
                            continue
                        vec = z_train[inds].mean(axis=0)
                        prot[lab] = vec / (np.linalg.norm(vec) + 1e-12)

                    if prot:
                        z_left = all_z_norm[i]
                        if score_method == 'prototype':
                            proto_scores = {lab: float(np.dot(z_left, prot[lab])) for lab in prot}
                            ordered = [proto_scores.get(k, float('-inf')) for k in range(len(idx_to_label))]
                            proto_pred = int(np.array(ordered).argmax())
                        elif score_method == 'nearest':
                            sims = z_train @ z_left
                            best = int(np.argmax(sims))
                            proto_pred = int(y_train[best]) if y_train else None
                            proto_scores = {}
                            for lab in sorted(set(y_train)):
                                inds = [k for k, v in enumerate(y_train) if v == lab]
                                if not inds:
                                    continue
                                proto_scores[lab] = float(np.max(sims[inds]))
                        elif score_method in ('distance_weighted', 'distance-weighted'):
                            sims = z_train @ z_left
                            exps = np.exp(sims / (tau + 1e-12))
                            proto_scores = {}
                            for lab in sorted(set(y_train)):
                                inds = [k for k, v in enumerate(y_train) if v == lab]
                                if not inds:
                                    continue
                                proto_scores[lab] = float(np.sum(exps[inds]))
                            ordered = [proto_scores.get(k, float('-inf')) for k in range(len(idx_to_label))]
                            proto_pred = int(np.array(ordered).argmax())

                    # optional retrain classifier on frozen encoders
                    if retrain_lolo:
                        clf = PocketLigandClassifier(emb_dim=emb_dim, n_classes=n_classes).to(device)
                        opt = torch.optim.AdamW(clf.parameters(), lr=lr)
                        p_train = all_p[train_inds].to(device)
                        l_train = all_l[train_inds].to(device)
                        y_tr = labels[train_inds].to(device)
                        p_left = all_p[i].unsqueeze(0).to(device)
                        l_left = all_l[i].unsqueeze(0).to(device)
                        if mode == 'pocket':
                            l_train = torch.zeros_like(l_train); l_left = torch.zeros_like(l_left)
                        if mode == 'ligand':
                            p_train = torch.zeros_like(p_train); p_left = torch.zeros_like(p_left)

                        for e in range(1, max(1, lolo_epochs) + 1):
                            clf.train(); opt.zero_grad()
                            logits = clf(p_train, l_train)
                            loss = F.cross_entropy(logits, y_tr)
                            loss.backward(); opt.step()

                        clf.eval();
                        with torch.no_grad():
                            logits_left = clf(p_left, l_left)
                            probs = F.softmax(logits_left, dim=1).detach().cpu().numpy()[0]
                            cls_probs = probs.tolist(); cls_pred = int(np.argmax(probs))

                # hybrid decision if requested
                hybrid_pred = None
                if score_method == 'prototype' and proto_pred is not None:
                    hybrid_pred = proto_pred
                elif score_method == 'classifier' and cls_pred is not None:
                    hybrid_pred = cls_pred
                elif score_method == 'hybrid':
                    if proto_scores is not None and cls_probs is not None:
                        proto_arr = np.array([proto_scores.get(k, -999.0) for k in range(len(idx_to_label))])
                        pa = np.exp(proto_arr - np.max(proto_arr)); proto_prob = pa / pa.sum()
                        comb = hybrid_weight * np.array(cls_probs) + (1.0 - hybrid_weight) * proto_prob
                        hybrid_pred = int(np.argmax(comb))
                    elif proto_scores is not None:
                        hybrid_pred = int(np.array([proto_scores.get(k, -999.0) for k in range(len(idx_to_label))]).argmax())
                    elif cls_pred is not None:
                        hybrid_pred = cls_pred

                lolo_rows.append({'fold': i, 'left_key': left_key, 'true_label': idx_to_label.get(left_label, '') if left_label>=0 else '',
                                  'proto_pred': idx_to_label.get(proto_pred, '') if proto_pred is not None else '',
                                  'cls_pred': idx_to_label.get(cls_pred, '') if cls_pred is not None else '',
                                  'hybrid_pred': idx_to_label.get(hybrid_pred, '') if hybrid_pred is not None else '',
                                  'proto_scores': proto_scores, 'cls_probs': cls_probs})

                # --- per-fold full-set predictions and artifacts ---
                try:
                    loo_base = ckpt / 'loo' / f'L{i+1}'
                    loo_base.mkdir(parents=True, exist_ok=True)

                    preds_proto_all = []
                    preds_cls_all = []
                    preds_hybrid_all = []
                    proto_scores_all = []
                    cls_probs_all = []
                    y_true_all = []

                    # prepare classifier for non-strict retrain case
                    if (not strict_lolo) and retrain_lolo and 'clf' in locals():
                        clf_all = clf
                        p_all = all_p.to(device)
                        l_all = all_l.to(device)
                        if mode == 'pocket':
                            l_all_use = torch.zeros_like(l_all)
                            l_all = l_all_use
                        if mode == 'ligand':
                            p_all_use = torch.zeros_like(p_all)
                            p_all = p_all_use
                        with torch.no_grad():
                            logits_all = clf_all(p_all, l_all)
                            probs_all = F.softmax(logits_all, dim=1).detach().cpu().numpy()
                    else:
                        probs_all = None

                    for j in range(n):
                        # true label
                        true_lbl = int(labels[j].item()) if labels[j] >= 0 else -1
                        y_true_all.append(idx_to_label.get(true_lbl, '') if true_lbl >= 0 else '')

                        if strict_lolo:
                            # compute embedding for sample j using fold models
                            xj = data[j]['x'].to(device)
                            lj = lig_vectors[data[j]['key']].unsqueeze(0).to(device)
                            pj = fold_pocket([xj])
                            lj_emb = fold_ligand(lj)
                            if mode == 'both':
                                zj = torch.cat([pj, lj_emb], dim=1)
                            elif mode == 'pocket':
                                zj = pj
                            else:
                                zj = lj_emb
                            zj_n = F.normalize(zj, dim=1).detach().cpu().numpy()[0]
                            # proto prediction
                            if prot:
                                if score_method == 'prototype':
                                    sims = {lab: float(np.dot(zj_n, prot[lab])) for lab in prot}
                                    ordered = [sims.get(k, float('-inf')) for k in range(len(idx_to_label))]
                                    pidx = int(np.array(ordered).argmax())
                                    preds_proto_all.append(idx_to_label.get(pidx, ''))
                                    proto_scores_all.append(ordered)
                                else:
                                    # use fold training embeddings z_train_n and y_tr to compute nearest/weighted
                                    sims_vec = z_train_n @ zj_n
                                    if score_method == 'nearest':
                                        best = int(np.argmax(sims_vec))
                                        pidx = int(y_tr[best])
                                        preds_proto_all.append(idx_to_label.get(pidx, ''))
                                        ordered = [float(np.max(sims_vec[[k for k,v in enumerate(y_tr) if v==lab]])) if any(v==lab for v in y_tr) else float('-inf') for lab in range(len(idx_to_label))]
                                        proto_scores_all.append(ordered)
                                    else:
                                        exps = np.exp(sims_vec / (tau + 1e-12))
                                        ordered = [float(np.sum(exps[[k for k,v in enumerate(y_tr) if v==lab]])) if any(v==lab for v in y_tr) else float('-inf') for lab in range(len(idx_to_label))]
                                        pidx = int(np.array(ordered).argmax())
                                        preds_proto_all.append(idx_to_label.get(pidx, ''))
                                        proto_scores_all.append(ordered)
                            else:
                                preds_proto_all.append('')
                                proto_scores_all.append(None)
                            # classifier prediction from fold_clf
                            with torch.no_grad():
                                logits_j = fold_clf(pj, lj_emb)
                                probs_j = F.softmax(logits_j, dim=1).detach().cpu().numpy()[0]
                                cidx = int(np.argmax(probs_j))
                                preds_cls_all.append(idx_to_label.get(cidx, ''))
                                cls_probs_all.append(probs_j.tolist())

                        else:
                            # non-strict: use all_z_norm and optional retrained clf
                            if prot:
                                if score_method == 'prototype':
                                    sims = {lab: float(np.dot(all_z_norm[j], prot[lab])) for lab in prot}
                                    ordered = [sims.get(k, float('-inf')) for k in range(len(idx_to_label))]
                                    pidx = int(np.array(ordered).argmax())
                                    preds_proto_all.append(idx_to_label.get(pidx, ''))
                                    proto_scores_all.append(ordered)
                                else:
                                    # compute using support embeddings z_train and labels y_train
                                    sims_vec = z_train @ all_z_norm[j]
                                    if score_method == 'nearest':
                                        best = int(np.argmax(sims_vec))
                                        pidx = int(y_train[best])
                                        preds_proto_all.append(idx_to_label.get(pidx, ''))
                                        ordered = [float(np.max(sims_vec[[k for k,v in enumerate(y_train) if v==lab]])) if any(v==lab for v in y_train) else float('-inf') for lab in range(len(idx_to_label))]
                                        proto_scores_all.append(ordered)
                                    else:
                                        exps = np.exp(sims_vec / (tau + 1e-12))
                                        ordered = [float(np.sum(exps[[k for k,v in enumerate(y_train) if v==lab]])) if any(v==lab for v in y_train) else float('-inf') for lab in range(len(idx_to_label))]
                                        pidx = int(np.array(ordered).argmax())
                                        preds_proto_all.append(idx_to_label.get(pidx, ''))
                                        proto_scores_all.append(ordered)
                            else:
                                preds_proto_all.append('')
                                proto_scores_all.append(None)

                            if probs_all is not None:
                                probs_j = probs_all[j]
                                cidx = int(np.argmax(probs_j))
                                preds_cls_all.append(idx_to_label.get(cidx, ''))
                                cls_probs_all.append(probs_j.tolist())
                            else:
                                preds_cls_all.append('')
                                cls_probs_all.append(None)

                        # hybrid per sample
                        if score_method == 'prototype' and proto_scores_all[-1] is not None:
                            preds_hybrid_all.append(preds_proto_all[-1])
                        elif score_method == 'classifier' and cls_probs_all[-1] is not None:
                            preds_hybrid_all.append(preds_cls_all[-1])
                        elif score_method == 'hybrid':
                            # compute hybrid combining available scores
                            proto_p = None
                            cls_p = None
                            if proto_scores_all[-1] is not None:
                                pa = np.array(proto_scores_all[-1])
                                pa = np.exp(pa - np.max(pa)); proto_p = pa / pa.sum()
                            if cls_probs_all[-1] is not None:
                                cls_p = np.array(cls_probs_all[-1])
                            if proto_p is not None and cls_p is not None:
                                comb = hybrid_weight * cls_p + (1.0 - hybrid_weight) * proto_p
                                preds_hybrid_all.append(idx_to_label.get(int(np.argmax(comb)), ''))
                            elif proto_p is not None:
                                preds_hybrid_all.append(idx_to_label.get(int(np.argmax(proto_p)), ''))
                            elif cls_p is not None:
                                preds_hybrid_all.append(idx_to_label.get(int(np.argmax(cls_p)), ''))
                            else:
                                preds_hybrid_all.append('')

                    # write per-fold pred vs true CSV
                    pvf = loo_base / 'pred_vs_true.csv'
                    import csv
                    with pvf.open('w', newline='', encoding='utf-8') as f:
                        w = csv.writer(f)
                        w.writerow(['pocket_key', 'true_label', 'proto_pred', 'cls_pred', 'hybrid_pred'])
                        for j in range(n):
                            keyj = data[j]['key']
                            w.writerow([keyj, y_true_all[j], preds_proto_all[j], preds_cls_all[j], preds_hybrid_all[j]])

                    # confusion matrix for chosen score_method
                    if score_method == 'prototype':
                        preds_use = preds_proto_all
                    elif score_method == 'classifier':
                        preds_use = preds_cls_all
                    else:
                        preds_use = preds_hybrid_all

                    # compute confusion counts using only known labels
                    y_t = [y for y in y_true_all]
                    y_p = [p for p in preds_use]
                    labels_set = sorted(list(set([y for y in y_t if y] + [p for p in y_p if p])))
                    if labels_set:
                        idx_map = {l: i for i, l in enumerate(labels_set)}
                        cm = [[0 for _ in labels_set] for _ in labels_set]
                        for t, p in zip(y_t, y_p):
                            if t in idx_map and p in idx_map:
                                cm[idx_map[t]][idx_map[p]] += 1

                        # write csv
                        cm_csv = loo_base / 'confusion.csv'
                        with cm_csv.open('w', newline='', encoding='utf-8') as f:
                            w = csv.writer(f)
                            w.writerow([''] + labels_set)
                            for ii, lab in enumerate(labels_set):
                                w.writerow([lab] + cm[ii])

                        # write PNG
                        try:
                            import matplotlib
                            matplotlib.use('Agg')
                            import matplotlib.pyplot as plt
                            import numpy as _np
                            arr = _np.array(cm)
                            fig, ax = plt.subplots(1, 1, figsize=(4 + len(labels_set), 4))
                            im = ax.imshow(arr, cmap='Blues')
                            ax.set_xticks(range(len(labels_set)))
                            ax.set_yticks(range(len(labels_set)))
                            ax.set_xticklabels(labels_set, rotation=45)
                            ax.set_yticklabels(labels_set)
                            for (ii, jj), val in _np.ndenumerate(arr):
                                ax.text(jj, ii, int(val), ha='center', va='center')
                            fig.colorbar(im, ax=ax)
                            out_png = loo_base / 'confusion.png'
                            fig.tight_layout(); fig.savefig(out_png, dpi=200); plt.close(fig)
                        except Exception:
                            pass
                except Exception as e:
                    print('Failed to write per-fold artifacts for fold', i, ':', e)

            # write LOLO CSV
            lolo_base = Path('models/pocketmodel')
            lolo_base.mkdir(parents=True, exist_ok=True)
            lolo_csv = lolo_base / 'lolo_summary.csv'
            import csv
            with lolo_csv.open('w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(['fold','left_key','true_label','proto_pred','cls_pred','hybrid_pred','proto_scores','cls_probs'])
                for r in lolo_rows:
                    w.writerow([r['fold'], r['left_key'], r['true_label'], r['proto_pred'], r['cls_pred'], r['hybrid_pred'], repr(r['proto_scores']), repr(r['cls_probs'])])
            print('Wrote LOLO summary to', lolo_csv)
        except Exception as e:
            print('LOLO evaluation failed:', e)

    # ----- Evaluation across the full set: produce per-sample predictions and confusion matrix -----
    try:
        pocket_model.eval(); ligand_proj.eval(); classifier.eval()
        with torch.no_grad():
            all_p = pocket_model([it['x'].to(device) for it in data])
            all_l = ligand_proj(torch.stack([lig_vectors[it['key']] for it in data], dim=0))

            # compute predictions for all samples (robust to unknown true labels)
            # Note: classifier expects pocket+ligand; adapt according to mode
            if mode == 'both':
                logits_all_full = classifier(all_p, all_l)
            elif mode == 'pocket':
                # classifier expects two inputs; pass zeros for ligand
                zeros_l = torch.zeros_like(all_l)
                logits_all_full = classifier(all_p, zeros_l)
            elif mode == 'ligand':
                zeros_p = torch.zeros_like(all_p)
                logits_all_full = classifier(zeros_p, all_l)
            else:
                raise RuntimeError(f'Unknown mode: {mode}')

            probs_all = F.softmax(logits_all_full, dim=1).detach().cpu().numpy()
            preds_idx_full = logits_all_full.argmax(dim=1).cpu().tolist()

            # compute proto/nearest/distance-weighted scores for all samples
            proto_scores_all = None
            # prepare normalized embeddings for all samples
            z_all = None
            if mode == 'both':
                z_all = torch.cat([all_p, all_l], dim=1)
            elif mode == 'pocket':
                z_all = all_p
            elif mode == 'ligand':
                z_all = all_l
            z_all = F.normalize(z_all, dim=1).detach().cpu().numpy()

            # supports: known-labeled embeddings
            mask_known = (labels >= 0)
            if mask_known.any():
                y_known = labels[mask_known].cpu().tolist()
                z_known = z_all[mask_known.cpu().numpy()]
            else:
                y_known = []
                z_known = np.zeros((0, z_all.shape[1])) if z_all is not None else None

            proto_scores_all = []
            for zv in z_all:
                if score_method == 'prototype' and prototypes:
                    sims = {lab: float(np.dot(zv, prototypes[lab])) for lab in prototypes}
                    ordered = [sims.get(i, float('-inf')) for i in range(len(idx_to_label))]
                    proto_scores_all.append(ordered)
                elif score_method in ('nearest', 'distance_weighted', 'distance-weighted') and len(y_known) > 0:
                    sims_vec = z_known @ zv
                    if score_method == 'nearest':
                        best = int(np.argmax(sims_vec))
                        class_scores = [float(np.max(sims_vec[[k for k,v in enumerate(y_known) if v==lab]])) if any(v==lab for v in y_known) else float('-inf') for lab in range(len(idx_to_label))]
                        proto_scores_all.append(class_scores)
                    else:
                        exps = np.exp(sims_vec / (tau + 1e-12))
                        class_scores = [float(np.sum(exps[[k for k,v in enumerate(y_known) if v==lab]])) if any(v==lab for v in y_known) else float('-inf') for lab in range(len(idx_to_label))]
                        proto_scores_all.append(class_scores)
                else:
                    proto_scores_all.append([float('-inf')] * len(idx_to_label))
            proto_scores_all = np.array(proto_scores_all)

            # combined/hybrid scores
            hybrid_preds = None
            if score_method == 'prototype' and proto_scores_all is not None:
                preds_from_proto = proto_scores_all.argmax(axis=1).tolist()
                preds_idx_full = preds_from_proto
            elif score_method == 'hybrid' and proto_scores_all is not None:
                # convert proto sims to softmax probabilities
                from scipy.special import softmax as _softmax
                proto_probs = _softmax(proto_scores_all, axis=1)
                comb = hybrid_weight * probs_all + (1.0 - hybrid_weight) * proto_probs
                preds_idx_full = comb.argmax(axis=1).tolist()

            model_base = Path('models/pocketmodel')
            model_base.mkdir(parents=True, exist_ok=True)
            per_csv = model_base / 'predictions_per_sample.csv'
            import csv
            with per_csv.open('w', newline='', encoding='utf-8') as f:
                tw = csv.writer(f)
                tw.writerow(['pocket_key', 'true_label', 'pred_label', 'pred_scores'])
                for i, it in enumerate(data):
                    key = it['key']
                    pred_name = idx_to_label.get(int(preds_idx_full[i]), '') if preds_idx_full else ''
                    score = probs_all[i].tolist() if hasattr(probs_all, 'shape') else []
                    if proto_scores_all is not None:
                        score.append(('proto', proto_scores_all[i].tolist()))
                    if labels[i] >= 0:
                        true_name = idx_to_label.get(int(labels[i].item()), '')
                    else:
                        true_name = ''
                    tw.writerow([key, true_name, pred_name, repr(score)])

            # write selectivity summary and confusion matrix
            mask_known = (labels >= 0)
            y_true = []
            y_pred = []
            if mask_known.any():
                idx_list = labels[mask_known].cpu().tolist()
                preds_known = [preds_idx_full[i] for i in mask_known.nonzero(as_tuple=False).squeeze(1).cpu().tolist()]
                for t_idx, p_idx in zip(idx_list, preds_known):
                    y_true.append(idx_to_label.get(int(t_idx), ''))
                    y_pred.append(idx_to_label.get(int(p_idx), ''))

            sel_csv = model_base / 'selectivity_summary.csv'
            with sel_csv.open('w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['pocket', 'true_target', 'predicted_target'])
                for i, it in enumerate(data):
                    key = it['key']
                    true_name = idx_to_label.get(int(labels[i].item()), '') if labels[i] >= 0 else ''
                    pred_name = idx_to_label.get(int(preds_idx_full[i]), '') if preds_idx_full else ''
                    writer.writerow([key, true_name, pred_name])

            # confusion matrix
            if y_true and y_pred:
                labels_set = sorted(list(set(y_true + y_pred)))
                idx_map = {l: i for i, l in enumerate(labels_set)}
                cm = [[0 for _ in labels_set] for _ in labels_set]
                for t, p in zip(y_true, y_pred):
                    if t in idx_map and p in idx_map:
                        cm[idx_map[t]][idx_map[p]] += 1

                cm_csv = model_base / 'selectivity_confusion.csv'
                with cm_csv.open('w', newline='', encoding='utf-8') as f:
                    w = csv.writer(f)
                    w.writerow([''] + labels_set)
                    for i, lab in enumerate(labels_set):
                        w.writerow([lab] + cm[i])

                # PNG
                try:
                    import matplotlib
                    matplotlib.use('Agg')
                    import matplotlib.pyplot as plt
                    import numpy as _np
                    arr = _np.array(cm)
                    fig, ax = plt.subplots(1, 1, figsize=(4 + len(labels_set), 4))
                    im = ax.imshow(arr, cmap='Blues')
                    ax.set_xticks(range(len(labels_set)))
                    ax.set_yticks(range(len(labels_set)))
                    ax.set_xticklabels(labels_set, rotation=45)
                    ax.set_yticklabels(labels_set)
                    for (i, j), val in _np.ndenumerate(arr):
                        ax.text(j, i, int(val), ha='center', va='center')
                    fig.colorbar(im, ax=ax)
                    out_png = model_base / 'selectivity_confusion.png'
                    fig.tight_layout(); fig.savefig(out_png, dpi=200); plt.close(fig)
                    print('Wrote confusion PNG to', out_png)
                except Exception as e:
                    print('Failed to write confusion PNG:', e)

                # accuracy
                correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
                total = len(y_true)
                acc = (correct / total) if total else 0.0
                print(f'Selectivity classification accuracy: {correct}/{total} = {acc:.2%}')
            else:
                print('No known labels found; skipping confusion matrix')
    except Exception as e:
        print('Evaluation failed:', e)


def _score_with_prototypes(z, prototypes, idx_to_label):
    # z: 1d numpy normalized vector
    sims = {lab: float(np.dot(z, prototypes[lab])) for lab in prototypes}
    ordered = [sims.get(i, float('-inf')) for i in range(len(idx_to_label))]
    return np.array(ordered)



def main():
    p = argparse.ArgumentParser(description='Run pocket_trainer from YAML config. Only --config is accepted (no other CLI flags).')
    p.add_argument('--config', default='config/pocket_trainer.yaml', help='Path to YAML config file with all run options')
    args = p.parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise RuntimeError(f'Config file not found: {cfg_path} - you must provide a YAML config containing all options')
    cfg = yaml.safe_load(cfg_path.read_text()) or {}
    # run_train will validate required keys and raise if anything missing
    run_train(cfg)


if __name__ == '__main__':
    main()
