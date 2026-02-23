import torch
import torch.nn as nn
import numpy as np


class MetricLearningModel(nn.Module):
    def __init__(self, input_dim: int, projection_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, projection_dim),
        )
        self.classifier = nn.Linear(projection_dim, num_classes)

    def forward(self, x: torch.Tensor, return_projection: bool = False):
        proj = self.projection(x)
        logits = self.classifier(proj)
        if return_projection:
            return logits, proj
        return logits


def compute_triplet_loss(projections: torch.Tensor, labels: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    device = projections.device
    loss = torch.tensor(0.0, device=device)
    num = 0
    unique = labels.unique()
    for lbl in unique:
        mask = labels == lbl
        pos = projections[mask]
        neg = projections[~mask]
        if pos.size(0) < 2 or neg.size(0) == 0:
            continue
        for i in range(pos.size(0)):
            a = pos[i]
            other = pos[torch.arange(pos.size(0)) != i]
            if other.size(0) == 0:
                continue
            pos_d = torch.norm(a - other, dim=1)
            neg_d = torch.norm(a.unsqueeze(0) - neg, dim=1)
            hardest_pos = pos_d.max()
            hardest_neg = neg_d.min()
            trip = torch.relu(hardest_pos - hardest_neg + margin)
            loss = loss + trip
            num += 1
    if num == 0:
        return torch.tensor(0.0, device=device)
    return loss / float(num)


def sample_indices_by_class(labels: torch.Tensor, max_per_class: int, seed: int):
    if max_per_class <= 0:
        return torch.arange(labels.size(0), device=labels.device)
    np_rng = np.random.default_rng(seed)
    labels_np = labels.cpu().numpy()
    inds = []
    for lbl in np.unique(labels_np):
        cls_idx = np.where(labels_np == lbl)[0]
        if len(cls_idx) > max_per_class:
            sel = np_rng.choice(cls_idx, size=max_per_class, replace=False)
        else:
            sel = cls_idx
        inds.extend(list(sel))
    if not inds:
        return torch.arange(labels.size(0), device=labels.device)
    return torch.tensor(inds, dtype=torch.long, device=labels.device)
