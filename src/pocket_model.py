import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class GNNPocketEncoder(nn.Module):
    """Compact distance-aware message-passing GNN for pocket encoding.

    - Expects node features `x` with optional last 3 dims being (x,y,z) coordinates.
    - Computes pairwise distances, forms RBF edge features, runs a few
      message-passing steps, then mean-pools node representations and
      projects to `emb_dim`.
    """
    def __init__(self, node_feat_dim: int, emb_dim: int = 128, hidden: int = 128, mp_steps: int = 3, rbf_k: int = 16):
        super().__init__()
        self.node_in = nn.Linear(node_feat_dim, hidden)
        self.edge_mlp = nn.Sequential(
            nn.Linear(rbf_k + 2 * hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden + hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.pool_proj = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, emb_dim),
        )
        self.mp_steps = int(mp_steps)
        self.rbf_k = int(rbf_k)

        # rbf centers and widths
        centers = torch.linspace(0.0, 20.0, steps=self.rbf_k)
        widths = torch.ones_like(centers) * (centers[1] - centers[0] + 1e-6)
        self.register_buffer('rbf_centers', centers)
        self.register_buffer('rbf_widths', widths)

    def _rbf(self, dists: torch.Tensor):
        # dists: [N, N]
        c = self.rbf_centers.view(1, 1, -1)
        w = self.rbf_widths.view(1, 1, -1)
        d = dists.unsqueeze(-1)
        return torch.exp(-0.5 * ((d - c) / (w + 1e-12)) ** 2)

    def forward(self, x: List[torch.Tensor]):
        # accept list for batching (each is [N_i, F]) and return [B, emb_dim]
        outs = []
        for xi in x:
            if xi.numel() == 0:
                outs.append(xi.new_zeros((self.pool_proj[-1].out_features,)))
                continue
            h = self.node_in(xi)
            # compute pairwise distances if coords available (coords expected in last 3 columns)
            if xi.size(1) >= 3:
                coords = xi[:, -3:]
                diff = coords.unsqueeze(1) - coords.unsqueeze(0)
                dists = torch.sqrt((diff ** 2).sum(-1) + 1e-12)
                e = self._rbf(dists)  # [N, N, rbf_k]
                N = xi.size(0)
                # message passing
                for _ in range(self.mp_steps):
                    h_src = h.unsqueeze(1).expand(-1, N, -1)
                    h_dst = h.unsqueeze(0).expand(N, -1, -1).permute(1, 0, 2)
                    # concat src,dst,rbf -> edge input
                    edge_in = torch.cat([h_src, h_dst, e], dim=-1)
                    m = self.edge_mlp(edge_in)
                    # aggregate messages per target node (sum)
                    m_agg = m.sum(dim=1)
                    h = self.update_mlp(torch.cat([h, m_agg], dim=-1))
            else:
                # strict mode: do not fallback to non-geometric MLP
                raise RuntimeError(
                    "Pocket node features missing 3D coordinates (x,y,z). "
                    "GNN requires geometric coordinates; please provide node features with at least 3 dims (last three columns should be xyz)"
                )

            pooled = h.mean(dim=0)
            emb = self.pool_proj(pooled)
            outs.append(emb)
        return torch.stack(outs, dim=0)


def l2_normalize(z, eps=1e-8):
    return z / (z.norm(dim=-1, keepdim=True) + eps)


if __name__ == '__main__':
    m = GNNPocketEncoder(node_feat_dim=23, emb_dim=64)
    x = [torch.randn(12, 23), torch.randn(8, 23)]
    z = m(x)
    print('batch embeddings', z.shape)
