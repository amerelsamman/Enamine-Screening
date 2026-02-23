import torch
import torch.nn as nn
import numpy as np
from typing import Sequence


def deterministic_ligand_vector(key: str, dim: int = 128, scale: float = 1.0):
    """Return a deterministic pseudo-embedding for a ligand/key string.

    This is a lightweight placeholder for the real ligand encoder. It
    produces a reproducible vector per key using a seeded RNG.
    """
    h = abs(hash(key)) & 0xFFFFFFFF
    rs = np.random.RandomState(h)
    v = rs.randn(dim).astype(np.float32) * scale
    return torch.from_numpy(v)


class LigandProjection(nn.Module):
    """Simple projection MLP mapping ligand vectors -> joint embedding space."""
    def __init__(self, in_dim: int = 128, out_dim: int = 128, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


if __name__ == '__main__':
    v = deterministic_ligand_vector('PGK2_cmp21', 128)
    print('lig vec', v.shape)
    m = LigandProjection(128, 64)
    print('proj', m(v.unsqueeze(0)).shape)
