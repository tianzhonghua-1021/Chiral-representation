from __future__ import annotations

import torch
from torch import nn


# Minimal SchNet adapter based on the official SchNetPack SchNet implementation:
# https://github.com/atomistic-machine-learning/schnetpack/blob/master/src/schnetpack/representation/schnet.py
# Papers:
# - SchNet: A continuous-filter convolutional neural network for modeling quantum interactions, NeurIPS 2017.
# - SchNet - a deep learning architecture for molecules and materials, J. Chem. Phys. 2018.
#
# This file avoids importing the full SchNetPack package because it is not installed
# in the current environment. The interaction block follows the official SchNet
# continuous-filter convolution interface: atom embedding -> distance RBF filters
# -> scatter-add neighbor aggregation -> residual interaction updates.


def shifted_softplus(x):
    return torch.nn.functional.softplus(x) - torch.log(torch.tensor(2.0, device=x.device))


class Dense(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, activation=None):
        super().__init__(in_features, out_features, bias=bias)
        self.activation = activation

    def forward(self, x):
        y = super().forward(x)
        return self.activation(y) if self.activation is not None else y


class GaussianRBF(nn.Module):
    def __init__(self, n_rbf=32, cutoff=5.0):
        super().__init__()
        self.n_rbf = n_rbf
        centers = torch.linspace(0.0, cutoff, n_rbf)
        self.register_buffer("centers", centers)
        self.gamma = float(n_rbf) / cutoff

    def forward(self, distances):
        return torch.exp(-self.gamma * (distances.unsqueeze(-1) - self.centers) ** 2)


class CosineCutoff(nn.Module):
    def __init__(self, cutoff=5.0):
        super().__init__()
        self.cutoff = cutoff

    def forward(self, distances):
        values = 0.5 * (torch.cos(torch.clamp(distances, max=self.cutoff) * torch.pi / self.cutoff) + 1.0)
        return values * (distances < self.cutoff).float()


def scatter_add(src, index, dim_size):
    out = src.new_zeros((dim_size, src.shape[-1]))
    out.index_add_(0, index, src)
    return out


class SchNetInteraction(nn.Module):
    def __init__(self, n_atom_basis, n_rbf, n_filters, activation=shifted_softplus):
        super().__init__()
        self.in2f = Dense(n_atom_basis, n_filters, bias=False)
        self.f2out = nn.Sequential(
            Dense(n_filters, n_atom_basis, activation=activation),
            Dense(n_atom_basis, n_atom_basis),
        )
        self.filter_network = nn.Sequential(
            Dense(n_rbf, n_filters, activation=activation),
            Dense(n_filters, n_filters),
        )

    def forward(self, x, f_ij, idx_i, idx_j, rcut_ij):
        x = self.in2f(x)
        wij = self.filter_network(f_ij) * rcut_ij[:, None]
        x_ij = x[idx_j] * wij
        return self.f2out(scatter_add(x_ij, idx_i, x.shape[0]))


class SchNet(nn.Module):
    def __init__(self, n_atom_basis=64, n_interactions=3, n_rbf=32, cutoff=5.0, n_filters=None):
        super().__init__()
        self.embedding = nn.Embedding(119, n_atom_basis)
        self.radial_basis = GaussianRBF(n_rbf, cutoff)
        self.cutoff_fn = CosineCutoff(cutoff)
        n_filters = n_filters or n_atom_basis
        self.interactions = nn.ModuleList(
            [SchNetInteraction(n_atom_basis, n_rbf, n_filters) for _ in range(n_interactions)]
        )

    def forward(self, atomic_numbers, coords, edge_index):
        idx_i, idx_j = edge_index
        rij = coords[idx_i] - coords[idx_j]
        dij = torch.linalg.norm(rij, dim=-1)
        fij = self.radial_basis(dij)
        rcut = self.cutoff_fn(dij)
        x = self.embedding(atomic_numbers.clamp(max=118))
        for interaction in self.interactions:
            x = x + interaction(x, fij, idx_i, idx_j, rcut)
        return x
