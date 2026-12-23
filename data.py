from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch import Tensor
from torch.nn import functional as F

FOLDS = tuple(range(1, 6))
HOLDOUTS = tuple((fold,) for fold in FOLDS) + tuple(combinations(FOLDS, 2))


@dataclass(frozen=True)
class Cohort:
    x: np.ndarray
    y: np.ndarray
    index: np.ndarray
    prior: np.ndarray
    genetic: np.ndarray
    positive: np.ndarray

    @property
    def classes(self) -> int:
        return int(self.y.max()) + 1


def read_cohort(path: Path, priors: Path | None = None) -> Cohort:
    with np.load(path, allow_pickle=False) as data:
        x, y, genes = data["x"], data["y"], data["genes"]
        if x.ndim != 2 or y.shape != (len(x),) or genes.shape != (x.shape[1],):
            raise ValueError("Inconsistent sample or gene dimensions.")
        for name in ("ids", "subjects"):
            if name in data and (data[name].shape != y.shape or np.unique(data[name]).size != len(y)):
                raise ValueError(f"Expected one distinct {name} entry per sample.")
    with np.load(priors or path, allow_pickle=False) as graph:
        if not np.array_equal(genes, graph["genes"]):
            raise ValueError("Expression and priors must have identical gene order.")
        index, positive = graph["index"], graph["positive"]
        prior = graph["prior" if "prior" in graph else "weight"]
        genetic = graph["genetic" if "genetic" in graph else "genetics"]

    n = len(genes)
    if not n or len(np.unique(genes)) != n:
        raise ValueError("Gene identifiers must be nonempty and unique.")
    if not np.issubdtype(y.dtype, np.integer) or np.any(y < 0):
        raise ValueError("Phenotypes must be nonnegative integer codes.")
    labels, counts = np.unique(y, return_counts=True)
    if len(labels) not in (3, 4) or not np.array_equal(labels, np.arange(len(labels))):
        raise ValueError("Expected three or four ordered classes starting at zero.")
    if counts.min() < len(FOLDS):
        raise ValueError("Each phenotype needs at least five individuals.")
    if genetic.shape != (n, 90) or positive.shape != (n,) or not np.isin(positive, (0, 1)).all():
        raise ValueError("Expected 90 genetic features and one binary anchor flag per gene.")
    if index.ndim != 2 or index.shape[0] != n or index.shape != prior.shape:
        raise ValueError("Neighbour indices and priors must be aligned by gene.")
    if not np.issubdtype(index.dtype, np.integer) or np.any(prior < 0):
        raise ValueError("Expected integer neighbour indices and nonnegative priors.")
    if not all(np.isfinite(a).all() for a in (x, genetic, prior)):
        raise ValueError("Input arrays contain missing or infinite values.")
    active = prior > 0
    if np.any(active & ((index < 0) | (index >= n) | (index == np.arange(n)[:, None]))):
        raise ValueError("A positive edge requires a valid, distinct neighbour.")
    return Cohort(
        x,
        y.astype(np.int64),
        np.where(active, index, 0).astype(np.int64),
        prior.astype(np.float32),
        genetic,
        positive.astype(np.int64),
    )


def split_folds(y: np.ndarray, seed: int) -> np.ndarray:
    splitter = StratifiedKFold(len(FOLDS), shuffle=True, random_state=seed)
    folds = np.empty(len(y), dtype=np.int64)
    for k, (_, held) in enumerate(splitter.split(np.zeros(len(y)), y), 1):
        folds[held] = k
    return folds


def encode_genetics(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = np.array([np.median(v[v > 0]) if np.any(v > 0) else 1.0 for v in a.T])
    spread = np.maximum(2 * a.std(0).clip(0.025), scale * 0.7)
    x = 2 * np.arcsinh((a - a.mean(0)) / spread)
    z = a / scale
    basis = np.stack(
        [x, np.minimum(z * 4, 1), np.log1p(np.maximum(z - 1, 0)), np.log1p(np.maximum(z - 2, 0))],
        axis=2,
    )
    basis -= basis.mean(0)
    return x.astype(np.float32), basis.astype(np.float32)


@dataclass(frozen=True)
class Fold:
    x: Tensor
    y: Tensor
    index: Tensor
    prior: Tensor
    genetic: Tensor
    basis: Tensor
    positive: Tensor
    classes: int

    def context(self, support: Tensor) -> tuple[Tensor, Tensor]:
        x, y = self.x[support], self.y[support]
        nodes, edges = [], []
        for c in range(self.classes):
            values = x[y == c]
            mean = values.mean(0)
            z = F.normalize(values - mean, dim=0, eps=1e-6).T.contiguous()
            nodes.append(torch.stack((mean, values.std(0, unbiased=False)), 1))
            edges.append((z[:, None] * z[self.index]).sum(-1))
        return torch.stack(nodes, 1), torch.stack(edges, 1)


def prepare_fold(raw: Cohort, train: np.ndarray, test: np.ndarray, device: torch.device) -> tuple[Fold, Tensor]:
    if np.intersect1d(train, test).size:
        raise ValueError("Training and evaluation sets overlap.")
    x = raw.x[train].astype(np.float64)
    keep = ((x > 7).mean(0) >= 0.2) & (x.std(0) > 1e-7)
    cols = np.flatnonzero(keep)
    positive = raw.positive[cols]
    if positive.sum() < 5 or positive.all():
        raise ValueError("Insufficient anchor or unlabelled genes after expression filtering.")

    x = x[:, cols]
    mean, scale = x.mean(0), x.std(0).clip(0.05)
    lookup = np.full(len(keep), -1, dtype=np.int64)
    lookup[cols] = np.arange(len(cols))
    index = lookup[raw.index[cols]]
    prior = raw.prior[cols] * (index >= 0)
    index = np.where(prior > 0, index, np.arange(len(cols))[:, None])
    if not np.any(prior):
        raise ValueError("No usable gene relationships in this fold.")
    genetic, basis = encode_genetics(raw.genetic[cols])

    x_train = ((x - mean) / scale).astype(np.float32)
    x_test = ((raw.x[test][:, cols] - mean) / scale).astype(np.float32)
    inputs = (x_train, raw.y[train], index, prior, genetic, basis, positive)
    fold = Fold(*(torch.as_tensor(a, device=device) for a in inputs), classes=raw.classes)
    return fold, torch.as_tensor(x_test, device=device)
