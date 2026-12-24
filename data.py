from itertools import combinations
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold


FOLDS = (1, 2, 3, 4, 5)
HOLDOUTS = tuple((k,) for k in FOLDS) + tuple(combinations(FOLDS, 2))


class Cohort:
    def __init__(self, x, y, index, prior, genetic, positive):
        self.x = x
        self.y = y
        self.index = index
        self.prior = prior
        self.genetic = genetic
        self.positive = positive
        self.classes = int(y.max()) + 1


def read_cohort(path, priors=None):
    with np.load(path, allow_pickle=False) as data:
        X = data['x']
        Y = data['y']
        genes = data['genes']
        if X.ndim != 2 or Y.shape != (len(X),) or genes.shape != (X.shape[1],):
            raise ValueError('Check the numbers of samples, labels and genes.')
        for name in ('ids', 'subjects'):
            if name in data:
                ids = data[name]
                if ids.shape != Y.shape or len(np.unique(ids)) != len(Y):
                    raise ValueError(f'Each sample needs a unique entry in {name}.')

    with np.load(priors or path, allow_pickle=False) as graph:
        if not np.array_equal(genes, graph['genes']):
            raise ValueError('Gene order must match in the expression and prior files.')
        index = graph['index']
        prior = graph['prior'] if 'prior' in graph else graph['weight']
        genetic = graph['genetic'] if 'genetic' in graph else graph['genetics']
        positive = graph['positive']

    check_data(X, Y, genes, index, prior, genetic, positive)
    index = np.where(prior > 0, index, 0).astype(np.int64)
    Y = Y.astype(np.int64)
    prior = prior.astype(np.float32)
    positive = positive.astype(np.int64)
    return Cohort(X, Y, index, prior, genetic, positive)


def check_data(X, Y, genes, index, prior, genetic, positive):
    if not np.issubdtype(Y.dtype, np.integer) or np.any(Y < 0):
        raise ValueError('Class labels must be nonnegative integers.')
    labels, counts = np.unique(Y, return_counts=True)
    if len(labels) not in (3, 4) or not np.array_equal(labels, np.arange(len(labels))):
        raise ValueError('Use three or four ordered classes starting at zero.')
    if counts.min() < len(FOLDS):
        raise ValueError('Each class needs at least five samples.')

    n = len(genes)
    if n == 0 or len(np.unique(genes)) != n:
        raise ValueError('Gene identifiers must be nonempty and unique.')
    if genetic.shape != (n, 90) or positive.shape != (n,) or not np.isin(positive, [0, 1]).all():
        raise ValueError('Each gene needs 90 genetic features and a binary anchor label.')
    if index.ndim != 2 or index.shape[0] != n or index.shape != prior.shape:
        raise ValueError('Neighbour indices and weights must have the same shape.')
    if not np.issubdtype(index.dtype, np.integer) or np.any(prior < 0):
        raise ValueError('Use integer neighbour indices and nonnegative weights.')
    for values in (X, genetic, prior):
        if not np.isfinite(values).all():
            raise ValueError('Input arrays contain missing or infinite values.')
    invalid = (index < 0) | (index >= n) | (index == np.arange(n)[:, None])
    if np.any((prior > 0) & invalid):
        raise ValueError('A positive edge needs a valid neighbour other than the gene itself.')


def split_folds(y, seed):
    kfold = StratifiedKFold(n_splits=len(FOLDS), shuffle=True, random_state=seed)
    folds = np.empty(len(y), dtype=np.int64)
    for k, (_, test) in enumerate(kfold.split(np.zeros(len(y)), y), 1):
        folds[test] = k
    return folds


def encode_genetics(a):
    scale = []
    for values in a.T:
        positive = values[values > 0]
        scale.append(np.median(positive) if len(positive) else 1.0)
    scale = np.array(scale)
    spread = np.maximum(2 * a.std(0).clip(0.025), 0.7 * scale)
    x = 2 * np.arcsinh((a - a.mean(0)) / spread)
    z = a / scale

    low = np.minimum(z * 4, 1)
    medium = np.log1p(np.maximum(z - 1, 0))
    high = np.log1p(np.maximum(z - 2, 0))
    basis = np.stack([x, low, medium, high], axis=2)
    basis -= basis.mean(0)
    return x.astype(np.float32), basis.astype(np.float32)


class Fold:
    def __init__(self, x, y, index, prior, genetic, basis, positive, classes):
        self.x = x
        self.y = y
        self.index = index
        self.prior = prior
        self.genetic = genetic
        self.basis = basis
        self.positive = positive
        self.classes = classes

    def context(self, support):
        X, Y = self.x[support], self.y[support]
        nodes, edges = [], []
        for i in range(self.classes):
            x = X[Y == i]
            mean = x.mean(0)
            std = x.std(0, unbiased=False)
            z = F.normalize(x - mean, dim=0, eps=1e-6).T.contiguous()
            corr = (z[:, None] * z[self.index]).sum(-1)
            nodes.append(torch.stack([mean, std], dim=1))
            edges.append(corr)
        return torch.stack(nodes, dim=1), torch.stack(edges, dim=1)


def prepare_fold(raw, train, test, device):
    if np.intersect1d(train, test).size:
        raise ValueError('Training and test sets overlap.')

    Xtrain = raw.x[train].astype(np.float64)
    keep = ((Xtrain > 7).mean(0) >= 0.2) & (Xtrain.std(0) > 1e-7)
    cols = np.where(keep)[0]
    positive = raw.positive[cols]
    if positive.sum() < 5 or positive.all():
        raise ValueError('Too few anchor or unlabelled genes after filtering.')

    Xtrain = Xtrain[:, cols]
    Xtest = raw.x[test][:, cols]
    mean = Xtrain.mean(0)
    std = Xtrain.std(0).clip(0.05)
    Xtrain = ((Xtrain - mean) / std).astype(np.float32)
    Xtest = ((Xtest - mean) / std).astype(np.float32)

    new_index = np.full(len(keep), -1, dtype=np.int64)
    new_index[cols] = np.arange(len(cols))
    index = new_index[raw.index[cols]]
    prior = raw.prior[cols] * (index >= 0)
    index = np.where(prior > 0, index, np.arange(len(cols))[:, None])
    if not np.any(prior):
        raise ValueError('No gene relationships remain in this fold.')

    genetic, basis = encode_genetics(raw.genetic[cols])
    inputs = [Xtrain, raw.y[train], index, prior, genetic, basis, positive]
    tensors = [torch.as_tensor(x, device=device) for x in inputs]
    train_data = Fold(*tensors, classes=raw.classes)
    return train_data, torch.as_tensor(Xtest, device=device)
