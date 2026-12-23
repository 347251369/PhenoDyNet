from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from data import FOLDS, Fold
from models.cmcm import CMCM
from models.dmd import DMD, Profiles, SupportMemory, Views


class Prediction(NamedTuple):
    train: Tensor
    test: Tensor
    views: Views
    affinity: Tensor | None = None


@torch.no_grad()
def predict_fold(
    branches: tuple[list[CMCM], list[CMCM]],
    fold: Fold,
    query: Tensor,
    train: np.ndarray,
    test: np.ndarray,
    *,
    outer: bool,
) -> Prediction:
    support = torch.arange(len(fold.y), device=fold.x.device)
    context = fold.context(support)
    anchors = fold.positive.float()
    expression, network = branches

    def ensemble(models: list[CMCM]) -> tuple[Tensor, Tensor, Tensor | None]:
        outputs = [model(fold, support, query, anchors, context) for model in models]
        p = torch.stack([out.log_probs.exp() for out in outputs]).mean(0).double()
        weights = torch.stack([out.genes.weights for out in outputs]).mean(0)
        edges = torch.stack([out.genes.edges for out in outputs]).mean(0) if models[0].network else None
        return p, weights, edges

    b, expression_weight, _ = ensemble(expression)
    e, network_weight, attention = ensemble(network)
    if attention is None:
        raise ValueError("Expected the network branch after the expression branch.")
    mix = torch.stack([net.edge_strength.sigmoid() for net in network]).mean()
    profiles = Profiles(
        torch.cat([fold.x, query]),
        fold.y,
        fold.index,
        F.normalize(fold.prior, p=1, dim=-1),
        context[1],
        attention,
        mix,
        expression_weight,
        network_weight,
    )
    views, affinity = DMD.encode(profiles, b, e, outer=outer)
    return Prediction(torch.as_tensor(train), torch.as_tensor(test), views, affinity)


def assemble(predictions: dict[tuple[int, ...], Prediction], outer: int) -> SupportMemory:
    held = predictions[(outer,)]
    support, trials = [], [held.views]
    ids, inner = [], []
    for j in FOLDS:
        if j == outer:
            continue
        block = predictions[tuple(sorted((outer, j)))]
        validation = predictions[(j,)].test
        excluded = torch.cat((validation, held.test))
        if not torch.equal(block.test, excluded.sort().values) or torch.isin(block.train, excluded).any():
            raise ValueError("A paired holdout has inconsistent training or evaluation indices.")
        support.append(block.views.select(torch.isin(block.test, validation)))
        trials.append(block.views.select(torch.isin(block.test, held.test)))
        ids.append(validation)
        inner.append(torch.full_like(validation, j))

    train = torch.cat(ids)
    if not torch.equal(train.sort().values, held.train) or held.affinity is None:
        raise ValueError("Support indices do not match the outer training fold.")
    n = len(train)
    order = torch.searchsorted(held.train, train)
    similarity = held.affinity[:, :, order]
    affinity = torch.cat([similarity[:, order], similarity[:, n:].repeat(1, len(trials), 1)], 1)
    return SupportMemory(
        Views.concatenate(support),
        Views.concatenate(trials),
        affinity,
        torch.cat(inner),
        train,
        held.test,
    )
