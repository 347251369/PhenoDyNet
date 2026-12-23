from dataclasses import dataclass
from math import log

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from data import Fold

from .pcdge import PCDGE


@dataclass(frozen=True)
class GeneEvidence:
    weights: Tensor
    edges: Tensor
    scores: Tensor
    embedding: Tensor


@dataclass(frozen=True)
class BranchOutput:
    log_probs: Tensor
    representation: Tensor
    similarity: Tensor
    genes: GeneEvidence


def decode_margins(margins: Tensor) -> Tensor:
    history = margins[:, 0] + log(margins.size(1))
    if margins.size(1) == 2:
        d = margins[:, 1]
        risk = torch.stack((-d / 2, d / 2), dim=1)
    else:
        low, high = margins[:, 1:].unbind(1)
        risk = torch.stack((-low, torch.zeros_like(low), high), dim=1)
    return torch.cat((F.logsigmoid(-history)[:, None], F.logsigmoid(history)[:, None] + risk.log_softmax(1)), 1)


def adjusted_product(x: Tensor, neighbours: Tensor, support: Tensor | slice) -> Tensor:
    joint = x * neighbours
    variance = x[support].square().mean(0).clamp_min(0.01)
    scale = neighbours[support].square().mean(0).clamp_min(0.04)
    projection = joint[support].mean(0) / variance
    return joint - 0.5 * projection * (x.square() + neighbours.square() / scale)


class CMCM(nn.Module):
    def __init__(self, classes: int, network: bool) -> None:
        super().__init__()
        self.network = network
        self.encoder = PCDGE(classes)
        self.gate = nn.Sequential(nn.Linear(36, 12), nn.SiLU(), nn.Linear(12, 2))
        self.fusion = nn.Sequential(nn.Linear(34, 24), nn.SiLU(), nn.Dropout(0.12))
        self.rank = nn.Linear(24, 1)
        self.project = nn.Linear(24, 12)
        self.diff_head = nn.Sequential(nn.Linear(36, 16), nn.SiLU(), nn.Linear(16, 1))
        self.proximity = nn.Sequential(nn.Linear(8, 12), nn.SiLU(), nn.Linear(12, 1))
        self.anchor_strength = nn.Parameter(torch.tensor(0.25))
        comparisons = classes - 1
        if not network:
            self.transition = nn.Parameter(torch.zeros(comparisons, comparisons))
        self.knots = nn.Parameter(torch.zeros(90, 4))
        self.intensity = nn.Sequential(nn.Linear(90, 24), nn.SiLU(), nn.Linear(24, 1))

        left = torch.eye(classes)[:-1]
        right = torch.eye(classes)[1:]
        right[0, 1:] = 1 / comparisons
        self.register_buffer("left", left)
        self.register_buffer("right", right)
        if classes == 3:
            self.fusion[0] = nn.Linear(33, 24)
            self.proximity[0] = nn.Linear(6, 12)
            self.diff_head[0] = nn.Linear(24, 16)

        self.calibration = nn.Parameter(torch.zeros(comparisons))
        self.replay = nn.Parameter(torch.full((6, comparisons), 2.2))
        self.strength = nn.Parameter(torch.zeros(comparisons))
        if network:
            self.edge_strength = nn.Parameter(torch.tensor(-1.5))
            self.temp = nn.Parameter(torch.tensor(log(60.0)))
        else:
            initial = torch.eye(comparisons)
            if classes == 4:
                initial[1, 2] = initial[2, 1] = 0.22
            self.register_buffer("initial", initial)
            self.specific = nn.Parameter(torch.zeros(classes))
            self.sharp = nn.Parameter(torch.zeros(comparisons))
            self.read_scale = nn.Parameter(torch.zeros(comparisons))

    def optimization_parameters(self) -> list[nn.Parameter]:
        graph = list(self.encoder.parameters(recurse=False))
        graph_set = set(graph)
        return graph + [p for p in self.parameters() if p not in graph_set]

    def encode(self, fold: Fold, context: tuple[Tensor, Tensor], anchors: Tensor) -> GeneEvidence:
        h, g, first, attention = self.encoder(fold.genetic, *context, fold.index, fold.prior, anchors)
        left, right = self.left @ h, self.right @ h
        contrast = right - left
        gate = self.gate(torch.cat([left, right, contrast], -1))[:, :, 0]
        weight = 0.1 + 1.8 * gate.sigmoid()
        signal = torch.stack([first.mean(1), first.amax(1)], 1) * 5
        extra = torch.cat([signal, contrast.abs().mean((1, 2))[:, None], gate], 1)
        hidden = self.fusion(torch.cat([g, h.mean(1), extra], 1))
        score = (self.rank(hidden) + self.encoder.skip(fold.genetic)).squeeze(-1)
        second = (attention * first[fold.index].transpose(1, 2)).sum(2)
        proximity = torch.log1p(20 * torch.cat([first, second], 1))
        score = score + self.anchor_strength * proximity.mean(1) + self.proximity(proximity).squeeze(1)
        score = score + 0.25 * self.diff_head(contrast.flatten(1)).squeeze(1)
        basis = fold.basis
        score = (
            score
            + (basis * self.knots).sum(-1).sum(-1)
            + self.intensity(basis[..., 2] + 0.5 * basis[..., 3]).flatten()
        )
        return GeneEvidence(0.6 + 0.4 * weight, attention, score, self.project(hidden))

    def match(self, keys: Tensor, queries: Tensor) -> tuple[Tensor, Tensor]:
        gram = keys @ keys.mT
        raw = queries @ keys.mT
        eye = torch.eye(gram.size(-1), device=keys.device).expand_as(gram)
        system = eye + self.strength.exp()[:, None, None] * gram
        inverse = eye / system.abs().sum(-1).amax(-1)[:, None, None]
        for gate in self.replay.sigmoid():
            residual = eye - system @ inverse
            inverse = inverse + gate[:, None, None] * (inverse @ residual)
        return raw @ inverse, raw

    def expression_readout(
        self, genes: GeneEvidence, fold: Fold, support: Tensor, query: Tensor, targets: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        center = fold.x[support].mean(0)
        weights = (genes.weights.log() * (2 * self.sharp.exp())).softmax(0) * len(genes.weights)
        root = weights.T.sqrt()[:, None]
        keys = (fold.x[support] - center)[None] * root
        queries = (query - center)[None] * root
        if fold.classes == 4:
            keys, queries = keys.contiguous(), queries.contiguous()
        sim, raw = self.match(F.normalize(keys, dim=2), F.normalize(queries, dim=2))
        by_class = sim @ targets
        delta = self.right - self.left
        direction = (self.initial + 0.3 * self.transition.tanh()) @ delta
        pair = (by_class * direction[:, None]).sum(-1).T
        pooled = by_class.mean(0)
        gain = self.read_scale.exp() * 24
        margins = torch.lerp(pair, pooled @ delta.T, self.specific[:-1].sigmoid())
        conditional = decode_margins(margins * gain + self.calibration)
        logits = (pooled * gain.mean()).log_softmax(1)
        mixed = torch.lerp(conditional, logits, self.specific[-1].sigmoid())
        z = F.normalize((fold.x - center) * root.mean(0), dim=1)
        return mixed.log_softmax(1), z, raw

    def network_readout(
        self, genes: GeneEvidence, fold: Fold, support: Tensor, query: Tensor, targets: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        prior = F.normalize(fold.prior, p=1, dim=-1)
        alpha = torch.lerp(prior, genes.edges.mean(1), self.edge_strength.sigmoid())
        x = torch.cat((fold.x, query))
        neighbours = (x[:, fold.index] * alpha).sum(-1)
        product = x * neighbours if self.training else adjusted_product(x, neighbours, support)
        feat = product - product[support].mean(0)
        root = genes.weights.T.sqrt()
        code = F.normalize(feat[None] * root[:, None], dim=2)
        sim, _ = self.match(code[:, support], code[:, len(fold.x) :])
        read = sim @ targets
        pooled = read.mean(0)
        delta = self.right - self.left
        direction = (read * delta[:, None]).sum(-1).T - pooled @ delta.T
        logits = self.temp.exp() * pooled
        history = torch.logsumexp(logits[:, 1:], 1) - log(fold.classes - 1) - logits[:, 0]
        margins = torch.cat([history[:, None], logits[:, 1:].diff(dim=1)], dim=1)
        z = F.normalize(feat[: len(fold.x)] * root.mean(0), dim=1)
        return decode_margins(margins + self.temp.exp() * direction + self.calibration), z, sim

    def forward(
        self,
        fold: Fold,
        support: Tensor,
        query: Tensor,
        anchors: Tensor,
        context: tuple[Tensor, Tensor] | None = None,
    ) -> BranchOutput:
        if context is None:
            context = fold.context(support)
        genes = self.encode(fold, context, anchors)
        labels = F.one_hot(fold.y[support], fold.classes).float()
        readout = self.network_readout if self.network else self.expression_readout
        log_probs, embedding, similarity = readout(genes, fold, support, query, labels / labels.sum(0))
        return BranchOutput(log_probs, embedding, similarity, genes)
