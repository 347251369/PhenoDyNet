from collections import namedtuple
from math import log
import torch
from torch import nn
import torch.nn.functional as F
from .pcdge import PCDGE


GeneEvidence = namedtuple('GeneEvidence', ['weights', 'edges', 'scores', 'embedding'])
BranchOutput = namedtuple('BranchOutput', ['log_probs', 'representation', 'similarity', 'genes'])


class CMCM(nn.Module):
    def __init__(self, classes, network):
        super(CMCM, self).__init__()
        self.network = network
        self.encoder = PCDGE(classes)
        self.gate = nn.Sequential(nn.Linear(36, 12), nn.SiLU(), nn.Linear(12, 2))
        self.fusion = nn.Sequential(nn.Linear(34, 24), nn.SiLU(), nn.Dropout(0.12))
        self.rank = nn.Linear(24, 1)
        self.project = nn.Linear(24, 12)
        self.diff_head = nn.Sequential(nn.Linear(36, 16), nn.SiLU(), nn.Linear(16, 1))
        self.proximity = nn.Sequential(nn.Linear(8, 12), nn.SiLU(), nn.Linear(12, 1))
        self.anchor_strength = nn.Parameter(torch.tensor(0.25))

        n = classes - 1
        if not network:
            self.transition = nn.Parameter(torch.zeros(n, n))
        self.knots = nn.Parameter(torch.zeros(90, 4))
        self.intensity = nn.Sequential(nn.Linear(90, 24), nn.SiLU(), nn.Linear(24, 1))

        left = torch.eye(classes)[:-1]
        right = torch.eye(classes)[1:]
        right[0, 1:] = 1 / n
        self.register_buffer('left', left)
        self.register_buffer('right', right)
        if classes == 3:
            self.fusion[0] = nn.Linear(33, 24)
            self.proximity[0] = nn.Linear(6, 12)
            self.diff_head[0] = nn.Linear(24, 16)

        self.calibration = nn.Parameter(torch.zeros(n))
        self.replay = nn.Parameter(torch.full((6, n), 2.2))
        self.strength = nn.Parameter(torch.zeros(n))
        if network:
            self.edge_strength = nn.Parameter(torch.tensor(-1.5))
            self.temp = nn.Parameter(torch.tensor(log(60.0)))
        else:
            initial = torch.eye(n)
            if classes == 4:
                initial[1, 2] = initial[2, 1] = 0.22
            self.register_buffer('initial', initial)
            self.specific = nn.Parameter(torch.zeros(classes))
            self.sharp = nn.Parameter(torch.zeros(n))
            self.read_scale = nn.Parameter(torch.zeros(n))

    def forward(self, fold, support, query, anchors, context=None):
        if context is None:
            context = fold.context(support)
        genes = self.encode(fold, context, anchors)
        labels = F.one_hot(fold.y[support], fold.classes).float()
        targets = labels / labels.sum(0)

        if self.network:
            log_prob, features, similarity = self.network_readout(genes, fold, support, query, targets)
        else:
            log_prob, features, similarity = self.expression_readout(genes, fold, support, query, targets)
        return BranchOutput(log_prob, features, similarity, genes)

    def encode(self, fold, context, anchors):
        node, corr = context
        h, g, first, attention = self.encoder(fold.genetic, node, corr, fold.index, fold.prior, anchors)
        left = torch.matmul(self.left, h)
        right = torch.matmul(self.right, h)
        diff = right - left
        gate = self.gate(torch.cat([left, right, diff], dim=-1))[:, :, 0]
        weights = 0.1 + 1.8 * gate.sigmoid()

        anchor = torch.stack([first.mean(1), first.amax(1)], dim=1) * 5
        change = diff.abs().mean((1, 2))[:, None]
        extra = torch.cat([anchor, change, gate], dim=1)
        hidden = self.fusion(torch.cat([g, h.mean(1), extra], dim=1))
        score = (self.rank(hidden) + self.encoder.skip(fold.genetic)).squeeze(-1)

        second = (attention * first[fold.index].transpose(1, 2)).sum(2)
        proximity = torch.log1p(20 * torch.cat([first, second], dim=1))
        score = score + self.anchor_strength * proximity.mean(1) + self.proximity(proximity).squeeze(1)
        score = score + 0.25 * self.diff_head(diff.flatten(1)).squeeze(1)

        basis = fold.basis
        intensity = self.intensity(basis[:, :, 2] + 0.5 * basis[:, :, 3])
        score = score + (basis * self.knots).sum(-1).sum(-1) + intensity.flatten()
        weights = 0.6 + 0.4 * weights
        return GeneEvidence(weights, attention, score, self.project(hidden))

    def expression_readout(self, genes, fold, support, query, targets):
        center = fold.x[support].mean(0)
        scores = genes.weights.log() * (2 * self.sharp.exp())
        weights = scores.softmax(0) * len(genes.weights)
        weights = weights.T.sqrt()[:, None]
        Xtrain = (fold.x[support] - center)[None] * weights
        Xtest = (query - center)[None] * weights
        if fold.classes == 4:
            Xtrain = Xtrain.contiguous()
            Xtest = Xtest.contiguous()
        similarity, raw = self.match(F.normalize(Xtrain, dim=2), F.normalize(Xtest, dim=2))

        scores = torch.matmul(similarity, targets)
        mean_score = scores.mean(0)
        diff = self.right - self.left
        mapping = self.initial + 0.3 * self.transition.tanh()
        direction = torch.matmul(mapping, diff)
        pair = (scores * direction[:, None]).sum(-1).T
        average = torch.matmul(mean_score, diff.T)
        margin = torch.lerp(pair, average, self.specific[:-1].sigmoid())

        scale = self.read_scale.exp() * 24
        pair_log_prob = decode_margins(margin * scale + self.calibration)
        class_log_prob = (mean_score * scale.mean()).log_softmax(1)
        output = torch.lerp(pair_log_prob, class_log_prob, self.specific[-1].sigmoid())
        features = F.normalize((fold.x - center) * weights.mean(0), dim=1)
        return output.log_softmax(1), features, raw

    def network_readout(self, genes, fold, support, query, targets):
        prior = F.normalize(fold.prior, p=1, dim=-1)
        attention = torch.lerp(prior, genes.edges.mean(1), self.edge_strength.sigmoid())
        x = torch.cat([fold.x, query])
        neighbours = (x[:, fold.index] * attention).sum(-1)
        if self.training:
            product = x * neighbours
        else:
            product = adjusted_product(x, neighbours, support)

        product = product - product[support].mean(0)
        weights = genes.weights.T.sqrt()
        features = F.normalize(product[None] * weights[:, None], dim=2)
        n = len(fold.x)
        similarity, _ = self.match(features[:, support], features[:, n:])

        scores = torch.matmul(similarity, targets)
        mean_score = scores.mean(0)
        diff = self.right - self.left
        pair = (scores * diff[:, None]).sum(-1).T
        change = pair - torch.matmul(mean_score, diff.T)
        logits = self.temp.exp() * mean_score
        status = torch.logsumexp(logits[:, 1:], 1) - log(fold.classes - 1) - logits[:, 0]
        margin = torch.cat([status[:, None], logits[:, 1:].diff(dim=1)], dim=1)
        output = decode_margins(margin + self.temp.exp() * change + self.calibration)
        embedding = F.normalize(product[:n] * weights.mean(0), dim=1)
        return output, embedding, similarity

    def match(self, keys, queries):
        keys_t = keys.transpose(-2, -1)
        gram = torch.matmul(keys, keys_t)
        similarity = torch.matmul(queries, keys_t)
        eye = torch.eye(gram.size(-1), device=keys.device).expand_as(gram)
        matrix = eye + self.strength.exp()[:, None, None] * gram
        inverse = eye / matrix.abs().sum(-1).amax(-1)[:, None, None]
        for gate in self.replay.sigmoid():
            residual = eye - torch.matmul(matrix, inverse)
            inverse = inverse + gate[:, None, None] * torch.matmul(inverse, residual)
        return torch.matmul(similarity, inverse), similarity

    def optimization_parameters(self):
        graph = list(self.encoder.parameters(recurse=False))
        first = set(graph)
        return graph + [p for p in self.parameters() if p not in first]


def adjusted_product(x, neighbours, support):
    product = x * neighbours
    x_scale = x[support].square().mean(0).clamp_min(0.01)
    neighbour_scale = neighbours[support].square().mean(0).clamp_min(0.04)
    weight = product[support].mean(0) / x_scale
    correction = 0.5 * weight * (x.square() + neighbours.square() / neighbour_scale)
    return product - correction


def decode_margins(margins):
    status = margins[:, 0] + log(margins.size(1))
    if margins.size(1) == 2:
        diff = margins[:, 1]
        risk = torch.stack([-diff / 2, diff / 2], dim=1)
    else:
        low, high = margins[:, 1:].unbind(1)
        risk = torch.stack([-low, torch.zeros_like(low), high], dim=1)

    control = F.logsigmoid(-status)[:, None]
    patient = F.logsigmoid(status)[:, None] + risk.log_softmax(1)
    return torch.cat([control, patient], dim=1)
