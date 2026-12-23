from __future__ import annotations

from collections.abc import Callable, Iterator
from math import log
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cmcm import adjusted_product


class DMD:
    @staticmethod
    @torch.no_grad()
    def encode(data: Profiles, expression: Tensor, network: Tensor, *, outer: bool) -> tuple[Views, Tensor | None]:
        base = fuse(expression, network, data.y.bincount(minlength=expression.size(1)))
        neighbours = data.neighbours()
        signal = data.retrieve(base, *neighbours)
        if data.x.device.type != "cpu":
            data = Profiles(*(v.cpu() for v in data))
            neighbours = data.neighbours()
        local, channels, affinity = data.local_views(outer, *neighbours)
        return Views(signal, base.cpu(), expression.cpu(), network.cpu(), local, channels), affinity

    @staticmethod
    def select(memory: SupportMemory, y: Tensor) -> bool:
        logits = log_prob(memory.support.base)
        margin = logits[:, 1:].amax(1) - logits[:, 0]
        scores = torch.stack([margin, memory.support.retrieved], 1)
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite validation evidence.")
        auc = []
        for fold in memory.inner.unique():
            mask = memory.inner == fold
            auc.append(concordance(scores[mask], y[mask] == 0, y[mask] > 0))
        fused, direct = torch.stack(auc).mean(0)
        return bool(direct > fused)

    def predict(self, memory: SupportMemory, y: Tensor) -> Tensor:
        support, trials = memory.support, memory.trials
        classes, n, m = support.base.size(1), len(y), len(memory.test)
        if n != len(memory.train) or y.bincount(minlength=classes).min() == 0:
            raise ValueError("The support set must include all classes and match the training indices.")
        if self.select(memory, y):
            return self.direct(support.features(), trials.features().reshape(-1, m, 4), y, classes)

        base = restore(support.signal, classes)
        calibration = RankCalibration(y, classes)
        decoder, anchor = calibration.fit(support.signal, base, memory.inner)
        views = Views.concatenate([support, trials])
        residual = ResidualDecoder(views, torch.cat([base, trials.base]), y, anchor, memory.affinity)
        scores = residual.refine(decoder)
        return calibration.levels(scores[:n], scores[n:].reshape(-1, m, classes))

    @staticmethod
    def direct(x: Tensor, trials: Tensor, y: Tensor, classes: int) -> Tensor:
        pairs = list(comparisons(y, classes))
        center = torch.stack([0.5 * (x[a].mean(0) + x[b].mean(0)) for a, b in pairs])
        scale = torch.stack([x[a | b].std(0) for a, b in pairs]).clamp_min(1e-6)
        attention = nn.Parameter(x.new_zeros(x.size(1)))
        logscale = nn.Parameter(x.new_zeros(classes - 1))
        offset = nn.Parameter(torch.zeros_like(logscale))
        target = F.one_hot(y, classes).double()
        weights = target.sum(0).reciprocal()

        def decode(data: Tensor) -> tuple[Tensor, Tensor]:
            z = ((data.unsqueeze(-2) - center) / scale).clamp(-3, 3)
            root = (z[..., 0, :] * (2 * attention).softmax(-1)).sum(-1, keepdim=True)
            margins = torch.cat([root, z[..., 1:, -1]], -1) * (1.2 * logscale.tanh()).exp() + offset
            h = margins[..., :1]
            logits = F.pad(margins[..., 1:].cumsum(-1), (1, 0))
            risk = (logits - logits.mean(-1, keepdim=True)).log_softmax(-1)
            return torch.cat([F.logsigmoid(-h), F.logsigmoid(h) + risk], -1), margins

        def objective() -> Tensor:
            logp, margins = decode(x)
            rank = [F.softplus(margins[a, j] - margins[b, j, None]).mean() for j, (a, b) in enumerate(pairs)]
            penalty = (
                0.003 * attention.square().sum() + 0.04 * offset.square().sum() + 0.012 * logscale.square().sum()
            )
            loss = F.nll_loss(logp, y, weight=weights) + 0.5 * torch.stack(rank).mean()
            return loss - 0.25 * soft_f1(logp.exp(), target) + penalty

        optimize([attention, logscale, offset], objective, lr=0.08, steps=48)
        p = decode(trials)[0].exp()
        return 0.5 * (p[0] + p[1:].mean(0))


class Views(NamedTuple):
    signal: Tensor
    base: Tensor
    expression: Tensor
    network: Tensor
    local: Tensor
    channels: tuple[Tensor, ...]

    def select(self, rows: Tensor) -> Views:
        return Views(*(v[rows] for v in self[:-1]), tuple(v[rows] for v in self.channels))

    @classmethod
    def concatenate(cls, views: list[Views]) -> Views:
        *features, channels = zip(*views, strict=True)
        combined = [torch.cat(column) for column in features]
        combined[-1] = combined[-1].double()
        return cls(*combined, tuple(torch.cat(v).double() for v in zip(*channels, strict=True)))

    @property
    def retrieved(self) -> Tensor:
        start = self.base.size(1) - 1
        return self.signal[:, start : start + 3].double().mean(1)

    def features(self) -> Tensor:
        def margin(p: Tensor) -> Tensor:
            z = p.double().clamp_min(1e-14).log()
            return z[:, 1:].logsumexp(1) - z[:, 0]

        return torch.stack(
            [margin(self.expression), margin(self.network), self.signal[:, 0].double(), self.retrieved], 1
        )


class SupportMemory(NamedTuple):
    support: Views
    trials: Views
    affinity: Tensor
    inner: Tensor
    train: Tensor
    test: Tensor


class Profiles(NamedTuple):
    x: Tensor
    y: Tensor
    index: Tensor
    prior: Tensor
    correlation: Tensor
    attention: Tensor
    mix: Tensor
    expression_weight: Tensor
    network_weight: Tensor

    def aggregate(self, weights: Tensor) -> Tensor:
        return torch.cat([(block[:, self.index] * weights).sum(-1) for block in self.x.split(64)])

    def neighbours(self) -> tuple[Tensor, Tensor]:
        alpha = torch.lerp(self.prior, self.attention.mean(1), self.mix)
        return self.aggregate(alpha), self.aggregate((self.attention * self.correlation).mean(1))

    def similarities(self, classes: int, mean: Tensor, signed: Tensor) -> Tensor:
        x, n = self.x, len(self.y)
        weights = self.network_weight.mean(1).sqrt()
        residual = x - signed
        residual = residual / residual[:n].square().mean(0).clamp_min(0.04).sqrt()
        product = adjusted_product(x, mean, slice(n))

        i, k = torch.where(self.prior > 0)
        j = self.index[i, k]
        corr = self.correlation[i, :, k].mean(1)
        xi, xj = x[:, i], x[:, j]
        edge = (xi * xj - 0.5 * corr * (xi.square() + xj.square())) * self.prior[i, k].sqrt()

        def match(z: Tensor) -> Tensor:
            return cosine_memory(z, n)

        expr = match(x * self.expression_weight.mean(1))
        graph = match(product * weights)
        magnitude = match(x.abs() * weights)
        views = [match(mean.abs() * weights), magnitude, match(residual.abs() * weights)]
        views += [0.5 * (match(edge) + expr), 0.25 * (2 * expr + graph + expr.square())]
        if classes == 4:
            views += [graph.square(), match(x * signed * weights), match(x.square() * weights)]
            views += [match(x.tanh() * mean.tanh() * weights), magnitude]
        return torch.stack(views)

    def retrieve(self, base: Tensor, mean: Tensor, signed: Tensor) -> Tensor:
        n, classes = len(self.y), base.size(1)
        sim = self.similarities(classes, mean, signed)
        strength = sim.new_tensor([0.25, 0.25, 0.25, 4, 4, 0.25, 4, 4, 4, 4])[: len(sim), None, None]
        inverse = inverse_kernel(sim[:, :n], strength)
        labels = F.one_hot(self.y, classes).float()
        z = (sim[:, n:] @ inverse @ (labels / labels.sum(0))) * strength.clamp_min(1)
        status = z[:3, :, 1:].mean(-1) - z[:3, :, 0]
        direction = 0.5 * (z[3:5, :, -1] - z[3:5, :, 1])
        evidence = [status, direction]
        if classes == 4:
            evidence.append(z[5:, :, 2] - 0.5 * (z[5:, :, 1] + z[5:, :, 3]))
        axes = contrasts(base.cpu()) if classes == 4 else contrasts(base).cpu()
        return torch.cat([axes, torch.cat(evidence, 0).T.cpu()], 1)

    def local_views(
        self, outer: bool, mean: Tensor, signed: Tensor
    ) -> tuple[Tensor, tuple[Tensor, ...], Tensor | None]:
        x, y = self.x, self.y
        fixed = self.aggregate(self.prior)
        residual = x - self.aggregate(self.correlation.mean(1) * self.prior)
        edges = self.attention * self.correlation
        delta = self.aggregate(edges[:, 1:].mean(1) - edges[:, 0])
        test = torch.arange(len(y), len(x))
        channels, local = [], []
        for j, (a, b) in enumerate(comparisons(y, self.expression_weight.size(1) + 1)):
            rows = torch.cat([torch.where(a | b)[0], test])
            labels = b[a | b].long()
            u, v, r = x[rows], mean[rows], signed[rows]
            w, g = self.expression_weight[:, j], self.network_weight[:, j].sqrt()
            if j:
                features = [u.tanh() * w, bounded(r, labels) * g, bounded(u * v, labels) * g, u * v * g]
                pair_labels, pair = labels, [u.abs(), fixed[rows].abs(), residual[rows].abs()]
            else:
                features = [u * w, u.tanh() * w, bounded(u, labels) * w, bounded(r, labels) * g]
                features += [
                    bounded(u - r, labels) * w,
                    bounded(delta, labels) * g,
                    bounded(v, labels) * w,
                    bounded(u - v, labels) * w,
                ]
                subset = torch.cat([torch.where(y <= 1)[0], test])
                pair_labels = y[y <= 1]
                pair = [x[subset]] + [bounded(v[subset], pair_labels, 0.08) for v in (residual, x - fixed)]
            channels.append(readout(features, labels, prototype_from=2 if j else len(features)))
            local.append(readout(pair, pair_labels, prototype_from=0 if j else len(pair)))

        affinity = None
        if outer:
            n = len(y)
            expr = 0.5 * (cosine_memory(x, n) + cosine_memory(x.tanh(), n))
            affinity = torch.stack([expr, cosine_memory((x - fixed).tanh(), n)])
        return torch.stack(local, 1), tuple(channels), affinity


def cosine_memory(values: Tensor, n: int) -> Tensor:
    z = F.normalize(values - values[:n].mean(0), dim=1)
    return z @ z[:n].T


def inverse_kernel(kernel: Tensor, strength: float | Tensor) -> Tensor:
    eye = torch.eye(kernel.size(-1), device=kernel.device, dtype=kernel.dtype)
    system = eye + strength * kernel
    inverse = eye / system.abs().sum(-1).amax(-1)[..., None, None]
    for step in range(7 if isinstance(strength, Tensor) else 6):
        update = inverse + 0.9 * (inverse @ (eye - system @ inverse))
        inverse = torch.where(strength >= 4, update, inverse) if step == 6 else update
    return inverse


def bounded(x: Tensor, labels: Tensor, floor: float = 0.07) -> Tensor:
    support = x[: len(labels)]
    return ((x - support.mean(0)) / support.std(0, unbiased=False).clamp_min(floor)).tanh()


def readout(features: list[Tensor], y: Tensor, prototype_from: int) -> Tensor:
    target = y.float()
    direction = target / target.sum() - (1 - target) / (1 - target).sum()
    scores = []
    for i, feature in enumerate(features):
        support, query = feature[: len(y)], feature[len(y) :]
        center = (support[y == 0].mean(0) + support[y == 1].mean(0)) * 0.5
        support = F.normalize(support - center, dim=1)
        query = F.normalize(query - center, dim=1)
        if i >= prototype_from:
            scores.append(query @ F.normalize(direction @ support, dim=0))
        else:
            inverse = inverse_kernel(support @ support.T, 8.0)
            scores.append(query @ support.T @ inverse @ direction)
    return torch.stack(scores, 1)


def comparisons(y: Tensor, classes: int) -> Iterator[tuple[Tensor, Tensor]]:
    yield y == 0, y > 0
    for i in range(1, classes - 1):
        yield y == i, y == i + 1


def log_prob(p: Tensor) -> Tensor:
    return p.clamp_min(1e-16).log()


def fuse(expression: Tensor, network: Tensor, counts: Tensor) -> Tensor:
    b, e = log_prob(expression.double()), log_prob(network.double())
    offset = log(b.size(1) - 1)

    def status(z: Tensor) -> Tensor:
        return z[:, 1:].logsumexp(1) - z[:, 0] - offset

    patient = (offset + 2.4 * (0.8 * status(b) + 0.2 * status(e))).sigmoid()
    d = 0.5 * (b[:, -1] - b[:, 1])
    logits = [-3 * d, 3 * d]
    if b.size(1) == 4:
        mid_b = b[:, 2] - 0.5 * (b[:, 1] + b[:, 3])
        mid_e = e[:, 2] - 0.5 * (e[:, 1] + e[:, 3])
        logits.insert(1, 1.5 * (mid_e - 0.5 * mid_b) + 0.2)
    risk = torch.stack(logits, 1).softmax(1)
    p = torch.cat([(1 - patient)[:, None], patient[:, None] * risk], 1) * counts.double().sqrt()
    return p / p.sum(1, keepdim=True)


def contrasts(probs: Tensor) -> Tensor:
    p = probs.float().clamp_min(1e-12).log()
    history = p[:, 1:].logsumexp(1) - p[:, 0]
    direction = 0.5 * (p[:, -1] - p[:, 1])
    axes = [history, direction]
    if p.size(1) == 4:
        axes.append(p[:, 2] - 0.5 * (p[:, 1] + p[:, 3]))
    return torch.stack(axes, 1)


def restore(signal: Tensor, classes: int) -> Tensor:
    x = signal.double()
    d = x[:, 1]
    conditional = torch.stack((-d, d) if classes == 3 else (-d, x[:, 2], d), dim=1)
    patient = x[:, :1].sigmoid()
    return torch.cat((1 - patient, patient * conditional.softmax(1)), 1)


def adjust(views: Views, current: Tensor, counts: Tensor, delta: Tensor) -> Tensor:
    differences = F.pad(delta[:, 1:].cumsum(1), (1, 0))
    risk = log_prob(current[:, 1:])
    reference = risk - 0.5 * counts[1:].double().log()
    margin = delta[:, 0] + risk.amax(1) - (risk + differences).amax(1)
    change = margin + (reference + differences).logsumexp(1) - reference.logsumexp(1)

    def shift(p: Tensor, offset: Tensor) -> Tensor:
        z = log_prob(p.double())
        mass = z[:, 1:].logsumexp(1, keepdim=True) - z[:, :1] + change[:, None] / 2.4
        conditional = (z[:, 1:] + offset).log_softmax(1)
        return torch.cat([torch.zeros_like(mass), mass + conditional], 1).softmax(1)

    return fuse(shift(views.expression, differences / 3), shift(views.network, differences * (5 / 6)), counts)


def with_risk_margins(reference: Tensor, differences: Tensor) -> Tensor:
    risk = F.pad(differences.cumsum(1), (1, 0))
    gap = reference[:, :1] - reference[:, 1:].amax(1, keepdim=True)
    return torch.cat([gap, risk - risk.amax(1, keepdim=True)], 1).softmax(1)


class Quality(NamedTuple):
    weak: Tensor
    gap: Tensor
    expression: Tensor
    error: Tensor


class ResidualDecoder(NamedTuple):
    views: Views
    base: Tensor
    y: Tensor
    anchor: Tensor
    affinity: Tensor

    @torch.no_grad()
    def refine(self, decoder: Callable[[Tensor, Tensor], Tensor]) -> Tensor:
        views, base, y, anchor, _ = self
        axes = base.size(1) - 1
        counts = y.bincount(minlength=axes + 1)
        fused = fuse(views.expression, views.network, counts)

        def infer(delta: Tensor) -> Tensor:
            active = delta.abs().sum(1, keepdim=True) > 1e-14
            p = adjust(views, fused, counts, delta)
            features = torch.where(active, contrasts(p), views.signal[:, :axes])
            signal = torch.cat([features, views.signal[:, axes:]], 1)
            return decoder(signal, torch.where(active, p, base))

        nominal, robust, q = self.adjustments()
        initial = infer(nominal)
        shift = _agreement(_alignment(anchor, y), _alignment(initial[: len(y)], y))
        gate = q.weak * (1 + q.gap).clamp(0, 1)

        def blend(trust: Tensor) -> Tensor:
            if not trust.any():
                return log_prob(initial) + shift
            risk = torch.lerp(nominal[:, 1:], robust, trust)
            return log_prob(infer(torch.cat([nominal[:, :1], risk], 1))) + shift

        primary = blend(gate)
        alternate = primary if torch.equal(gate, q.weak) else blend(q.weak)
        score = self.calibrate(primary, alternate, q, gate)
        return self.feedback(self.adjust_status(score, shift))

    def adjustments(self) -> tuple[Tensor, Tensor, Quality]:
        views, base, y, anchor, _ = self
        logits, prior, network = map(log_prob, (base, anchor, views.network))
        nominal, robust, quality = [], [], []
        for i, (a, b) in enumerate(comparisons(y, base.size(1))):
            feature = views.channels[i]
            mean, width = _location(feature, a, b)
            z = ((feature - mean) / width).clamp(-4, 4)
            auc = concordance(feature, a, b)
            margin = logits[:, 1:].amax(1) - logits[:, 0] if i == 0 else logits[:, i + 1] - logits[:, i]
            mu, sd = _location(margin, a, b)
            if i == 0:
                pooled = z @ (auc * 40).softmax(0)
                center, scale = _location(pooled, a, b)
                error = (anchor.argmax(1) == 0).double() - a.double()
                trust = (-error.sum() / error.square().sum().clamp_min(1).sqrt() - 1.65).clamp(0, 1)
                balance = (0.5 + 0.2 * (mu / sd).abs()).clamp(0.5, 0.8)
                offset = center / scale + mu * (balance - 0.6) / (sd * 0.6 + 1e-12)
                nominal.append(trust * sd * 0.6 * (pooled * (1 / scale) - offset) - trust * 0.6 * margin)
                continue

            previous = concordance(prior[:, i + 1] - prior[:, i], a, b)
            graph = concordance(network[:, i + 1] - network[:, i], a, b)
            se = ((a.sum() + b.sum() + 1) / (12 * a.sum() * b.sum())).sqrt()
            support = (torch.maximum(auc[2:].mean(), graph) - 0.5) / se
            q = concordance(z, a, b)
            quality.append(torch.stack([previous, q[2:].mean(), q[:2].mean(), se]))
            for conservative in (False, True):
                weights = (auc * (24 if conservative else 40)).softmax(0)
                pooled = z @ weights
                center, scale = _location(pooled, a, b)
                if conservative:
                    output, ratio = robust, 0.45
                    trust = torch.maximum(((support - 1.65) * 2).clamp(0, 1), weights[2:].sum())
                else:
                    output, ratio = nominal, 0.5
                    gain = (concordance((pooled - center) / scale, a, b) - previous) / se
                    trust = ((support - 1) * 2).clamp(0, 1) * ((gain + 0.4) * 2).clamp(0, 1)
                alpha = ratio * weights[:2].sum()
                offset = center / scale - alpha * mu / (sd + 1e-12)
                output.append(trust * sd * (pooled * (1 / scale) - offset) - trust * alpha * margin)

        baseline, graph, expression, se = torch.stack(quality).unbind(1)
        q = Quality((2.5 - (baseline - 0.5) / se).clamp(0, 1), (graph - expression) / se, expression, se)
        return torch.stack(nominal, 1), torch.stack(robust, 1), q

    def calibrate(self, logits: Tensor, alternate: Tensor, q: Quality, gate: Tensor) -> Tensor:
        base, y = self.base, self.y
        confidence = (0.5 + 0.5 * q.gap).clamp(0, 1)
        diff = torch.lerp(logits[:, 1:].diff(dim=1), alternate[:, 1:].diff(dim=1), confidence)
        decision = self.boundary(with_risk_margins(logits, diff))
        ranking = self.boundary(self.local_contrasts(logits, q))
        error = (y > 0).double() - (decision[: len(y)].argmax(1) > 0).double()
        strength = ((error.sum() + 0.5) / (error.abs().sum() + 1)).clamp(0, 1)
        risk = base[:, 1:].clamp_min(1e-16)
        shift = strength * (gate.mean() * (risk.sum(1).log() - risk.amax(1).log()))

        def shifted(probs: Tensor) -> Tensor:
            score = log_prob(probs)
            score[:, 0] -= shift
            return score.softmax(1).clamp_min(1e-30).log()

        return project(shifted(ranking), shifted(decision)).softmax(1)

    def local_contrasts(self, logits: Tensor, q: Quality) -> Tensor:
        local, y = self.views.local, self.y
        margins = []
        for j, delta in enumerate(logits[:, 1:].diff(dim=1).T):
            a, b = y == j + 1, y == j + 2
            z, scale = _normalize(delta, a, b)
            unit, _ = _normalize(local[:, j + 1], a, b)
            memory, _ = _normalize(unit.mean(1), a, b)
            advantage = (concordance(memory, a, b) - q.expression[j]) / q.error[j]
            gate = q.weak[j] * (0.5 + advantage).clamp(0, 1)
            overlap = F.cosine_similarity(z[: len(y)][a | b], memory[: len(y)][a | b], dim=0).clamp(0, 1)
            margins.append(delta + 0.5 * gate * scale * (memory - overlap * z))
        return with_risk_margins(logits, torch.stack(margins, 1))

    def boundary(self, p: Tensor) -> Tensor:
        local, y = self.views.local, self.y
        a, b = y == 0, y == 1
        logits = log_prob(p)
        previous = logits[:, 1] - logits[:, 0]
        features = _normalize(local[:, 0], a, b)[0].clamp(-4, 4)
        weights = (40 * concordance(features, a, b)).softmax(0)
        score, _ = _normalize(features @ weights, a, b)
        z, sd = _normalize(previous, a, b)
        auc = concordance(previous, a, b)
        gate = ((concordance(score, a, b) - auc) / (1 - auc).clamp_min(0.02) * 4).clamp(0, 1)
        logits[:, 0] -= gate * sd * (score - z) * logits[:, 1:].softmax(1)[:, 0]
        return logits.softmax(1)

    def adjust_status(self, p: Tensor, shift: Tensor) -> Tensor:
        y = self.y
        target = y.bincount(minlength=p.size(1)).double()
        hard = p[: len(y)].argmax(1).bincount(minlength=p.size(1)).double()
        soft = p[: len(y)].sum(0)
        alignment = _agreement(((target + 1) / (hard + 1)).log(), ((target + 1) / (soft + 1)).log())
        logits = p.clamp_min(1e-20).log() + 0.5 * (shift.abs().sum() > 1e-8).double() * alignment
        gap = logits[:, 1:].amax(1) - logits[:, 0]
        train_gap = gap[: len(y)]
        patients = (y > 0).double()
        scale = gap.new_ones(())
        for _ in range(8):
            prob = (scale * train_gap).sigmoid()
            grad = ((prob - patients) * train_gap).mean() + 0.01 * (scale - 1)
            hess = (prob * (1 - prob) * train_gap.square()).mean() + 0.01
            scale = (scale - grad / hess).clamp(0.5, 3)
        logits[:, 0] -= (scale - 1) * gap
        return logits.softmax(1)

    def feedback(self, p: Tensor) -> Tensor:
        y = self.y
        gate, weights = self.attention(p.size(1))
        raw = p.clamp_min(1e-20).log()

        def error(mask: Tensor, positive: Tensor, margin: Tensor) -> Tensor:
            local = weights[:, mask]
            local = local - local.mean(1, keepdim=True)
            local = local / local.norm(dim=1, keepdim=True).clamp_min(0.05)
            label = positive[mask].double()
            residual = label - margin[: len(y)][mask].sigmoid()
            sd = (label.mean() * (1 - label.mean())).sqrt().clamp_min(0.2)
            return local @ residual / sd

        margins = raw[:, 1:].diff(dim=1)
        raw[:, 0] -= gate * error(y >= 0, y > 0, raw[:, 1:].amax(1) - raw[:, 0])
        for j, delta in enumerate(margins.T, 1):
            delta.add_(gate * error((y == j) | (y == j + 1), y == j + 1, delta))
        return with_risk_margins(raw, margins)

    def attention(self, classes: int) -> tuple[Tensor, Tensor]:
        similarity, y = self.affinity, self.y
        n = len(y)
        labels = F.one_hot(y, classes).double()
        sim = similarity.double()
        mask = torch.eye(sim.size(1), n, dtype=torch.bool)
        neighbors = sim[:, :n].mean(0).masked_fill(mask[:n], -torch.inf).topk(max(3, int(n**0.5))).indices
        guess = (labels[neighbors].mean(1) / labels.mean(0)).argmax(1)
        counts = labels.sum(0)
        hits = labels.T @ (guess == y).double()
        quality = ((2 * hits - counts) / counts.sqrt()).min()
        gate = (quality - 1).clamp(0, 1)
        uniform = (~mask).double() / (~mask).sum(1, keepdim=True)
        z = (sim - (sim * uniform).sum(2, keepdim=True)).masked_fill(mask, 0.0)
        z = z / z.square().mean(2, keepdim=True).sqrt().clamp_min(0.01)
        hub = z[:, :n].sum(1, keepdim=True) / (n - 1)
        weights = (z - hub).masked_fill(mask, -torch.inf).softmax(2) - uniform
        return gate, (weights / weights.norm(dim=2, keepdim=True).clamp_min(0.01)).mean(0)


def concordance(x: Tensor, a: Tensor, b: Tensor) -> Tensor:
    observed = x[: len(a)]
    difference = observed[b][:, None] - observed[a][None]
    return ((difference > 0).double() + 0.5 * (difference == 0).double()).mean((0, 1))


def _location(x: Tensor, a: Tensor, b: Tensor, floor: float = 1e-7) -> tuple[Tensor, Tensor]:
    v = x[: len(a)]
    return 0.5 * (v[a].mean(0) + v[b].mean(0)), v[a | b].std(0, unbiased=False).clamp_min(floor)


def _normalize(x: Tensor, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    center, scale = _location(x, a, b, 0.001)
    return (x - center) / scale, scale


def _alignment(p: Tensor, y: Tensor) -> Tensor:
    true = F.one_hot(y, p.size(1)).double()
    called = F.one_hot(p.argmax(1), p.size(1)).double()
    error = true - called
    variance = error.var(0, unbiased=False) * len(y)
    trust = (1 - 2 * variance.clamp_min(1).sqrt() / error.sum(0).abs().clamp_min(1)).clamp_min(0)
    return trust * ((true.sum(0) + 1) / (called.sum(0) + 1)).log()


def _agreement(a: Tensor, b: Tensor) -> Tensor:
    return b.sign() * torch.minimum(b.abs(), a.abs()) * (b.sign() == a.sign())


class RankCalibration:
    def __init__(self, y: Tensor, classes: int) -> None:
        self.y = y
        pairs, weights = [], []
        for i in range(classes):
            positive = torch.where(y == i)[0] * classes + i
            negative = torch.where(y != i)[0] * classes + i
            pairs.append(torch.cartesian_prod(positive, negative))
            count = len(pairs[-1])
            weights.append(torch.full((count,), 1 / (classes * count), dtype=torch.float64))
        self.pos, self.neg = torch.cat(pairs).T.contiguous()
        self.weights = torch.cat(weights)

    def loss(self, logits: Tensor, weight: float) -> Tensor:
        p = logits.softmax(-1).flatten()
        delta = p.index_select(0, self.neg) - p.index_select(0, self.pos)
        ranking = torch.dot(0.5 * ((delta / 0.035).sigmoid() + (delta / 0.10).sigmoid()), self.weights)
        return ranking + weight * F.cross_entropy(logits, self.y)

    def fit(self, x: Tensor, base: Tensor, inner: Tensor) -> tuple[Callable[[Tensor, Tensor], Tensor], Tensor]:
        y = self.y
        classes = base.size(1)
        anchor, raw = torch.empty_like(base), torch.empty_like(base)
        for fold in inner.unique():
            held = inner == fold
            model = train_prototypes(x[~held], y[~held], classes)
            logits = model(x[held])
            raw[held] = logits.double()
            anchor[held] = preserve_status(base[held], logits.softmax(1))

        model = train_prototypes(x, y, classes)
        calibration = self.boundary(anchor, base, raw)

        def decode(signal: Tensor, p: Tensor) -> Tensor:
            logits = model(signal.float())
            revised = preserve_status(p, logits.softmax(1))
            return calibration(revised, p, logits.double()).softmax(1)

        return decode, anchor

    def boundary(self, anchor: Tensor, base: Tensor, raw: Tensor) -> Callable[[Tensor, Tensor, Tensor], Tensor]:
        scale = nn.Parameter(anchor.new_zeros(2))
        mix = nn.Parameter(anchor.new_full((2,), -1.0))

        def axes(p: Tensor, base: Tensor, raw: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            ref = p[:, [0, 1, -1]].clamp_min(1e-30).log()
            prior = base[:, [0, 1, -1]].clamp_min(1e-30).log()
            scores = raw[:, [0, 1, -1]]
            a = torch.stack([ref[:, 0] - ref[:, 1:].amax(1), (ref[:, 2] - ref[:, 1]) / 2], 1)
            b = torch.stack([scores[:, 0] - scores[:, 1:].amax(1), (prior[:, 2] - prior[:, 1]) / 2], 1)
            return ref, a, b

        ref, a, b = axes(anchor, base, raw)
        ratio = a.std(0).clamp_min(0.05) / b.std(0).clamp_min(0.05)
        bias = a.mean(0) - b.mean(0) * ratio

        def calibrate(p: Tensor, ref: Tensor, a: Tensor, b: Tensor) -> Tensor:
            values = torch.lerp(a, b * ratio + bias, mix.sigmoid())
            h, d = (values * (2.4 * (scale / 2.4).tanh()).exp()).unbind(1)
            risk = torch.stack([-d, d], 1)
            logits = torch.cat([h[:, None], risk - risk.amax(1, keepdim=True)], 1)
            return self.allocate(project(logits, ref), p)

        def objective() -> Tensor:
            logits = calibrate(anchor, ref, a, b)
            penalty = 0.002 * scale.square().sum() + 0.00035 * (mix + 1).square().sum()
            return self.loss(logits, 0.025) + penalty

        optimize([scale, mix], objective, lr=0.065, steps=48)
        return lambda p, base, raw: calibrate(p, *axes(p, base, raw))

    @staticmethod
    def allocate(logits: Tensor, anchor: Tensor) -> Tensor:
        if anchor.size(1) == 3:
            return logits
        middle = anchor[:, 2:-1]
        adjusted = logits.softmax(1) * (1 - middle.sum(1, keepdim=True))
        candidate = torch.cat((adjusted[:, :2], middle, adjusted[:, 2:]), 1)
        top = anchor.argmax(1, keepdim=True)
        initial = anchor.gather(1, top) - anchor
        margin = candidate.gather(1, top) - candidate
        safe = torch.where(margin < 0.05 * initial, 0.95 * initial / (initial - margin).clamp_min(1e-14), 1.0)
        alpha = safe.amin(1, keepdim=True).clamp(0, 1)
        return torch.lerp(anchor, candidate, alpha).clamp_min(1e-30).log()

    def levels(self, support: Tensor, trials: Tensor) -> Tensor:
        scale = nn.Parameter(torch.zeros(2, dtype=torch.float64))

        def transform(p: Tensor) -> Tensor:
            factors = (1.5 * (scale / 1.5).tanh()).exp()
            z = p - p[:, 1:].amax(1, keepdim=True)
            return torch.cat([factors[0] * z[:, :1], factors[1] * z[:, 1:]], 1)

        reference = log_prob(support)

        def objective() -> Tensor:
            logits = transform(reference)
            return self.loss(logits, 0.035) + 0.004 * scale.square().sum()

        optimize([scale], objective, lr=0.055, steps=24)
        current, inner = trials[0], trials[1:]
        pooled = 0.5 * (current + inner.mean(0))
        unanimous = (inner.argmax(2) == pooled.argmax(1)).all(0)
        guarded = project(pooled.clamp_min(1e-30).log(), current.clamp_min(1e-30).log()).softmax(1)
        return transform(log_prob(torch.where(unanimous[:, None], pooled, guarded))).softmax(1)


def train_prototypes(x: Tensor, y: Tensor, classes: int) -> Callable[[Tensor], Tensor]:
    groups = (3, 2) if classes == 3 else (3, 2, 5)
    axes = len(groups)
    initial = (
        [[-1.0, -0.2], [0.0, -1.0], [0.0, 1.0]]
        if classes == 3
        else [[-1.0, -0.2, 0.0], [0.0, -1.0, -0.5], [0.5, 0.0, 1.0], [0.0, 1.0, -0.5]]
    )
    origin = torch.tensor(initial)
    offset = nn.Parameter(torch.zeros(axes))
    prototypes = nn.Parameter(torch.zeros_like(origin))
    temperature = nn.Parameter(torch.zeros(1))
    mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
    target = F.one_hot(y, classes).float()
    counts = target.sum(0).log()
    prior = counts - counts.mean()
    weights = (-0.5 * prior).exp()

    def components(features: Tensor) -> tuple[Tensor, Tensor]:
        z = (features - mean) / std
        memory = torch.stack([v.mean(1) for v in z[:, axes:].split(groups, 1)], 1)
        return z[:, :axes], memory

    fused, memory = components(x)
    overlap = (fused * memory).mean(0) / memory.square().mean(0).clamp_min(0.01)

    def residual(fused: Tensor, memory: Tensor) -> Tensor:
        gain = (0.8 + 0.15 * offset.tanh()) * overlap
        return fused - gain * memory

    def project(z: Tensor, center: Tensor, scale: Tensor) -> Tensor:
        profiles = origin + 0.15 * prototypes.tanh()
        return ((z - center) / scale @ profiles.T + 0.5 * prior) * temperature.exp()

    def objective() -> Tensor:
        z = residual(fused, memory)
        logits = project(z, z.mean(0), z.std(0).clamp_min(0.08))
        penalty = 0.04 * offset.square().sum() + 0.05 * prototypes.square().sum()
        return (
            F.cross_entropy(logits, y, weight=weights) - 0.5 * soft_f1((2 * logits).softmax(1), target) + penalty
        )

    optimize([offset, prototypes, temperature], objective, lr=0.025, steps=24, decay=0.1, clip=1.0)
    z = residual(fused, memory)
    center, scale = z.mean(0), z.std(0).clamp_min(0.08)

    def predict(features: Tensor) -> Tensor:
        return project(residual(*components(features)), center, scale)

    return predict


def preserve_status(base: Tensor, revised: Tensor) -> Tensor:
    logits = log_prob(base.double())
    risk = log_prob(revised[:, 1:].double())
    margin = logits[:, 0] - logits[:, 1:].amax(1)
    control = risk.amax(1) + margin
    return torch.cat([control[:, None], risk], dim=1).softmax(1)


def project(scores: Tensor, anchor: Tensor) -> Tensor:
    top = anchor.argmax(1, keepdim=True)
    own = scores.gather(1, top)
    mask = torch.arange(scores.size(1), device=scores.device)[None] == top
    margin = (0.05 * (anchor.gather(1, top) - anchor)).clamp_min(1e-6).masked_fill(mask, 0)
    alternatives = (scores + margin).masked_fill(mask, -torch.inf).sort(1, descending=True).values[:, :-1]
    ranks = torch.arange(2, scores.size(1) + 1, dtype=scores.dtype, device=scores.device)
    threshold = torch.maximum(own, ((alternatives.cumsum(1) + own) / ranks).amax(1, keepdim=True))
    return torch.where(mask, threshold, torch.minimum(scores, threshold - margin))


def soft_f1(p: Tensor, target: Tensor) -> Tensor:
    return (2 * (p * target).sum(0) / (p + target).sum(0)).mean()


@torch.enable_grad()
def optimize(
    parameters: list[Tensor],
    objective: Callable[[], Tensor],
    *,
    lr: float,
    steps: int,
    decay: float = 0.0,
    clip: float | None = None,
) -> None:
    algorithm = torch.optim.AdamW if decay else torch.optim.Adam
    optimizer = algorithm(parameters, lr=lr, weight_decay=decay)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        objective().backward()
        if clip is not None:
            nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)
        optimizer.step()
    for p in parameters:
        p.requires_grad_(False)
