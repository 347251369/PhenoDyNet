from collections import namedtuple
from math import log
import torch
from torch import nn
import torch.nn.functional as F
from .cmcm import adjusted_product


class DMD:
    @staticmethod
    @torch.no_grad()
    def encode(data, expression, network, *, outer):
        counts = data.y.bincount(minlength=expression.size(1))
        base = fuse(expression, network, counts)
        mean, signed = data.neighbours()
        signal = data.retrieve(base, mean, signed)

        if data.x.device.type != 'cpu':
            data = data.cpu()
            mean, signed = data.neighbours()
        local, channels, affinity = data.local_views(outer, mean, signed)
        views = Views(signal, base.cpu(), expression.cpu(), network.cpu(), local, channels)
        return views, affinity

    def predict(self, memory, y):
        support, trials = memory.support, memory.trials
        classes = support.base.size(1)
        n_test = len(memory.test)
        if len(y) != len(memory.train) or y.bincount(minlength=classes).min() == 0:
            raise ValueError('The support set must include all classes and match the training indices.')

        use_retrieval = self.select(memory, y)
        if use_retrieval:
            Xtrain = support.features()
            Xtest = trials.features().reshape(-1, n_test, Xtrain.size(1))
            return self.direct(Xtrain, Xtest, y, classes)
        return self.residual(memory, y, classes)

    @staticmethod
    def select(memory, y):
        logits = log_prob(memory.support.base)
        margin = logits[:, 1:].amax(1) - logits[:, 0]
        scores = torch.stack([margin, memory.support.retrieved], dim=1)
        if not torch.isfinite(scores).all():
            raise ValueError('Validation scores must be finite.')

        auc = []
        for k in memory.inner.unique():
            ids = memory.inner == k
            labels = y[ids]
            auc.append(concordance(scores[ids], labels == 0, labels > 0))
        fusion_auc, retrieval_auc = torch.stack(auc).mean(0)
        return bool(retrieval_auc > fusion_auc)

    @staticmethod
    def direct(x, trials, y, classes):
        model = DirectDecoder(x, y, classes)
        optimize(model.parameters(), model.loss, lr=0.08, steps=48)
        model.eval()
        log_probs, _ = model(trials)
        prob = log_probs.exp()
        return 0.5 * (prob[0] + prob[1:].mean(0))

    @staticmethod
    def residual(memory, y, classes):
        support, trials = memory.support, memory.trials
        base = restore(support.signal, classes)
        calibration = RankCalibration(y, classes)
        anchor = calibration.fit(support.signal, base, memory.inner)

        views = Views.concatenate([support, trials])
        initial = torch.cat([base, trials.base])
        decoder = ResidualDecoder(views, initial, y, anchor, memory.affinity)
        prob = decoder.refine(calibration)

        train_prob = prob[:len(y)]
        test_prob = prob[len(y):].reshape(-1, len(memory.test), classes)
        return calibration.levels(train_prob, test_prob)


SupportMemory = namedtuple('SupportMemory', ['support', 'trials', 'affinity', 'inner', 'train', 'test'])


class Views:
    def __init__(self, signal, base, expression, network, local, channels):
        self.signal = signal
        self.base = base
        self.expression = expression
        self.network = network
        self.local = local
        self.channels = channels

    def select(self, rows):
        channels = tuple(x[rows] for x in self.channels)
        return Views(self.signal[rows], self.base[rows], self.expression[rows],
                     self.network[rows], self.local[rows], channels)

    @staticmethod
    def concatenate(views):
        signal = torch.cat([v.signal for v in views])
        base = torch.cat([v.base for v in views])
        expression = torch.cat([v.expression for v in views])
        network = torch.cat([v.network for v in views])
        local = torch.cat([v.local for v in views]).double()
        channels = []
        for i in range(len(views[0].channels)):
            channels.append(torch.cat([v.channels[i] for v in views]).double())
        return Views(signal, base, expression, network, local, tuple(channels))

    @property
    def retrieved(self):
        start = self.base.size(1) - 1
        return self.signal[:, start:start + 3].double().mean(1)

    def features(self):
        exp = self.expression.double().clamp_min(1e-14).log()
        net = self.network.double().clamp_min(1e-14).log()
        exp_score = exp[:, 1:].logsumexp(1) - exp[:, 0]
        net_score = net[:, 1:].logsumexp(1) - net[:, 0]
        fused = self.signal[:, 0].double()
        return torch.stack([exp_score, net_score, fused, self.retrieved], dim=1)


class Profiles:
    def __init__(self, x, y, index, prior, correlation, attention, mix, expression_weight, network_weight):
        self.x = x
        self.y = y
        self.index = index
        self.prior = prior
        self.correlation = correlation
        self.attention = attention
        self.mix = mix
        self.expression_weight = expression_weight
        self.network_weight = network_weight

    def cpu(self):
        return Profiles(self.x.cpu(), self.y.cpu(), self.index.cpu(), self.prior.cpu(),
                        self.correlation.cpu(), self.attention.cpu(), self.mix.cpu(),
                        self.expression_weight.cpu(), self.network_weight.cpu())

    def aggregate(self, weights):
        values = []
        for x in self.x.split(64):
            values.append((x[:, self.index] * weights).sum(-1))
        return torch.cat(values)

    def neighbours(self):
        weights = torch.lerp(self.prior, self.attention.mean(1), self.mix)
        signed = (self.attention * self.correlation).mean(1)
        return self.aggregate(weights), self.aggregate(signed)

    def retrieve(self, base, mean, signed):
        n, classes = len(self.y), base.size(1)
        similarity = self.similarities(classes, mean, signed)
        strength = similarity.new_tensor([0.25, 0.25, 0.25, 4, 4, 0.25, 4, 4, 4, 4])
        strength = strength[:len(similarity), None, None]
        inverse = inverse_kernel(similarity[:, :n], strength)
        labels = F.one_hot(self.y, classes).float()
        score = similarity[:, n:] @ inverse @ (labels / labels.sum(0))
        score = score * strength.clamp_min(1)

        status = score[:3, :, 1:].mean(-1) - score[:3, :, 0]
        direction = 0.5 * (score[3:5, :, -1] - score[3:5, :, 1])
        evidence = [status, direction]
        if classes == 4:
            middle = score[5:, :, 2] - 0.5 * (score[5:, :, 1] + score[5:, :, 3])
            evidence.append(middle)
            base = base.cpu()

        fused = contrasts(base).cpu()
        retrieved = torch.cat(evidence, dim=0).T.cpu()
        return torch.cat([fused, retrieved], dim=1)

    def similarities(self, classes, mean, signed):
        x, n = self.x, len(self.y)
        weights = self.network_weight.mean(1).sqrt()
        residual = x - signed
        scale = residual[:n].square().mean(0).clamp_min(0.04).sqrt()
        residual = residual / scale
        product = adjusted_product(x, mean, slice(n))

        i, k = torch.where(self.prior > 0)
        j = self.index[i, k]
        corr = self.correlation[i, :, k].mean(1)
        xi, xj = x[:, i], x[:, j]
        edge = xi * xj - 0.5 * corr * (xi.square() + xj.square())
        edge = edge * self.prior[i, k].sqrt()

        expression = cosine_memory(x * self.expression_weight.mean(1), n)
        network = cosine_memory(product * weights, n)
        magnitude = cosine_memory(x.abs() * weights, n)
        views = [
            cosine_memory(mean.abs() * weights, n),
            magnitude,
            cosine_memory(residual.abs() * weights, n),
            0.5 * (cosine_memory(edge, n) + expression),
            0.25 * (2 * expression + network + expression.square())
        ]
        if classes == 4:
            views.extend([
                network.square(),
                cosine_memory(x * signed * weights, n),
                cosine_memory(x.square() * weights, n),
                cosine_memory(x.tanh() * mean.tanh() * weights, n),
                magnitude
            ])
        return torch.stack(views)

    def local_views(self, outer, mean, signed):
        x, y = self.x, self.y
        n = len(y)
        classes = self.expression_weight.size(1) + 1
        fixed = self.aggregate(self.prior)
        residual = x - self.aggregate(self.correlation.mean(1) * self.prior)
        edges = self.attention * self.correlation
        change = self.aggregate(edges[:, 1:].mean(1) - edges[:, 0])
        test = torch.arange(n, len(x))

        channels, local = [], []
        for i, (left, right) in enumerate(comparisons(y, classes)):
            train = left | right
            rows = torch.cat([torch.where(train)[0], test])
            labels = right[train].long()
            u, v, r = x[rows], mean[rows], signed[rows]
            w_exp = self.expression_weight[:, i]
            w_net = self.network_weight[:, i].sqrt()

            if i == 0:
                features = [
                    u * w_exp, u.tanh() * w_exp,
                    bounded(u, labels) * w_exp, bounded(r, labels) * w_net,
                    bounded(u - r, labels) * w_exp, bounded(change, labels) * w_net,
                    bounded(v, labels) * w_exp, bounded(u - v, labels) * w_exp
                ]
                channels.append(readout(features, labels, prototype_from=len(features)))

                subset = torch.cat([torch.where(y <= 1)[0], test])
                pair_y = y[y <= 1]
                pair = [x[subset], bounded(residual[subset], pair_y, 0.08),
                        bounded((x - fixed)[subset], pair_y, 0.08)]
                local.append(readout(pair, pair_y, prototype_from=len(pair)))
            else:
                features = [
                    u.tanh() * w_exp, bounded(r, labels) * w_net,
                    bounded(u * v, labels) * w_net, u * v * w_net
                ]
                channels.append(readout(features, labels, prototype_from=2))
                pair = [u.abs(), fixed[rows].abs(), residual[rows].abs()]
                local.append(readout(pair, labels, prototype_from=0))

        affinity = None
        if outer:
            expression = 0.5 * (cosine_memory(x, n) + cosine_memory(x.tanh(), n))
            network = cosine_memory((x - fixed).tanh(), n)
            affinity = torch.stack([expression, network])
        return torch.stack(local, dim=1), tuple(channels), affinity


def cosine_memory(values, n):
    z = F.normalize(values - values[:n].mean(0), dim=1)
    return torch.matmul(z, z[:n].T)


def inverse_kernel(kernel, strength):
    eye = torch.eye(kernel.size(-1), device=kernel.device, dtype=kernel.dtype)
    matrix = eye + strength * kernel
    inverse = eye / matrix.abs().sum(-1).amax(-1)[..., None, None]
    for _ in range(6):
        inverse = inverse + 0.9 * (inverse @ (eye - matrix @ inverse))
    if torch.is_tensor(strength):
        update = inverse + 0.9 * (inverse @ (eye - matrix @ inverse))
        inverse = torch.where(strength >= 4, update, inverse)
    return inverse


def bounded(x, labels, floor=0.07):
    train = x[:len(labels)]
    std = train.std(0, unbiased=False).clamp_min(floor)
    return ((x - train.mean(0)) / std).tanh()


def readout(features, y, prototype_from):
    target = y.float()
    direction = target / target.sum() - (1 - target) / (1 - target).sum()
    scores = []
    for i, x in enumerate(features):
        Xtrain, Xtest = x[:len(y)], x[len(y):]
        center = 0.5 * (Xtrain[y == 0].mean(0) + Xtrain[y == 1].mean(0))
        Xtrain = F.normalize(Xtrain - center, dim=1)
        Xtest = F.normalize(Xtest - center, dim=1)
        if i < prototype_from:
            inverse = inverse_kernel(Xtrain @ Xtrain.T, 8.0)
            score = Xtest @ Xtrain.T @ inverse @ direction
        else:
            prototype = F.normalize(direction @ Xtrain, dim=0)
            score = Xtest @ prototype
        scores.append(score)
    return torch.stack(scores, dim=1)


def comparisons(y, classes):
    pairs = [(y == 0, y > 0)]
    for i in range(1, classes - 1):
        pairs.append((y == i, y == i + 1))
    return pairs


def log_prob(p):
    return p.clamp_min(1e-16).log()


def fuse(expression, network, counts):
    exp = log_prob(expression.double())
    net = log_prob(network.double())
    offset = log(exp.size(1) - 1)
    exp_score = exp[:, 1:].logsumexp(1) - exp[:, 0] - offset
    net_score = net[:, 1:].logsumexp(1) - net[:, 0] - offset
    patient = (offset + 2.4 * (0.8 * exp_score + 0.2 * net_score)).sigmoid()

    diff = 0.5 * (exp[:, -1] - exp[:, 1])
    risk = [-3 * diff, 3 * diff]
    if exp.size(1) == 4:
        mid_exp = exp[:, 2] - 0.5 * (exp[:, 1] + exp[:, 3])
        mid_net = net[:, 2] - 0.5 * (net[:, 1] + net[:, 3])
        risk.insert(1, 1.5 * (mid_net - 0.5 * mid_exp) + 0.2)
    risk = torch.stack(risk, dim=1).softmax(1)
    prob = torch.cat([(1 - patient)[:, None], patient[:, None] * risk], dim=1)
    prob = prob * counts.double().sqrt()
    return prob / prob.sum(1, keepdim=True)


def contrasts(probs):
    p = probs.float().clamp_min(1e-12).log()
    status = p[:, 1:].logsumexp(1) - p[:, 0]
    direction = 0.5 * (p[:, -1] - p[:, 1])
    scores = [status, direction]
    if p.size(1) == 4:
        scores.append(p[:, 2] - 0.5 * (p[:, 1] + p[:, 3]))
    return torch.stack(scores, dim=1)


def restore(signal, classes):
    x = signal.double()
    patient = x[:, :1].sigmoid()
    diff = x[:, 1]
    if classes == 3:
        risk = torch.stack([-diff, diff], dim=1)
    else:
        risk = torch.stack([-diff, x[:, 2], diff], dim=1)
    return torch.cat([1 - patient, patient * risk.softmax(1)], dim=1)


class DirectDecoder(nn.Module):
    def __init__(self, x, y, classes):
        super(DirectDecoder, self).__init__()
        self.x, self.y = x, y
        self.pairs = comparisons(y, classes)
        self.target = F.one_hot(y, classes).double()
        self.weights = self.target.sum(0).reciprocal()

        centers, scales = [], []
        for left, right in self.pairs:
            centers.append(0.5 * (x[left].mean(0) + x[right].mean(0)))
            scales.append(x[left | right].std(0))
        self.center = torch.stack(centers)
        self.scale = torch.stack(scales).clamp_min(1e-6)
        self.attention = nn.Parameter(x.new_zeros(x.size(1)))
        self.logscale = nn.Parameter(x.new_zeros(classes - 1))
        self.offset = nn.Parameter(x.new_zeros(classes - 1))

    def forward(self, x):
        z = ((x.unsqueeze(-2) - self.center) / self.scale).clamp(-3, 3)
        weights = (2 * self.attention).softmax(-1)
        status = (z[..., 0, :] * weights).sum(-1, keepdim=True)
        scores = torch.cat([status, z[..., 1:, -1]], dim=-1)
        margins = scores * (1.2 * self.logscale.tanh()).exp() + self.offset

        status = margins[..., :1]
        logits = F.pad(margins[..., 1:].cumsum(-1), (1, 0))
        risk = (logits - logits.mean(-1, keepdim=True)).log_softmax(-1)
        control = F.logsigmoid(-status)
        patient = F.logsigmoid(status) + risk
        return torch.cat([control, patient], dim=-1), margins

    def loss(self):
        log_probs, margins = self(self.x)
        rank = []
        for i, (left, right) in enumerate(self.pairs):
            diff = margins[left, i] - margins[right, i, None]
            rank.append(F.softplus(diff).mean())

        loss_class = F.nll_loss(log_probs, self.y, weight=self.weights)
        loss_rank = torch.stack(rank).mean()
        f1 = soft_f1(log_probs.exp(), self.target)
        penalty = 0.003 * self.attention.square().sum() + 0.04 * self.offset.square().sum()
        penalty = penalty + 0.012 * self.logscale.square().sum()
        return loss_class + 0.5 * loss_rank - 0.25 * f1 + penalty


class PrototypeDecoder(nn.Module):
    def __init__(self, x, y, classes):
        super(PrototypeDecoder, self).__init__()
        if classes == 3:
            self.groups = (3, 2)
            initial = [[-1.0, -0.2], [0.0, -1.0], [0.0, 1.0]]
        else:
            self.groups = (3, 2, 5)
            initial = [[-1.0, -0.2, 0.0], [0.0, -1.0, -0.5],
                       [0.5, 0.0, 1.0], [0.0, 1.0, -0.5]]

        self.origin = torch.tensor(initial)
        self.offset = nn.Parameter(torch.zeros(len(self.groups)))
        self.prototypes = nn.Parameter(torch.zeros_like(self.origin))
        self.temperature = nn.Parameter(torch.zeros(1))

        self.y = y
        self.target = F.one_hot(y, classes).float()
        counts = self.target.sum(0).log()
        self.prior = counts - counts.mean()
        self.weights = (-0.5 * self.prior).exp()

        self.mean = x.mean(0)
        self.std = x.std(0).clamp_min(1e-6)
        self.fused, self.memory = self.components(x)
        shared = (self.fused * self.memory).mean(0)
        self.overlap = shared / self.memory.square().mean(0).clamp_min(0.01)

    def components(self, x):
        z = (x - self.mean) / self.std
        n = len(self.groups)
        fused = z[:, :n]
        views = z[:, n:].split(self.groups, dim=1)
        memory = torch.stack([view.mean(1) for view in views], dim=1)
        return fused, memory

    def residual(self, fused, memory):
        weight = (0.8 + 0.15 * self.offset.tanh()) * self.overlap
        return fused - weight * memory

    def match(self, residual, train_residual):
        center = train_residual.mean(0)
        scale = train_residual.std(0).clamp_min(0.08)
        z = (residual - center) / scale
        prototypes = self.origin + 0.15 * self.prototypes.tanh()
        scores = torch.matmul(z, prototypes.T) + 0.5 * self.prior
        return scores * self.temperature.exp()

    def loss(self):
        residual = self.residual(self.fused, self.memory)
        logits = self.match(residual, residual)
        loss_class = F.cross_entropy(logits, self.y, weight=self.weights)
        f1 = soft_f1((2 * logits).softmax(1), self.target)
        penalty = 0.04 * self.offset.square().sum() + 0.05 * self.prototypes.square().sum()
        return loss_class - 0.5 * f1 + penalty

    def forward(self, x):
        fused, memory = self.components(x)
        residual = self.residual(fused, memory)
        train_residual = self.residual(self.fused, self.memory)
        return self.match(residual, train_residual)


def train_prototypes(x, y, classes):
    model = PrototypeDecoder(x, y, classes)
    optimize(model.parameters(), model.loss, lr=0.025, steps=24, decay=0.1, clip=1.0)
    return model.eval()


def soft_f1(p, target):
    return (2 * (p * target).sum(0) / (p + target).sum(0)).mean()


@torch.enable_grad()
def optimize(parameters, objective, lr, steps, decay=0.0, clip=None):
    params = list(parameters)
    if decay:
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=decay)
    else:
        optimizer = torch.optim.Adam(params, lr=lr)

    for _ in range(steps):
        loss = objective()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if clip is not None:
            nn.utils.clip_grad_norm_(params, clip, error_if_nonfinite=True)
        optimizer.step()
    for p in params:
        p.requires_grad_(False)


class RankCalibration:
    def __init__(self, y, classes):
        self.y = y
        pairs, weights = [], []
        for i in range(classes):
            pos = torch.where(y == i)[0] * classes + i
            neg = torch.where(y != i)[0] * classes + i
            pair = torch.cartesian_prod(pos, neg)
            pairs.append(pair)
            weight = 1 / (classes * len(pair))
            weights.append(torch.full((len(pair),), weight, dtype=torch.float64))
        self.pos, self.neg = torch.cat(pairs).T.contiguous()
        self.weights = torch.cat(weights)

    def loss(self, logits, weight):
        prob = logits.softmax(-1).flatten()
        diff = prob.index_select(0, self.neg) - prob.index_select(0, self.pos)
        rank = 0.5 * ((diff / 0.035).sigmoid() + (diff / 0.10).sigmoid())
        return torch.dot(rank, self.weights) + weight * F.cross_entropy(logits, self.y)

    def fit(self, x, base, inner):
        classes = base.size(1)
        anchor = torch.empty_like(base)
        raw = torch.empty_like(base)
        for k in inner.unique():
            test = inner == k
            model = train_prototypes(x[~test], self.y[~test], classes)
            logits = model(x[test])
            raw[test] = logits.double()
            anchor[test] = preserve_status(base[test], logits.softmax(1))

        self.model = train_prototypes(x, self.y, classes)
        self.scale = nn.Parameter(anchor.new_zeros(2))
        self.mix = nn.Parameter(anchor.new_full((2,), -1.0))
        ref, current, candidate = self.axes(anchor, base, raw)
        self.ratio = current.std(0).clamp_min(0.05) / candidate.std(0).clamp_min(0.05)
        self.bias = current.mean(0) - candidate.mean(0) * self.ratio

        def boundary_loss():
            logits = self.calibrate(anchor, ref, current, candidate)
            penalty = 0.002 * self.scale.square().sum() + 0.00035 * (self.mix + 1).square().sum()
            return self.loss(logits, 0.025) + penalty

        optimize([self.scale, self.mix], boundary_loss, lr=0.065, steps=48)
        return anchor

    def predict(self, signal, base):
        logits = self.model(signal.float())
        prob = preserve_status(base, logits.softmax(1))
        ref, current, candidate = self.axes(prob, base, logits.double())
        return self.calibrate(prob, ref, current, candidate).softmax(1)

    @staticmethod
    def axes(prob, base, raw):
        ref = prob[:, [0, 1, -1]].clamp_min(1e-30).log()
        initial = base[:, [0, 1, -1]].clamp_min(1e-30).log()
        scores = raw[:, [0, 1, -1]]
        status = ref[:, 0] - ref[:, 1:].amax(1)
        direction = (ref[:, 2] - ref[:, 1]) / 2
        current = torch.stack([status, direction], dim=1)

        status = scores[:, 0] - scores[:, 1:].amax(1)
        direction = (initial[:, 2] - initial[:, 1]) / 2
        candidate = torch.stack([status, direction], dim=1)
        return ref, current, candidate

    def calibrate(self, prob, ref, current, candidate):
        candidate = candidate * self.ratio + self.bias
        scores = torch.lerp(current, candidate, self.mix.sigmoid())
        factor = (2.4 * (self.scale / 2.4).tanh()).exp()
        status, diff = (scores * factor).unbind(1)
        risk = torch.stack([-diff, diff], dim=1)
        logits = torch.cat([status[:, None], risk - risk.amax(1, keepdim=True)], dim=1)
        return self.allocate(project(logits, ref), prob)

    @staticmethod
    def allocate(logits, anchor):
        if anchor.size(1) == 3:
            return logits
        middle = anchor[:, 2:-1]
        other = logits.softmax(1) * (1 - middle.sum(1, keepdim=True))
        candidate = torch.cat([other[:, :2], middle, other[:, 2:]], dim=1)

        top = anchor.argmax(1, keepdim=True)
        initial = anchor.gather(1, top) - anchor
        margin = candidate.gather(1, top) - candidate
        ratio = 0.95 * initial / (initial - margin).clamp_min(1e-14)
        safe = torch.where(margin < 0.05 * initial, ratio, 1.0)
        weight = safe.amin(1, keepdim=True).clamp(0, 1)
        return torch.lerp(anchor, candidate, weight).clamp_min(1e-30).log()

    def levels(self, support, trials):
        scale = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        reference = log_prob(support)

        def transform(logits):
            factor = (1.5 * (scale / 1.5).tanh()).exp()
            z = logits - logits[:, 1:].amax(1, keepdim=True)
            return torch.cat([factor[0] * z[:, :1], factor[1] * z[:, 1:]], dim=1)

        def level_loss():
            return self.loss(transform(reference), 0.035) + 0.004 * scale.square().sum()

        optimize([scale], level_loss, lr=0.055, steps=24)
        outer, inner = trials[0], trials[1:]
        average = 0.5 * (outer + inner.mean(0))
        agree = (inner.argmax(2) == average.argmax(1)).all(0)
        adjusted = project(average.clamp_min(1e-30).log(), outer.clamp_min(1e-30).log())
        prob = torch.where(agree[:, None], average, adjusted.softmax(1))
        return transform(log_prob(prob)).softmax(1)


def preserve_status(base, revised):
    initial = log_prob(base.double())
    risk = log_prob(revised[:, 1:].double())
    margin = initial[:, 0] - initial[:, 1:].amax(1)
    control = risk.amax(1) + margin
    return torch.cat([control[:, None], risk], dim=1).softmax(1)


def project(scores, anchor):
    top = anchor.argmax(1, keepdim=True)
    mask = torch.arange(scores.size(1), device=scores.device)[None] == top
    gap = anchor.gather(1, top) - anchor
    margin = (0.05 * gap).clamp_min(1e-6).masked_fill(mask, 0)

    best = scores.gather(1, top)
    other = (scores + margin).masked_fill(mask, -torch.inf)
    other = other.sort(1, descending=True).values[:, :-1]
    ranks = torch.arange(2, scores.size(1) + 1, dtype=scores.dtype, device=scores.device)
    average = (other.cumsum(1) + best) / ranks
    threshold = torch.maximum(best, average.amax(1, keepdim=True))
    return torch.where(mask, threshold, torch.minimum(scores, threshold - margin))


Quality = namedtuple('Quality', ['weak', 'auc_gap', 'expression_auc', 'std_error'])


class ResidualDecoder:
    def __init__(self, views, base, y, anchor, affinity):
        self.views = views
        self.base = base
        self.y = y
        self.anchor = anchor
        self.affinity = affinity
        self.counts = y.bincount(minlength=base.size(1))

    @torch.no_grad()
    def refine(self, calibration):
        self.calibration = calibration
        self.fused = fuse(self.views.expression, self.views.network, self.counts)
        change, conservative, quality = self.adjustments()
        initial = self.predict(change)

        before = class_shift(self.anchor, self.y)
        after = class_shift(initial[:len(self.y)], self.y)
        shift = common_shift(before, after)
        gate = quality.weak * (1 + quality.auc_gap).clamp(0, 1)

        primary = self.blend(change, conservative, gate, initial) + shift
        alternate = primary
        if not torch.equal(gate, quality.weak):
            alternate = self.blend(change, conservative, quality.weak, initial) + shift

        prob = self.calibrate(primary, alternate, quality, gate)
        prob = self.adjust_status(prob, shift)
        return self.feedback(prob)

    def predict(self, change):
        n = self.base.size(1) - 1
        active = change.abs().sum(1, keepdim=True) > 1e-14
        prob = adjust(self.views, self.fused, self.counts, change)
        scores = torch.where(active, contrasts(prob), self.views.signal[:, :n])
        signal = torch.cat([scores, self.views.signal[:, n:]], dim=1)
        base = torch.where(active, prob, self.base)
        return self.calibration.predict(signal, base)

    def blend(self, change, conservative, gate, initial):
        if not gate.any():
            return log_prob(initial)
        risk = torch.lerp(change[:, 1:], conservative, gate)
        scores = torch.cat([change[:, :1], risk], dim=1)
        return log_prob(self.predict(scores))

    def adjustments(self):
        y = self.y
        logits = log_prob(self.base)
        anchor = log_prob(self.anchor)
        network = log_prob(self.views.network)
        changes, conservative, quality = [], [], []

        for i, (left, right) in enumerate(comparisons(y, self.base.size(1))):
            x = self.views.channels[i]
            mean, std = group_stats(x, left, right)
            z = ((x - mean) / std).clamp(-4, 4)
            auc = concordance(x, left, right)

            if i == 0:
                margin = logits[:, 1:].amax(1) - logits[:, 0]
                pooled = z @ (auc * 40).softmax(0)
                changes.append(self.status_change(margin, pooled, left, right))
                continue

            margin = logits[:, i + 1] - logits[:, i]
            previous = concordance(anchor[:, i + 1] - anchor[:, i], left, right)
            graph = concordance(network[:, i + 1] - network[:, i], left, right)
            n1, n2 = left.sum(), right.sum()
            se = ((n1 + n2 + 1) / (12 * n1 * n2)).sqrt()
            support = (torch.maximum(auc[2:].mean(), graph) - 0.5) / se
            local_auc = concordance(z, left, right)
            quality.append(torch.stack([previous, local_auc[2:].mean(), local_auc[:2].mean(), se]))

            mean, std = group_stats(margin, left, right)
            for cautious in (False, True):
                scale = 24 if cautious else 40
                weights = (auc * scale).softmax(0)
                pooled = z @ weights
                center, spread = group_stats(pooled, left, right)
                if cautious:
                    output = conservative
                    gate = torch.maximum(((support - 1.65) * 2).clamp(0, 1), weights[2:].sum())
                    alpha = 0.45 * weights[:2].sum()
                else:
                    output = changes
                    score = (pooled - center) / spread
                    gain = (concordance(score, left, right) - previous) / se
                    gate = ((support - 1) * 2).clamp(0, 1) * ((gain + 0.4) * 2).clamp(0, 1)
                    alpha = 0.5 * weights[:2].sum()

                offset = center / spread - alpha * mean / (std + 1e-12)
                change = gate * std * (pooled * (1 / spread) - offset) - gate * alpha * margin
                output.append(change)

        baseline, graph, expression, se = torch.stack(quality).unbind(1)
        weak = (2.5 - (baseline - 0.5) / se).clamp(0, 1)
        gap = (graph - expression) / se
        return torch.stack(changes, 1), torch.stack(conservative, 1), Quality(weak, gap, expression, se)

    def status_change(self, margin, pooled, control, patient):
        mean, std = group_stats(margin, control, patient)
        center, spread = group_stats(pooled, control, patient)
        error = (self.anchor.argmax(1) == 0).double() - control.double()
        count = error.square().sum().clamp_min(1)
        gate = (-error.sum() / count.sqrt() - 1.65).clamp(0, 1)
        balance = (0.5 + 0.2 * (mean / std).abs()).clamp(0.5, 0.8)
        offset = center / spread + mean * (balance - 0.6) / (std * 0.6 + 1e-12)
        return gate * std * 0.6 * (pooled * (1 / spread) - offset) - gate * 0.6 * margin

    def calibrate(self, logits, alternate, quality, gate):
        confidence = (0.5 + 0.5 * quality.auc_gap).clamp(0, 1)
        primary_diff = logits[:, 1:].diff(dim=1)
        alternate_diff = alternate[:, 1:].diff(dim=1)
        diff = torch.lerp(primary_diff, alternate_diff, confidence)
        decision = self.boundary(with_risk_margins(logits, diff))
        ranking = self.boundary(self.local_contrasts(logits, quality))

        y = self.y
        error = (y > 0).double() - (decision[:len(y)].argmax(1) > 0).double()
        strength = ((error.sum() + 0.5) / (error.abs().sum() + 1)).clamp(0, 1)
        risk = self.base[:, 1:].clamp_min(1e-16)
        shift = strength * (gate.mean() * (risk.sum(1).log() - risk.amax(1).log()))
        ranking = shift_control(ranking, shift)
        decision = shift_control(decision, shift)
        return project(ranking, decision).softmax(1)

    def local_contrasts(self, logits, quality):
        local, y = self.views.local, self.y
        margins = []
        for i, diff in enumerate(logits[:, 1:].diff(dim=1).T):
            left, right = y == i + 1, y == i + 2
            z, scale = standardize(diff, left, right)
            features, _ = standardize(local[:, i + 1], left, right)
            score, _ = standardize(features.mean(1), left, right)

            auc = concordance(score, left, right)
            gain = (auc - quality.expression_auc[i]) / quality.std_error[i]
            gate = quality.weak[i] * (0.5 + gain).clamp(0, 1)
            rows = left | right
            overlap = F.cosine_similarity(z[:len(y)][rows], score[:len(y)][rows], dim=0)
            residual = score - overlap.clamp(0, 1) * z
            margins.append(diff + 0.5 * gate * scale * residual)
        return with_risk_margins(logits, torch.stack(margins, dim=1))

    def boundary(self, p):
        control, first = self.y == 0, self.y == 1
        logits = log_prob(p)
        margin = logits[:, 1] - logits[:, 0]
        features, _ = standardize(self.views.local[:, 0], control, first)
        features = features.clamp(-4, 4)
        weights = (40 * concordance(features, control, first)).softmax(0)
        score, _ = standardize(features @ weights, control, first)
        z, std = standardize(margin, control, first)
        auc = concordance(margin, control, first)
        gain = concordance(score, control, first) - auc
        gate = (gain / (1 - auc).clamp_min(0.02) * 4).clamp(0, 1)
        logits[:, 0] -= gate * std * (score - z) * logits[:, 1:].softmax(1)[:, 0]
        return logits.softmax(1)

    def adjust_status(self, p, shift):
        y = self.y
        target = self.counts.double()
        hard = p[:len(y)].argmax(1).bincount(minlength=p.size(1)).double()
        soft = p[:len(y)].sum(0)
        hard_shift = ((target + 1) / (hard + 1)).log()
        soft_shift = ((target + 1) / (soft + 1)).log()
        alignment = common_shift(hard_shift, soft_shift)

        logits = p.clamp_min(1e-20).log()
        if shift.abs().sum() > 1e-8:
            logits = logits + 0.5 * alignment
        gap = logits[:, 1:].amax(1) - logits[:, 0]
        train_gap = gap[:len(y)]
        patients = (y > 0).double()
        scale = gap.new_ones(())
        for _ in range(8):
            prob = (scale * train_gap).sigmoid()
            grad = ((prob - patients) * train_gap).mean() + 0.01 * (scale - 1)
            hess = (prob * (1 - prob) * train_gap.square()).mean() + 0.01
            scale = (scale - grad / hess).clamp(0.5, 3)
        logits[:, 0] -= (scale - 1) * gap
        return logits.softmax(1)

    def feedback(self, p):
        y = self.y
        gate, weights = self.attention(p.size(1))
        logits = p.clamp_min(1e-20).log()
        status = logits[:, 1:].amax(1) - logits[:, 0]
        logits[:, 0] -= gate * neighbour_error(weights, y >= 0, y > 0, status)

        margins = logits[:, 1:].diff(dim=1)
        for i, diff in enumerate(margins.T, 1):
            use = (y == i) | (y == i + 1)
            diff.add_(gate * neighbour_error(weights, use, y == i + 1, diff))
        return with_risk_margins(logits, margins)

    def attention(self, classes):
        y = self.y
        n = len(y)
        labels = F.one_hot(y, classes).double()
        similarity = self.affinity.double()
        mask = torch.eye(similarity.size(1), n, dtype=torch.bool)

        k = max(3, int(n ** 0.5))
        train_sim = similarity[:, :n].mean(0).masked_fill(mask[:n], -torch.inf)
        neighbours = train_sim.topk(k).indices
        prediction = (labels[neighbours].mean(1) / labels.mean(0)).argmax(1)
        counts = labels.sum(0)
        hits = labels.T @ (prediction == y).double()
        quality = ((2 * hits - counts) / counts.sqrt()).min()
        gate = (quality - 1).clamp(0, 1)

        uniform = (~mask).double() / (~mask).sum(1, keepdim=True)
        mean = (similarity * uniform).sum(2, keepdim=True)
        z = (similarity - mean).masked_fill(mask, 0.0)
        z = z / z.square().mean(2, keepdim=True).sqrt().clamp_min(0.01)
        center = z[:, :n].sum(1, keepdim=True) / (n - 1)
        weights = (z - center).masked_fill(mask, -torch.inf).softmax(2) - uniform
        weights = weights / weights.norm(dim=2, keepdim=True).clamp_min(0.01)
        return gate, weights.mean(0)


def neighbour_error(weights, mask, positive, margin):
    local = weights[:, mask]
    local = local - local.mean(1, keepdim=True)
    local = local / local.norm(dim=1, keepdim=True).clamp_min(0.05)
    label = positive[mask].double()
    residual = label - margin[:len(mask)][mask].sigmoid()
    std = (label.mean() * (1 - label.mean())).sqrt().clamp_min(0.2)
    return local @ residual / std


def adjust(views, current, counts, delta):
    diff = F.pad(delta[:, 1:].cumsum(1), (1, 0))
    risk = log_prob(current[:, 1:])
    reference = risk - 0.5 * counts[1:].double().log()
    margin = delta[:, 0] + risk.amax(1) - (risk + diff).amax(1)
    change = margin + (reference + diff).logsumexp(1) - reference.logsumexp(1)
    expression = shift_branch(views.expression, diff / 3, change)
    network = shift_branch(views.network, diff * (5 / 6), change)
    return fuse(expression, network, counts)


def shift_branch(prob, offset, change):
    logits = log_prob(prob.double())
    score = logits[:, 1:].logsumexp(1, keepdim=True) - logits[:, :1] + change[:, None] / 2.4
    risk = (logits[:, 1:] + offset).log_softmax(1)
    return torch.cat([torch.zeros_like(score), score + risk], dim=1).softmax(1)


def shift_control(prob, shift):
    logits = log_prob(prob)
    logits[:, 0] -= shift
    return logits.softmax(1).clamp_min(1e-30).log()


def with_risk_margins(reference, differences):
    risk = F.pad(differences.cumsum(1), (1, 0))
    gap = reference[:, :1] - reference[:, 1:].amax(1, keepdim=True)
    return torch.cat([gap, risk - risk.amax(1, keepdim=True)], dim=1).softmax(1)


def concordance(x, left, right):
    train = x[:len(left)]
    diff = train[right][:, None] - train[left][None]
    wins = (diff > 0).double() + 0.5 * (diff == 0).double()
    return wins.mean((0, 1))


def group_stats(x, left, right, floor=1e-7):
    train = x[:len(left)]
    mean = 0.5 * (train[left].mean(0) + train[right].mean(0))
    std = train[left | right].std(0, unbiased=False).clamp_min(floor)
    return mean, std


def standardize(x, left, right):
    mean, std = group_stats(x, left, right, 0.001)
    return (x - mean) / std, std


def class_shift(p, y):
    target = F.one_hot(y, p.size(1)).double()
    predicted = F.one_hot(p.argmax(1), p.size(1)).double()
    error = target - predicted
    variance = error.var(0, unbiased=False) * len(y)
    noise = 2 * variance.clamp_min(1).sqrt()
    weight = (1 - noise / error.sum(0).abs().clamp_min(1)).clamp_min(0)
    return weight * ((target.sum(0) + 1) / (predicted.sum(0) + 1)).log()


def common_shift(a, b):
    return b.sign() * torch.minimum(b.abs(), a.abs()) * (b.sign() == a.sign())
