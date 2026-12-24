from dataclasses import dataclass
import torch
import torch.nn.functional as F
from models.cmcm import CMCM


@dataclass(frozen=True)
class Config:
    repeats: int = 5
    split_seed: int = 48100
    steps: int = 48
    learning_rate: float = 0.004
    weight_decay: float = 0.05
    gene_loss: float = 0.15
    contrastive_loss: float = 0.05
    pair_loss: float = 0.30
    ensemble_size: int = 3

    def __post_init__(self):
        if min(self.repeats, self.steps, self.ensemble_size) < 1:
            raise ValueError('Repeats, training steps and ensemble size must be positive.')

    def seeds(self, repeat, holdout):
        start = 200003 + 1000 * repeat
        if len(holdout) == 1:
            seed = start + 10 * holdout[0]
            return range(seed, seed + self.ensemble_size)

        first, second = holdout
        seed = start + 1000000 + 100 * first + 10 * second
        return range(seed, seed + 1)


def fit_branches(fold, seeds, config):
    expression, network = [], []
    for seed in seeds:
        model = fit_branch(fold, seed, network=False, config=config)
        expression.append(model)
    for seed in seeds:
        model = fit_branch(fold, seed, network=True, config=config)
        network.append(model)
    return expression, network


def fit_branch(fold, seed, network, config):
    Xtrain, Ytrain = fold.x, fold.y
    torch.manual_seed(seed)
    model = CMCM(fold.classes, network).to(Xtrain.device)
    params = model.optimization_parameters()
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate,
                                  weight_decay=config.weight_decay, fused=Xtrain.is_cuda)

    positive = torch.where(fold.positive == 1)[0]
    unlabelled = torch.where(fold.positive == 0)[0]
    split = len(positive) // 2
    groups = [torch.where(Ytrain == i)[0] for i in range(fold.classes)]
    support_size = [len(group) - query_count(group) for group in groups]
    top = min(3, min(support_size))
    if top < 1:
        raise ValueError('Each class needs at least three training samples.')

    model.train()
    for epoch in range(config.steps):
        order = positive[torch.randperm(len(positive), device=Xtrain.device)]
        anchors = Xtrain.new_zeros(len(fold.genetic))
        anchors[order[:split]] = 1
        support, query = sample_episode(groups)
        Yquery = Ytrain[query]

        out = model(fold, support, Xtrain[query], anchors)
        weights = 1 / Yquery.bincount(minlength=fold.classes).float()
        loss_class = F.nll_loss(out.log_probs, Yquery, weight=weights)
        loss_con = contrastive(out.representation, Ytrain)
        loss_gene = gene_loss(out.genes, order[split:], unlabelled)
        loss = loss_class + config.contrastive_loss * loss_con + config.gene_loss * loss_gene
        if not network:
            loss_pair = hard_pairs(out.similarity, Ytrain[support], Yquery, top)
            loss = loss + config.pair_loss * loss_pair

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
        optimizer.step()
        if epoch == config.steps * 3 // 4:
            optimizer.param_groups[0]['lr'] = config.learning_rate / 4
    return model.eval()


def query_count(group):
    return max(2, len(group) // 3)


def sample_episode(groups):
    support, query = [], []
    for group in groups:
        order = torch.randperm(len(group), device=group.device)
        ids = group[order]
        n = query_count(group)
        query.append(ids[:n])
        support.append(ids[n:])
    return torch.cat(support), torch.cat(query)


def contrastive(z, y, positive_only=False):
    z = F.normalize(z, dim=1)
    similarity = torch.matmul(z, z.T) / 0.16
    diagonal = torch.eye(len(z), device=z.device, dtype=torch.bool)
    same = (y[:, None] == y[None, :]) & ~diagonal
    log_prob = similarity.masked_fill(diagonal, -1e4).log_softmax(1)
    loss = -(log_prob * same).sum(1) / same.sum(1).clamp_min(1)

    use = same.any(1)
    if positive_only:
        use = use & (y == 1)
    return (loss * use).sum() / use.sum().clamp_min(1)


def gene_loss(genes, pos, background):
    scores = genes.scores
    index = torch.randint(len(background), (8 * len(pos),), device=scores.device)
    neg = background[index]
    loss_pos = F.softplus(-scores[pos]).mean()
    loss_neg = F.softplus(scores[neg]).mean()
    loss_rank = 1 - smooth_ap(scores[pos], scores[background])

    ids = torch.cat([pos[:96], neg[:192]])
    labels = torch.zeros(len(ids), dtype=torch.long, device=ids.device)
    labels[:min(len(pos), 96)] = 1
    loss_con = contrastive(genes.embedding[ids], labels, positive_only=True)
    return 0.5 * (loss_pos + loss_neg) + 0.65 * loss_rank + 0.035 * loss_con


def smooth_ap(pos, background, temperature=0.35):
    pair = ((pos[None, :] - pos[:, None]) / temperature).sigmoid()
    scale = (2 * len(pos) - 1) / max(len(pos) - 1, 1)
    hits = 1 + scale * (pair.sum(1) - pair.diagonal())
    count = ((background[None, :] - pos[:, None]) / temperature).sigmoid().sum(1)
    return (hits / (hits + count)).mean()


def hard_pairs(affinity, labels, target, top):
    losses = []
    for i, similarity in enumerate(affinity):
        if i == 0:
            same = (target[:, None] > 0) == (labels > 0)
            support = labels >= 0
            query = target >= 0
        else:
            same = target[:, None] == labels
            support = (labels == i) | (labels == i + 1)
            query = (target == i) | (target == i + 1)

        pos = similarity.masked_fill(~(same & support), -1e3).topk(top, 1).values
        neg = similarity.masked_fill(~(~same & support), -1e3).topk(top, 1).values
        diff = neg[:, :, None] - pos[:, None, :] + 0.04
        loss = F.softplus(diff / 0.1).mean((1, 2))
        losses.append((loss * query).sum() / query.sum().clamp_min(1))
    return torch.stack(losses).mean()
