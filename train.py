from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from data import Fold
from models.cmcm import CMCM, GeneEvidence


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

    def __post_init__(self) -> None:
        if min(self.repeats, self.steps, self.ensemble_size) < 1:
            raise ValueError("Repeats, steps and ensemble size must be positive.")

    def seeds(self, repeat: int, holdout: tuple[int, ...]) -> range:
        start = 200003 + 1000 * repeat
        if len(holdout) == 2:
            first, second = holdout
            seed = start + 1_000_000 + 100 * first + 10 * second
            return range(seed, seed + 1)
        seed = start + 10 * holdout[0]
        return range(seed, seed + self.ensemble_size)


def contrastive(z: Tensor, y: Tensor, positive_only: bool = False) -> Tensor:
    z = F.normalize(z, dim=1)
    logits = z @ z.T / 0.16
    eye = torch.eye(len(z), device=z.device, dtype=torch.bool)
    same = (y[:, None] == y[None, :]) & ~eye
    logp = logits.masked_fill(eye, -1e4).log_softmax(1)
    value = -(logp * same).sum(1) / same.sum(1).clamp_min(1)
    use = same.any(1)
    if positive_only:
        use = use & (y == 1)
    return (value * use).sum() / use.sum().clamp_min(1)


def smooth_ap(pos: Tensor, background: Tensor, temperature: float = 0.35) -> Tensor:
    pair = ((pos[None, :] - pos[:, None]) / temperature).sigmoid()
    hits = 1 + (2 * len(pos) - 1) / max(len(pos) - 1, 1) * (pair.sum(1) - pair.diagonal())
    count = ((background[None, :] - pos[:, None]) / temperature).sigmoid().sum(1)
    return (hits / (hits + count)).mean()


def gene_loss(genes: GeneEvidence, pos: Tensor, background: Tensor) -> Tensor:
    scores = genes.scores
    neg = background[torch.randint(len(background), (8 * len(pos),), device=scores.device)]
    balanced = 0.5 * (F.softplus(-scores[pos]).mean() + F.softplus(scores[neg]).mean())
    ap = smooth_ap(scores[pos], scores[background])
    ids = torch.cat((pos[:96], neg[:192]))
    labels = (torch.arange(len(ids), device=ids.device) < min(len(pos), 96)).long()
    return balanced + 0.65 * (1 - ap) + 0.035 * contrastive(genes.embedding[ids], labels, True)


def hard_pairs(affinity: Tensor, labels: Tensor, target: Tensor, top: int) -> Tensor:
    terms = []
    for i, similarities in enumerate(affinity):
        if i == 0:
            same = (target[:, None] > 0) == (labels > 0)
            eligible, use = labels >= 0, target >= 0
        else:
            same = target[:, None] == labels
            eligible = (labels == i) | (labels == i + 1)
            use = (target == i) | (target == i + 1)
        pos = similarities.masked_fill(~(same & eligible), -1e3).topk(top, 1).values
        neg = similarities.masked_fill(~(~same & eligible), -1e3).topk(top, 1).values
        pairs = (neg[:, :, None] - pos[:, None, :] + 0.04) / 0.1
        losses = F.softplus(pairs).mean((1, 2))
        terms.append((losses * use).sum() / use.sum().clamp_min(1))
    return torch.stack(terms).mean()


def query_count(group: Tensor) -> int:
    return max(2, len(group) // 3)


def sample_episode(groups: list[Tensor]) -> tuple[Tensor, Tensor]:
    support, query = [], []
    for group in groups:
        ids = group[torch.randperm(len(group), device=group.device)]
        n = query_count(group)
        query.append(ids[:n])
        support.append(ids[n:])
    return torch.cat(support), torch.cat(query)


def fit_branch(fold: Fold, seed: int, network: bool, config: Config) -> CMCM:
    x, y = fold.x, fold.y
    torch.manual_seed(seed)
    net = CMCM(fold.classes, network).to(x.device)
    parameters = net.optimization_parameters()
    optimizer = torch.optim.AdamW(
        parameters, lr=config.learning_rate, weight_decay=config.weight_decay, fused=x.is_cuda
    )
    positive, unlabelled = (torch.where(fold.positive == v)[0] for v in (1, 0))
    groups = [torch.where(y == c)[0] for c in range(fold.classes)]
    top = min(3, *(len(g) - query_count(g) for g in groups))
    if top < 1:
        raise ValueError("Each training group needs at least three individuals.")
    split = len(positive) // 2
    for step in range(config.steps):
        order = positive[torch.randperm(len(positive), device=x.device)]
        anchors = x.new_zeros(len(fold.genetic))
        anchors[order[:split]] = 1
        support, query = sample_episode(groups)
        optimizer.zero_grad(set_to_none=True)
        output = net(fold, support, x[query], anchors)
        weights = 1 / y[query].bincount(minlength=fold.classes).float()
        classification = F.nll_loss(output.log_probs, y[query], weight=weights)
        loss = (
            classification
            + config.contrastive_loss * contrastive(output.representation, y)
            + config.gene_loss * gene_loss(output.genes, order[split:], unlabelled)
        )
        if not network:
            loss = loss + config.pair_loss * hard_pairs(output.similarity, y[support], y[query], top)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 2.0, error_if_nonfinite=True)
        optimizer.step()
        if step == config.steps * 3 // 4:
            optimizer.param_groups[0]["lr"] = config.learning_rate / 4
    return net.eval()


def fit_branches(fold: Fold, seeds: range, config: Config) -> tuple[list[CMCM], list[CMCM]]:
    expression = [fit_branch(fold, seed, False, config) for seed in seeds]
    network = [fit_branch(fold, seed, True, config) for seed in seeds]
    return expression, network
