from collections import namedtuple
import torch
import torch.nn.functional as F

from data import FOLDS
from models.dmd import DMD, Profiles, Views, SupportMemory


Prediction = namedtuple('Prediction', ['train', 'test', 'views', 'affinity'], defaults=[None])


@torch.no_grad()
def predict_fold(branches, fold, query, train, test, *, outer):
    expression, network = branches
    support = torch.arange(len(fold.y), device=fold.x.device)
    context = fold.context(support)
    anchors = fold.positive.float()

    prob_exp, weight_exp, _ = ensemble(expression, fold, support, query, anchors, context)
    prob_net, weight_net, attention = ensemble(network, fold, support, query, anchors, context)
    if attention is None:
        raise ValueError('Expected the network branch after the expression branch.')

    gate = torch.stack([model.edge_strength.sigmoid() for model in network]).mean()
    prior = F.normalize(fold.prior, p=1, dim=-1)
    x = torch.cat([fold.x, query])
    _, corr = context
    profiles = Profiles(x, fold.y, fold.index, prior, corr, attention, gate, weight_exp, weight_net)
    views, affinity = DMD.encode(profiles, prob_exp, prob_net, outer=outer)
    return Prediction(torch.as_tensor(train), torch.as_tensor(test), views, affinity)


def ensemble(models, fold, support, query, anchors, context):
    probabilities, weights, edges = [], [], []
    for model in models:
        out = model(fold, support, query, anchors, context)
        probabilities.append(out.log_probs.exp())
        weights.append(out.genes.weights)
        if model.network:
            edges.append(out.genes.edges)

    prob = torch.stack(probabilities).mean(0).double()
    weight = torch.stack(weights).mean(0)
    attention = torch.stack(edges).mean(0) if edges else None
    return prob, weight, attention


def assemble(predictions, outer):
    current = predictions[(outer,)]
    support, trials = [], [current.views]
    train_ids, fold_ids = [], []

    for k in FOLDS:
        if k == outer:
            continue
        pair = (min(outer, k), max(outer, k))
        result = predictions[pair]
        validation = predictions[(k,)].test
        excluded = torch.cat([validation, current.test]).sort().values
        if not torch.equal(result.test, excluded) or torch.isin(result.train, excluded).any():
            raise ValueError('The training and test indices do not match the two held-out folds.')

        support.append(result.views.select(torch.isin(result.test, validation)))
        trials.append(result.views.select(torch.isin(result.test, current.test)))
        train_ids.append(validation)
        fold_ids.append(torch.full_like(validation, k))

    train = torch.cat(train_ids)
    if not torch.equal(train.sort().values, current.train) or current.affinity is None:
        raise ValueError('Support samples must match the outer training set.')

    order = torch.searchsorted(current.train, train)
    similarity = current.affinity[:, :, order]
    train_sim = similarity[:, order]
    test_sim = similarity[:, len(train):].repeat(1, len(trials), 1)
    affinity = torch.cat([train_sim, test_sim], dim=1)
    return SupportMemory(Views.concatenate(support), Views.concatenate(trials), affinity,
                         torch.cat(fold_ids), train, current.test)
