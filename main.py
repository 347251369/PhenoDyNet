import argparse
import numpy as np
import torch
from sklearn.metrics import recall_score, f1_score, roc_auc_score

from data import FOLDS, HOLDOUTS, read_cohort, split_folds, prepare_fold
from train import Config, fit_branches
from predict import predict_fold, assemble
from models.dmd import DMD


METRICS = ('Recall', 'F1', 'AUROC')


class PhenoDyNet:
    def __init__(self, config, device):
        self.config = config
        self.device = device
        self.decoder = DMD()

    def fit_predict_fold(self, cohort, folds, repeat, holdout):
        test_mask = np.isin(folds, holdout)
        train_index = np.where(~test_mask)[0]
        test_index = np.where(test_mask)[0]
        train_data, Xtest = prepare_fold(cohort, train_index, test_index, self.device)

        seeds = self.config.seeds(repeat, holdout)
        models = fit_branches(train_data, seeds, self.config)
        outer = len(holdout) == 1
        return predict_fold(models, train_data, Xtest, train_index, test_index, outer=outer)

    def predict_repeat(self, cohort, repeat=1):
        seed = self.config.split_seed + repeat - 1
        folds = split_folds(cohort.y, seed)
        predictions = {}
        for holdout in HOLDOUTS:
            predictions[holdout] = self.fit_predict_fold(cohort, folds, repeat, holdout)

        Y = torch.from_numpy(cohort.y)
        Ypred = np.full((len(Y), cohort.classes), np.nan)
        for k in FOLDS:
            memory = assemble(predictions, k)
            Ytrain = Y[memory.train]
            prob = self.decoder.predict(memory, Ytrain)
            Ypred[memory.test.numpy()] = prob.numpy()
        return Ypred


def scores(labels, probabilities):
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError('Invalid or missing predictions.')
    total = probabilities.sum(axis=1, keepdims=True)
    if not np.allclose(total, 1.0, atol=1e-6):
        raise ValueError('Each probability vector must sum to one.')

    Ypred = probabilities.argmax(axis=1)
    recall = recall_score(labels, Ypred, average='macro', zero_division=0)
    f1 = f1_score(labels, Ypred, average='macro', zero_division=0)
    auroc = roc_auc_score(labels, probabilities / total, average='macro', multi_class='ovr')
    return np.array([recall, f1, auroc])


def evaluate(model, cohort):
    results = []
    for repeat in range(1, model.config.repeats + 1):
        prob = model.predict_repeat(cohort, repeat)
        results.append(scores(cohort.y, prob))
    return np.array(results)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    parser = argparse.ArgumentParser(prog='PhenoDyNet')
    parser.add_argument('--data', required=True, metavar='COHORT.npz')
    parser.add_argument('--priors', metavar='PRIORS.npz')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default=device)
    parser.add_argument('--repeats', type=int, default=Config.repeats)
    parser.add_argument('--split-seed', type=int, default=Config.split_seed)
    args = parser.parse_args()

    torch.set_num_threads(1)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use --device cpu.')

    data = read_cohort(args.data, args.priors)
    config = Config(repeats=args.repeats, split_seed=args.split_seed)
    model = PhenoDyNet(config, torch.device(args.device))
    results = evaluate(model, data)

    for name, values in zip(METRICS, results.T):
        line = f'{name:<6}  {values.mean():.4f}'
        if len(values) > 1:
            line += f' ± {values.std(ddof=1):.4f}'
        print(line)


if __name__ == '__main__':
    main()
