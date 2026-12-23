import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, recall_score, roc_auc_score

from data import FOLDS, HOLDOUTS, Cohort, prepare_fold, read_cohort, split_folds
from models.dmd import DMD
from predict import Prediction, assemble, predict_fold
from train import Config, fit_branches


class PhenoDyNet:
    def __init__(self, config: Config, device: torch.device) -> None:
        self.config = config
        self.device = device
        self.decoder = DMD()

    def fit_predict_fold(
        self, cohort: Cohort, folds: np.ndarray, repeat: int, holdout: tuple[int, ...]
    ) -> Prediction:
        held = np.isin(folds, holdout)
        train, test = np.flatnonzero(~held), np.flatnonzero(held)
        fold, query = prepare_fold(cohort, train, test, self.device)
        seeds = self.config.seeds(repeat, holdout)
        branches = fit_branches(fold, seeds, self.config)
        return predict_fold(branches, fold, query, train, test, outer=len(holdout) == 1)

    def predict_repeat(self, cohort: Cohort, repeat: int = 1) -> np.ndarray:
        folds = split_folds(cohort.y, self.config.split_seed + repeat - 1)
        predictions = {held: self.fit_predict_fold(cohort, folds, repeat, held) for held in HOLDOUTS}
        probabilities = np.full((len(folds), cohort.classes), np.nan)
        for k in FOLDS:
            memory = assemble(predictions, k)
            labels = torch.from_numpy(cohort.y)[memory.train]
            probabilities[memory.test.numpy()] = self.decoder.predict(memory, labels).numpy()
        return probabilities


METRICS = ("Recall", "F1", "AUROC")


def scores(labels: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("Invalid or missing predictions.")
    mass = probabilities.sum(axis=1, keepdims=True)
    if not np.allclose(mass, 1.0, atol=1e-6):
        raise ValueError("Each probability vector must sum to one.")
    predicted = probabilities.argmax(axis=1)
    recall = recall_score(labels, predicted, average="macro", zero_division=0)
    f1 = f1_score(labels, predicted, average="macro", zero_division=0)
    auroc = roc_auc_score(labels, probabilities / mass, multi_class="ovr", average="macro")
    return np.array([recall, f1, auroc])


def evaluate(model: PhenoDyNet, cohort: Cohort) -> np.ndarray:
    repeats = range(1, model.config.repeats + 1)
    return np.stack([scores(cohort.y, model.predict_repeat(cohort, r)) for r in repeats])


def main() -> None:
    parser = argparse.ArgumentParser(prog="PhenoDyNet")
    parser.add_argument("--data", required=True, type=Path, metavar="COHORT.npz")
    parser.add_argument("--priors", type=Path, metavar="PRIORS.npz")
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--repeats", type=int, default=Config.repeats)
    parser.add_argument("--split-seed", type=int, default=Config.split_seed)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu.")
    cohort = read_cohort(args.data, args.priors)
    config = Config(repeats=args.repeats, split_seed=args.split_seed)
    model = PhenoDyNet(config, torch.device(args.device))
    results = evaluate(model, cohort)
    for metric, values in zip(METRICS, results.T, strict=True):
        dispersion = f" ± {values.std(ddof=1):.4f}" if len(values) > 1 else ""
        print(f"{metric:<6}  {values.mean():.4f}{dispersion}")


if __name__ == "__main__":
    main()
