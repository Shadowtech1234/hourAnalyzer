import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import KFold

from features import BASELINE_CATEGORIES, BASELINE_COUNTS, BASELINE_NUMERIC, prepare_features
from model import fit_predict_blend


QUICK_SEEDS = (202,)
FULL_SEEDS = (101, 202, 303)


class Evaluator:
    """Reuse validation scores for the same data, feature set, and split seed."""

    def __init__(self, data):
        self._data = data.copy()
        self._hours = self._data["hours_spent"].to_numpy(dtype=float)
        self._log_hours = np.log1p(self._hours)
        self._scores = {}

    @classmethod
    def from_csv(cls, path="train.csv"):
        return cls(pd.read_csv(path))

    def _fold_scores(self, seed, numeric_columns, category_columns, log_columns):
        key = (seed, numeric_columns, category_columns, log_columns)
        if key in self._scores:
            return self._scores[key]

        inputs = prepare_features(self._data, numeric_columns, category_columns, log_columns)
        folds = KFold(n_splits=5, shuffle=True, random_state=seed)
        scores = []
        for train_rows, val_rows in folds.split(inputs):
            predictions = fit_predict_blend(
                inputs.iloc[train_rows],
                self._log_hours[train_rows],
                inputs.iloc[val_rows],
                numeric_columns,
                category_columns,
            )
            scores.append(root_mean_squared_log_error(self._hours[val_rows], predictions))

        self._scores[key] = scores
        return scores

    def compare(self, *, extra_counts=(), extra_numeric=(), extra_categories=(), seeds=QUICK_SEEDS):
        """Compare the framework blend with a candidate on identical folds."""
        extra_counts = tuple(extra_counts)
        numeric_columns = BASELINE_NUMERIC + extra_counts + tuple(extra_numeric)
        category_columns = BASELINE_CATEGORIES + tuple(extra_categories)
        log_columns = BASELINE_COUNTS + extra_counts

        rows = []
        for seed in seeds:
            candidate = self._fold_scores(seed, numeric_columns, category_columns, log_columns)
            baseline = self._fold_scores(seed, BASELINE_NUMERIC, BASELINE_CATEGORIES, BASELINE_COUNTS)
            for fold, (before, after) in enumerate(zip(baseline, candidate, strict=True), start=1):
                rows.append({
                    "Seed": seed,
                    "Fold": fold,
                    "Framework blend": before,
                    "Candidate": after,
                    "Change": after - before,
                })
        return pd.DataFrame(rows)


def print_comparison(results):
    scores = results[["Framework blend", "Candidate", "Change"]]
    print("Mean RMSLE by seed")
    print(scores.groupby(results["Seed"]).mean().to_string(float_format="%.5f"))
    print(f"\nMean across {len(results)} folds")
    print(scores.mean().to_string(float_format="%.5f"))
    print(f"\nFolds improved: {(results['Change'] < 0).sum()}/{len(results)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare extra features with the framework blend.")
    parser.add_argument("--count", action="append", default=[], help="A numeric count to log-transform")
    parser.add_argument("--numeric", action="append", default=[], help="A numeric column to use as-is")
    parser.add_argument("--category", action="append", default=[], help="A categorical column to add")
    parser.add_argument("--full", action="store_true", help="Use all three split seeds")
    args = parser.parse_args()
    results = Evaluator.from_csv().compare(
        extra_counts=args.count,
        extra_numeric=args.numeric,
        extra_categories=args.category,
        seeds=FULL_SEEDS if args.full else QUICK_SEEDS,
    )
    print_comparison(results)
