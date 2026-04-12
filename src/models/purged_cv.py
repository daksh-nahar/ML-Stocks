import numpy as np
import pandas as pd
import logging
from typing import Iterator, Optional

logger = logging.getLogger(__name__)

class PurgedKFold:
    """
    Purged K-Fold Cross Validator with Embargo Period.

    Reference: De Prado, M. (2018). "Advances in Financial
    Machine Learning." Chapters 7-8.

    THEORY:
    In standard KFold, test fold at time T may include
    observations whose labels (e.g., 5-day forward return)
    span into the future. If training set contains observations
    at T+1, T+2, T+3, T+4 — those training samples contain
    information about the same future period as the test label.
    This is LEAKAGE.

    PURGING ALGORITHM:
    For each test fold spanning [t_start, t_end]:
      Remove from training any sample i where:
        label_end_i > t_start
      (sample i's label period overlaps with test period)

    EMBARGO ALGORITHM:
    After test fold ending at t_end:
      Remove from training any sample i where:
        t_i <= t_end + embargo_days
      (sample immediately after test fold may be contaminated
       by microstructural effects or overlapping features)

    Parameters:
        n_splits: number of folds (recommend 5-6 for financial data)
        embargo_pct: fraction of total samples as embargo size
                     default 0.01 = 1% of dataset
                     For 252 trading days: ~2-3 day embargo
        purge_overlap_days: how many days labels overlap
                            Set equal to forward_return_period - 1
                            e.g., for 5-day forward return: purge=4
    """

    def __init__(
        self,
        n_splits: int = 5,
        embargo_pct: float = 0.01,
        purge_overlap_days: int = 4
    ):
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct
        self.purge_overlap_days = purge_overlap_days

    def split(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """
        Generate purged train/test index splits.
        """
        n = len(X)
        fold_size = n // self.n_splits
        embargo_size = max(1, int(n * self.embargo_pct))

        for fold in range(self.n_splits):
            test_start = fold * fold_size
            test_end = (
                (fold + 1) * fold_size
                if fold < self.n_splits - 1
                else n
            )

            # All indices not in test fold
            all_train = np.concatenate([
                np.arange(0, test_start),
                np.arange(test_end, n)
            ])

            # Apply purging: remove overlapping label periods
            purge_start = max(0, test_start - self.purge_overlap_days)
            purge_end = min(n, test_end + embargo_size)

            train_indices = all_train[
                ~np.isin(all_train, np.arange(purge_start, purge_end))
            ]

            # Enforce chronological: only pre-test samples
            # Uncomment for strict chronological:
            train_indices = train_indices[train_indices < test_start]

            test_indices = np.arange(test_start, test_end)

            if len(train_indices) == 0:
                logger.warning(f"Fold {fold}: empty training set after purge")
                continue

            if len(train_indices) < self.n_splits * 50:
                logger.warning(f"Fold {fold}: insufficient training data after purging")

            logger.debug(
                f"Fold {fold}: "
                f"train={len(train_indices)}, "
                f"test={len(test_indices)}, "
                f"purged={len(all_train)-len(train_indices)}"
            )

            yield train_indices, test_indices

    def get_n_splits(
        self,
        X=None, y=None, groups=None
    ) -> int:
        return self.n_splits


class WalkForwardSplit:
    """
    Expanding Window Walk-Forward Splitter.

    More conservative than PurgedKFold for financial data.
    Each fold: train on ALL data before test period.
    Test period: slides forward one step at a time.

    This exactly replicates live trading conditions:
    at each point in time, only historical data is available.

    Parameters:
        initial_train_size: minimum rows for first training window
        test_size: rows per test fold (e.g., 21 = monthly)
        step_size: how many rows to advance each fold
                   default = test_size (non-overlapping)
        embargo_days: gap between train end and test start
    """

    def __init__(
        self,
        initial_train_size: int = 252,
        test_size: int = 21,
        step_size: Optional[int] = None,
        embargo_days: int = 5
    ):
        self.initial_train_size = initial_train_size
        self.test_size = test_size
        self.step_size = step_size or test_size
        self.embargo_days = embargo_days

    def split(
        self,
        X: np.ndarray,
        y=None,
        groups=None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """
        Generate expanding-window train/test splits.
        """
        n = len(X)
        train_end = self.initial_train_size

        fold = 0
        while True:
            test_start = train_end + self.embargo_days
            test_end = test_start + self.test_size

            if test_end > n:
                break

            train_indices = np.arange(0, train_end)
            test_indices  = np.arange(test_start, test_end)

            logger.debug(
                f"WalkForward fold {fold}: "
                f"train=[0,{train_end}), "
                f"embargo={self.embargo_days}d, "
                f"test=[{test_start},{test_end})"
            )

            yield train_indices, test_indices

            train_end += self.step_size
            fold += 1

    def get_n_splits(self, X, y=None, groups=None) -> int:
        n = len(X)
        n_folds = 0
        train_end = self.initial_train_size
        while True:
            test_end = train_end + self.embargo_days + self.test_size
            if test_end > n:
                break
            n_folds += 1
            train_end += self.step_size
        return n_folds


def compute_oof_predictions(
    model_class,
    model_params: dict,
    X: np.ndarray,
    y: np.ndarray,
    cv,
    fit_params: Optional[dict] = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Out-Of-Fold (OOF) predictions for stacking.

    OOF predictions are the foundation of stacking ensembles.
    For each fold, the model is trained on ALL other folds,
    then predicts the held-out fold. The result is a complete
    prediction array the same size as y, but where EACH
    prediction was made without seeing that sample during training.

    This creates unbiased base learner outputs for the meta-learner
    to train on. If we used in-sample predictions, the meta-learner
    would learn to trust overfit base model outputs.

    Args:
        model_class: sklearn-compatible model class (not instance)
        model_params: kwargs for model constructor
        X: feature matrix
        y: target array
        cv: PurgedKFold or WalkForwardSplit instance
        fit_params: additional kwargs for model.fit()

    Returns:
        tuple of (oof_predictions, oof_coverage_mask)
        oof_predictions: shape (n,) float array
        oof_coverage_mask: shape (n,) bool array
    """
    oof_predictions = np.zeros(len(y))
    oof_coverage = np.zeros(len(y), dtype=bool)

    for train_idx, test_idx in cv.split(X, y):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test = X[test_idx]

        model = model_class(**model_params)

        if fit_params:
            model.fit(X_train, y_train, **fit_params)
        else:
            model.fit(X_train, y_train)

        oof_predictions[test_idx] = model.predict(X_test)
        oof_coverage[test_idx] = True

    # Warn about any uncovered indices
    uncovered = np.sum(~oof_coverage)
    if uncovered > 0:
        logger.warning(f"{uncovered} samples not covered by OOF folds")

    mean_pred = oof_predictions[oof_coverage].mean() if np.any(oof_coverage) else 0.0
    logger.info(
        f"OOF complete: coverage={np.mean(oof_coverage):.2%}, "
        f"mean_pred={mean_pred:.5f}"
    )

    return oof_predictions, oof_coverage
