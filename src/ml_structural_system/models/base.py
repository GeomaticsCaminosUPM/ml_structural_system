"""Define the base pipeline shared by every model.

It runs the three stages for one model type: cross-validated grid search,
final refit with threshold tuning, and evaluation on the test split.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterable

import joblib
import mlflow
import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    ParameterGrid,
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)
from tqdm.auto import tqdm

from ..config import ExperimentConfig
from ..mlflow_utils import cast_params, extract_params, get_best_run
from ..priors import save_train_prior, training_shares
from ..probability import (
    apply_calibrator,
    choose_calibrator,
    fit_divisors,
    log_loss_of,
    reliability_metrics,
    load_calibrator,
    save_calibrator,
)
from ..progress import bar_disabled

logger = logging.getLogger(__name__)

FAST_N_SPLITS = 3
FAST_MAX_GRID = 4

#: Every imbalance strategy a config can request with ``imbalance.strategies``.
#: "baseline" is the name of "none" (no resampling and no weights).
PAPER_DEFAULT_POINTS: dict[str, dict] = {
    "CatBoost": {"depth": 6, "learning_rate": 0.1, "l2_leaf_reg": 1},
    "XGBoost": {"max_depth": 6, "learning_rate": 0.1, "min_child_weight": 1, "subsample": 0.8,
                "colsample_bytree": 0.8},
    "RandomForest": {"max_depth": 12, "min_samples_split": 2, "max_features": "sqrt"},
    "HistGradientBoosting": {"learning_rate": 0.1, "max_depth": 6, "min_samples_leaf": 10},
    "LogisticRegression": {"C": 1.0},
}

STRATEGY_DEFS: dict[str, dict] = {
    "baseline": {"resampler": None, "use_class_weight": False},
    "class_weight": {"resampler": None, "use_class_weight": True},
    "smote": {"resampler": "smote", "use_class_weight": False},
    "smote_tomek": {"resampler": "smote_tomek", "use_class_weight": False},
    "cost_sensitive": {"resampler": None, "use_class_weight": False, "use_cost_weight": True},
}


def _macro_true_skill_statistic(cm: np.ndarray) -> float:
    """Compute the macro-averaged True Skill Statistic (TSS) from a confusion matrix.

    TSS (Allouche et al. 2006) is sensitivity + specificity - 1, computed one
    class versus the rest and averaged over classes.

    Args:
        cm: Square confusion matrix with true classes in rows and predicted
            classes in columns.

    Returns:
        Mean TSS over all classes, in [-1, 1].
    """
    cm = np.asarray(cm, dtype=float)
    total = cm.sum()
    tss_per_class = []
    for c in range(cm.shape[0]):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = total - tp - fn - fp
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        tss_per_class.append(sensitivity + specificity - 1.0)
    return float(np.mean(tss_per_class))


class BaseModelPipeline(ABC):
    """Run the CV, final refit and test stages for a single model type.

    Subclasses set ``model_type`` and ``param_grid`` and implement
    ``build_model``. They can override the other hooks to change how the
    final model is built or how ``fit()`` is called.

    Attributes:
        model_type: Short, stable identifier used in MLflow params and file
            names.
        param_grid: Hyperparameter grid swept during cross-validation.
        cv_strategies: Imbalance strategies compared during cross-validation.
            Each maps a name to ``resampler`` (None, "smote" or
            "smote_tomek"), ``use_class_weight`` and optionally
            ``use_cost_weight``. A "cost_sensitive" strategy is added when the
            config has a cost matrix.
        cfg: Experiment configuration.
        work_dir: Directory where model artifacts are written.
    """

    #: Short, stable identifier used in MLflow params and file names.
    model_type: str = "BaseModel"

    #: Hyperparameter grid swept during cross-validation.
    param_grid: dict[str, Iterable[Any]] = {}

    #: Resampling/weighting strategies compared during cross-validation.
    #: "resampler" is None | "smote" | "smote_tomek".
    #: smote_tomek oversamples minority classes and then removes borderline
    #: majority samples, which tends to produce cleaner decision boundaries
    #: than plain SMOTE alone.
    cv_strategies: dict[str, dict] = {
        "baseline":    {"resampler": None,          "use_class_weight": False},
        "class_weight":{"resampler": None,          "use_class_weight": True},
        "smote":       {"resampler": "smote",       "use_class_weight": False},
        "smote_tomek": {"resampler": "smote_tomek", "use_class_weight": False},
    }

    def __init__(self, cfg: ExperimentConfig, work_dir: Path) -> None:
        """Initialize the pipeline and set the MLflow tracking URI.

        Args:
            cfg: Experiment configuration.
            work_dir: Directory for this model's artifacts. Created if missing.
        """
        self.cfg = cfg
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
        if cfg.cost_matrix is not None:
            self.cv_strategies = dict(self.cv_strategies)
            self.cv_strategies["cost_sensitive"] = dict(STRATEGY_DEFS["cost_sensitive"])
        per_model = (cfg.imbalance_per_model or {}).get(self.model_type)
        if per_model:
            self.cv_strategies = {name: dict(STRATEGY_DEFS[name]) for name in per_model}
        elif cfg.imbalance_strategies is not None:
            # The config list replaces the model's own list, for every model.
            self.cv_strategies = {name: dict(STRATEGY_DEFS[name]) for name in cfg.imbalance_strategies}

    # ------------------------------------------------------------------
    # Model-specific hooks
    # ------------------------------------------------------------------

    @abstractmethod
    def build_model(
        self, params: dict[str, Any], class_weight: dict | None = None
    ) -> BaseEstimator:
        """Build an unfitted estimator for cross-validation.

        Args:
            params: Hyperparameters from one point of ``param_grid``.
            class_weight: Optional ``{class_code: weight}`` mapping.

        Returns:
            Unfitted estimator configured with ``params``.
        """
        raise NotImplementedError

    def build_final_model(
        self, params: dict[str, Any], class_weight: dict | None = None
    ) -> BaseEstimator:
        """Build an unfitted estimator for the final refit in ``run_final``.

        Defaults to ``build_model``.

        Args:
            params: Best hyperparameters found during cross-validation.
            class_weight: Optional ``{class_code: weight}`` mapping.

        Returns:
            Unfitted estimator configured with ``params``.
        """
        return self.build_model(params, class_weight=class_weight)

    def fit_params(self, x_val: pd.DataFrame, y_val: pd.Series) -> dict[str, Any]:
        """Return extra keyword arguments to pass to ``model.fit()`` during CV.

        Args:
            x_val: Validation features of the current fold.
            y_val: Validation labels of the current fold.

        Returns:
            Keyword arguments for ``fit()``. Empty by default.
        """
        return {}

    def sample_weight_for(
        self, y_train: pd.Series, class_weight: dict | None = None
    ) -> np.ndarray | None:
        """Return per-sample weights to pass as ``sample_weight`` to ``model.fit()``.

        Used by models that take weights through ``fit()`` instead of a
        ``class_weight`` constructor argument.

        Args:
            y_train: Training labels.
            class_weight: Optional ``{class_code: weight}`` mapping. If None,
                subclasses derive weights from ``y_train``.

        Returns:
            Array of weights aligned with ``y_train``, or None to fit unweighted.
            None by default.
        """
        return None

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    @staticmethod
    def class_weights(y: pd.Series) -> dict:
        """Compute inverse-frequency class weights for ``y``.

        Each class gets the count of the most frequent class divided by its own
        count, so the majority class has weight 1.

        Args:
            y: Class labels.

        Returns:
            Mapping ``{class_code: weight}``.
        """
        counts = y.value_counts()
        return (counts.max() / counts).to_dict()

    def _model_final_path(self) -> Path:
        """Return the path where the final refit model is saved and loaded."""
        return self.work_dir / f"model_final_{self.model_type}.pkl"

    def _calibrator_path(self) -> Path:
        """Return the path where the probability calibrator is saved and loaded."""
        return self.work_dir / f"calibrator_{self.model_type}.json"

    def _thresholds_path(self) -> Path:
        """Return the path where the tuned per-class thresholds are saved and loaded."""
        return self.work_dir / f"thresholds_{self.model_type}.npy"

    def _optimize_thresholds(
        self, model: Any, x_cal: pd.DataFrame, y_cal: pd.Series,
    ) -> np.ndarray:
        """Tune per-class probability divisors on a calibration split.

        Predictions are ``argmax(proba / thresholds)``. Each divisor is searched
        on a log-spaced grid from 0.05 to 5.0 with two passes of coordinate
        descent. The objective is macro F1, or the mean misclassification cost
        when a cost matrix is configured and ``calibration_objective`` is not
        "f1_macro".

        Args:
            model: Fitted classifier with ``predict_proba``.
            x_cal: Calibration features.
            y_cal: Calibration labels.

        Returns:
            Array of one divisor per class.
        """
        proba = self._full_proba(model, x_cal)
        cost_matrix = (
            self.cfg.cost_matrix.build_matrix(self.cfg.class_names)  # type: ignore[arg-type]
            if self.cfg.cost_matrix is not None
            and self.cfg.calibration_objective != "f1_macro"
            else None
        )
        return fit_divisors(proba, np.asarray(y_cal), cost_matrix)

    def _full_proba(self, model: Any, x: pd.DataFrame) -> np.ndarray:
        """Return ``predict_proba`` with one column per class code.

        A fold can miss a class, so the model's columns are placed by
        ``classes_`` and the rest get a tiny probability.
        """
        proba = model.predict_proba(x)
        n_classes = len(self.cfg.class_names)  # type: ignore[arg-type]
        if proba.shape[1] == n_classes:
            return proba
        out = np.full((len(proba), n_classes), 1e-9)
        out[:, np.asarray(model.classes_, dtype=int)] = proba
        return out / out.sum(axis=1, keepdims=True)

    def _effective_splits(self) -> int:
        """Number of CV folds, reduced in fast mode."""
        n = self.cfg.n_splits
        return min(n, FAST_N_SPLITS) if self.cfg.fast else n

    def _cv_splits(self, x: pd.DataFrame, y: pd.Series, groups: np.ndarray | None, n_splits: int):
        """Return the fold index pairs, stratified and grouped when ``groups`` is given."""
        if groups is None:
            return list(StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=self.cfg.random_state).split(x, y))
        return list(StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=self.cfg.random_state).split(x, y, groups))

    def _oof_probabilities(
        self, x: pd.DataFrame, y: pd.Series, groups: np.ndarray | None,
        params: dict[str, Any], strategy_name: str,
    ) -> np.ndarray:
        """Return out-of-fold probabilities of the chosen configuration.

        Every row is predicted by a model that did not see it, with the same
        strategy and fold design as the search.
        """
        strategy = self.cv_strategies.get(strategy_name, STRATEGY_DEFS["baseline"])
        use_cost = strategy.get("use_cost_weight", False) and self.cfg.cost_matrix is not None
        proba = np.zeros((len(x), len(self.cfg.class_names)))  # type: ignore[arg-type]
        for tr, va in self._cv_splits(x, y, groups, self._effective_splits()):
            x_tr, y_tr = x.iloc[tr], y.iloc[tr]
            if use_cost:
                cw = self.cfg.cost_matrix.class_weights(self.cfg.class_names)  # type: ignore[union-attr,arg-type]
            elif strategy["use_class_weight"]:
                cw = self.class_weights(y_tr)
            else:
                cw = None
            model = self.build_model(params, class_weight=cw)
            fitted, *_ = self._fit_fold(
                x_tr, y_tr, x.iloc[va], y.iloc[va], model,
                resampler=strategy["resampler"], use_class_weight=strategy["use_class_weight"],
                use_cost_weight=use_cost,
            )
            proba[va] = self._full_proba(fitted, x.iloc[va])
        return proba

    def _apply_resampler(
        self,
        x: pd.DataFrame,
        y: pd.Series,
        resampler: str | None,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Oversample minority classes with the requested resampler.

        Uses Synthetic Minority Over-sampling Technique (SMOTE), optionally
        followed by Tomek-link cleaning. ``k_neighbors`` is capped by the size
        of the rarest class.

        Args:
            x: Features.
            y: Labels.
            resampler: None (no resampling), "smote" or "smote_tomek".

        Returns:
            Resampled ``(x, y)``, or the inputs unchanged when ``resampler`` is None.

        Raises:
            ValueError: If the rarest class has fewer than 2 samples or
                ``resampler`` is unknown.
        """
        if resampler is None:
            return x, y
        min_class_count = int(y.value_counts().min())
        if min_class_count < 2:
            raise ValueError(
                f"Cannot resample: the rarest class has only {min_class_count} sample(s). "
                "Reduce n_splits in config.yaml or increase the minimum class count in "
                "dataset preprocessing."
            )
        k_neighbors = max(1, min(5, min_class_count - 1))
        smote = SMOTE(random_state=self.cfg.random_state, k_neighbors=k_neighbors)
        if resampler == "smote":
            sampler = smote
        elif resampler == "smote_tomek":
            sampler = SMOTETomek(random_state=self.cfg.random_state, smote=smote)
        else:
            raise ValueError(f"Unknown resampler {resampler!r}. Choose 'smote' or 'smote_tomek'.")
        x_res, y_res = sampler.fit_resample(x, y)
        return pd.DataFrame(x_res, columns=x.columns), pd.Series(y_res, name=y.name)

    def _fit_fold(
        self,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_val: pd.DataFrame,
        y_val: pd.Series,
        model: Any,
        resampler: str | None,
        use_class_weight: bool,
        use_cost_weight: bool = False,
    ) -> tuple[Any, float, float, np.ndarray]:
        """Resample, fit and evaluate a single CV fold.

        Args:
            x_train: Training features of the fold.
            y_train: Training labels of the fold.
            x_val: Validation features of the fold.
            y_val: Validation labels of the fold.
            model: Unfitted estimator.
            resampler: None, "smote" or "smote_tomek".
            use_class_weight: Whether to pass frequency-based sample weights.
            use_cost_weight: Whether to pass sample weights derived from the
                cost matrix. Takes precedence over ``use_class_weight``.

        Returns:
            Tuple of the fitted model, macro F1, accuracy and per-class F1 on
            the validation fold.
        """
        x_res, y_res = self._apply_resampler(x_train, y_train, resampler)

        fit_kwargs = self.fit_params(x_val, y_val)
        if use_cost_weight and self.cfg.cost_matrix is not None:
            cw = self.cfg.cost_matrix.class_weights(self.cfg.class_names)  # type: ignore[arg-type]
            weights = self.sample_weight_for(y_res, cw)
            if weights is not None:
                fit_kwargs["sample_weight"] = weights
        elif use_class_weight:
            weights = self.sample_weight_for(y_res)
            if weights is not None:
                fit_kwargs["sample_weight"] = weights

        model.fit(x_res, y_res, **fit_kwargs)
        y_pred = model.predict(x_val)
        all_codes = list(range(len(self.cfg.class_names)))  # type: ignore[arg-type]
        f1 = f1_score(y_val, y_pred, average="macro", labels=all_codes)
        acc = accuracy_score(y_val, y_pred)
        f1_per_class = f1_score(y_val, y_pred, average=None, labels=all_codes, zero_division=0)
        return model, f1, acc, f1_per_class

    # ------------------------------------------------------------------
    # Stage 1: cross-validation
    # ------------------------------------------------------------------

    @staticmethod
    def _grid_index(grid: list[dict], default_point: dict | None, params: dict) -> int:
        """Index of ``params`` in the grid, with the default point prepended when it is not in it."""
        full = grid if default_point is None or default_point in grid else [default_point, *grid]
        return full.index(params)

    def _default_point(self, grid: list[dict]) -> dict:
        """Return the hyperparameter point where the strategies are compared in two-stage search.

        ``search.default_point`` is ``paper`` (built-in point of the model, the
        one of the reference three-city training), ``middle`` (middle grid
        point) or a dict ``{Model: {param: value}}``. A model missing from the
        dict, or with no built-in point, uses the middle grid point.
        """
        mode = self.cfg.search_default_point
        if isinstance(mode, dict):
            given = mode.get(self.model_type)
        elif mode == "paper":
            given = PAPER_DEFAULT_POINTS.get(self.model_type)
        else:
            given = None
        return dict(given) if given else grid[len(grid) // 2]

    def _search_plan(self, grid: list[dict], default_point: dict | None, scores: dict):
        """Yield ``(strategy_name, params)`` pairs to evaluate.

        The full search yields every strategy at every grid point. The
        two-stage search yields every strategy at ``default_point``, then reads
        the finished scores to pick the best strategy and yields the grid for
        that strategy only. ``scores`` is filled by the caller as runs finish.
        """
        if default_point is None:
            for name in self.cv_strategies:
                for params in grid:
                    yield name, params
            return
        if default_point not in grid:
            grid = [default_point, *grid]
        d_idx = grid.index(default_point)
        for name in self.cv_strategies:
            yield name, grid[d_idx]
        sign = 1 if self.cfg.selection_objective == "log_loss" else -1
        winner = min(self.cv_strategies, key=lambda n: sign * scores[(n, d_idx)])
        logger.info("Two-stage search for %s: strategy '%s' wins at the default point.", self.model_type, winner)
        for i, params in enumerate(grid):
            if i != d_idx:
                yield winner, params

    def run_cv(self) -> None:
        """Run the cross-validated grid search and log every run to MLflow.

        Each combination of strategy in ``cv_strategies`` and point in
        ``param_grid`` becomes one MLflow run with per-fold and mean macro F1,
        accuracy and per-class F1. Models with early stopping also log the
        mean best iteration, which ``run_final`` reuses.
        """
        mlflow.set_experiment(self.cfg.experiment_cv)

        x, y = self.cfg.load_data(split="train")
        n_splits = self.cfg.n_splits
        groups = self.cfg.cv_groups()
        grid = list(ParameterGrid(self.param_grid)) if self.param_grid else [{}]
        if self.cfg.fast:
            n_splits = min(n_splits, FAST_N_SPLITS)
            if len(grid) > FAST_MAX_GRID:
                picks = np.linspace(0, len(grid) - 1, FAST_MAX_GRID).round().astype(int)
                grid = [grid[i] for i in picks]
            logger.info("Fast mode: %d CV folds, %d grid point(s) per strategy.", n_splits, len(grid))
        folds = self._cv_splits(x, y, groups, n_splits)
        use_log_loss = self.cfg.selection_objective == "log_loss"
        two_stage = self.cfg.search_mode == "two_stage"
        default_point = self._default_point(grid) if two_stage else None
        if two_stage:
            total_fits = (len(self.cv_strategies) + len(grid) - 1) * n_splits
        else:
            total_fits = len(self.cv_strategies) * len(grid) * n_splits
        scores: dict[tuple[str, int], float] = {}
        plan = self._search_plan(grid, default_point, scores)
        logger.info("%s CV: %d fits.", self.model_type, total_fits)
        # tqdm no-ops pbar.update() (and leaves pbar.n at 0) when disable=True,
        # which is the case here whenever this runs unattended, so the
        # heartbeat log below tracks the fit count itself and does not read it
        # back from pbar.n.
        fits_done = 0

        with tqdm(total=total_fits, desc=f"{self.model_type} CV", unit="fit", disable=bar_disabled()) as pbar:
            for strategy_name, grid_params in plan:
                strategy = self.cv_strategies[strategy_name]
                run_name = f"{self.model_type}_{strategy_name}_{grid_params}"
                with mlflow.start_run(run_name=run_name):
                    mlflow.log_param("model_type", self.model_type)
                    mlflow.log_param("strategy", strategy_name)
                    mlflow.log_params(grid_params)

                    f1_scores: list[float] = []
                    acc_scores: list[float] = []
                    f1_per_class_folds: list[np.ndarray] = []
                    best_iters: list[int] = []
                    loss_scores: list[float] = []

                    use_cost_weight = strategy.get("use_cost_weight", False)

                    for fold, (tr_idx, val_idx) in enumerate(folds, start=1):
                        x_train, x_val = x.iloc[tr_idx], x.iloc[val_idx]
                        y_train, y_val = y.iloc[tr_idx], y.iloc[val_idx]

                        if use_cost_weight and self.cfg.cost_matrix is not None:
                            class_weight = self.cfg.cost_matrix.class_weights(
                                self.cfg.class_names  # type: ignore[arg-type]
                            )
                        elif strategy["use_class_weight"]:
                            class_weight = self.class_weights(y_train)
                        else:
                            class_weight = None

                        model = self.build_model(grid_params, class_weight=class_weight)

                        pbar.set_postfix(
                            strategy=strategy_name,
                            fold=f"{fold}/{n_splits}",
                            status="fitting",
                        )
                        fitted_model, f1, acc, f1_per_class = self._fit_fold(
                            x_train,
                            y_train,
                            x_val,
                            y_val,
                            model,
                            resampler=strategy["resampler"],
                            use_class_weight=strategy["use_class_weight"],
                            use_cost_weight=use_cost_weight,
                        )

                        mlflow.log_metric(f"f1_macro_fold_{fold}", f1)
                        mlflow.log_metric(f"accuracy_fold_{fold}", acc)
                        if use_log_loss:
                            fold_loss = log_loss_of(
                                self._full_proba(fitted_model, x_val), y_val.to_numpy())
                            loss_scores.append(fold_loss)
                            mlflow.log_metric(f"log_loss_fold_{fold}", fold_loss)
                        for cls_idx, cls_f1 in enumerate(f1_per_class):
                            mlflow.log_metric(f"f1_class{cls_idx}_fold_{fold}", float(cls_f1))

                        if (
                            hasattr(fitted_model, "best_iteration_")
                            and fitted_model.best_iteration_ is not None
                        ):
                            best_iters.append(int(fitted_model.best_iteration_))

                        f1_scores.append(f1)
                        acc_scores.append(acc)
                        f1_per_class_folds.append(f1_per_class)

                        pbar.set_postfix(
                            strategy=strategy_name,
                            fold=f"{fold}/{n_splits}",
                            f1=f"{f1:.3f}",
                        )
                        pbar.update(1)
                        fits_done += 1

                    if best_iters:
                        mlflow.log_metric(
                            "mean_best_iteration",
                            int(round(np.mean(best_iters))) + 1,
                        )

                    mlflow.log_metric("mean_f1_macro", float(np.mean(f1_scores)))
                    mlflow.log_metric("std_f1_macro", float(np.std(f1_scores)))
                    mlflow.log_metric("mean_acc", float(np.mean(acc_scores)))
                    scores[(strategy_name, self._grid_index(grid, default_point, grid_params))] = float(
                        np.mean(loss_scores) if use_log_loss else np.mean(f1_scores))
                    if use_log_loss:
                        mlflow.log_metric("mean_log_loss", float(np.mean(loss_scores)))
                    # tqdm's own CV bar (pbar above) is disabled outside a
                    # real terminal (see progress.bar_disabled), this is
                    # the periodic, single-line progress marker for
                    # unattended runs, showing which combo just finished
                    # and the grid search's overall position.
                    logger.info(
                        "  [%s] %s %s: mean_f1_macro=%.4f (%d/%d fits done)",
                        self.model_type, strategy_name, grid_params,
                        float(np.mean(f1_scores)), fits_done, total_fits,
                    )
                    if f1_per_class_folds:
                        mean_per_class = np.mean(f1_per_class_folds, axis=0)
                        for cls_idx, cls_mean in enumerate(mean_per_class):
                            mlflow.log_metric(f"mean_f1_class{cls_idx}", float(cls_mean))

    # ------------------------------------------------------------------
    # Stage 2: final refit on full training data
    # ------------------------------------------------------------------

    def run_final(self) -> Path:
        """Refit the best CV configuration and tune per-class thresholds.

        Picks the best CV run (optionally from a separate hyperparameter
        database), fits a model on the training data and tunes thresholds on
        the validation split, or on a stratified 20% holdout of train when no
        validation split is configured. Then refits on the full training set,
        saves the model and thresholds, and logs them to MLflow.

        Returns:
            Path to the saved final model.
        """
        mlflow.set_experiment(self.cfg.experiment_cv)

        x, y = self.cfg.load_data(split="train")

        # Hyperparameters normally come from this experiment's own CV run
        # (self.cfg.experiment_cv, in this experiment's own MLflow db). When
        # mlflow.hyperparam_db_path (config.yaml) is set, look them up in a
        # different experiment's db instead, e.g. a small, fast "hp_search"
        # dataset whose CV results are shared across several full-size
        # experiments, then switch the tracking URI back before any further
        # MLflow calls in this method, which must log to this experiment's
        # own db.
        if self.cfg.hyperparam_tracking_uri:
            mlflow.set_tracking_uri(self.cfg.hyperparam_tracking_uri)
            hp_experiment = self.cfg.hyperparam_experiment_cv or self.cfg.experiment_cv
            mlflow.set_experiment(hp_experiment)
            best_run = get_best_run(hp_experiment, self.model_type, *self.cfg.selection_metric)
            mlflow.set_tracking_uri(self.cfg.mlflow_tracking_uri)
            mlflow.set_experiment(self.cfg.experiment_cv)
        else:
            best_run = get_best_run(self.cfg.experiment_cv, self.model_type, *self.cfg.selection_metric)
        _raw = best_run.get("metrics.mean_best_iteration")
        self._final_n_estimators: int | None = int(_raw) if _raw is not None else None
        if isinstance(self.param_grid, dict):
            _allowed = set(self.param_grid.keys())
        else:
            _allowed = {k for d in self.param_grid for k in d}
        best_params = extract_params(best_run, allowed_keys=_allowed)
        best_params = cast_params(best_params)

        strategy_name = best_run.get("params.strategy", "baseline")
        strategy = self.cv_strategies.get(
            strategy_name, {"resampler": None, "use_class_weight": False}
        )
        resampler = strategy["resampler"]
        use_class_weight = strategy["use_class_weight"]
        use_cost_weight = strategy.get("use_cost_weight", False)
        logger.info(
            "Best CV strategy for %s: '%s' (resampler=%s, class_weight=%s)",
            self.model_type, strategy_name, resampler, use_class_weight,
        )

        # --- Threshold calibration: on the explicit val split when
        # configured (dataset.val_path in config.yaml, see
        # dataset_prep.splitting's per-dataset 3-way split), else on a
        # stratified 20% holdout of train (the historical behavior) ---
        if self.cfg.val_path is not None:
            x_fit, y_fit = x, y
            x_cal, y_cal = self.cfg.load_data(split="val")
        else:
            x_fit, x_cal, y_fit, y_cal = train_test_split(
                x, y, test_size=0.2, stratify=y, random_state=self.cfg.random_state
            )
        cfg = self.cfg
        need_oof = cfg.calibration_method != "none" or (
            cfg.decision_rule_enabled and cfg.divisor_fit_on == "out_of_fold")
        calibrator = None
        oof = None
        if need_oof:
            groups = cfg.cv_groups()
            oof = self._oof_probabilities(x, y, groups, best_params, strategy_name)
            y_arr = y.to_numpy()
            report = {"before": reliability_metrics(oof, y_arr, cfg.class_names)}
            calibrator = choose_calibrator(oof, y_arr, cfg.calibration_method)
            report["calibrator"] = calibrator
            if calibrator is not None:
                report["after"] = reliability_metrics(apply_calibrator(oof, calibrator), y_arr, cfg.class_names)
                logger.info("Calibration for %s: %s, out-of-fold log loss %.4f to %.4f.",
                            self.model_type, calibrator["kind"], calibrator["log_loss_before"],
                            calibrator["log_loss"])
            (self.work_dir / f"calibration_report_{self.model_type}.json").write_text(
                json.dumps(report, indent=2))
        save_train_prior(
            self.work_dir / f"class_prior_{self.model_type}.json",
            cfg.class_names, training_shares(y, len(cfg.class_names)))  # type: ignore[arg-type]
        # Always written, so a stale calibrator from an earlier run is never applied.
        save_calibrator(self._calibrator_path(), calibrator)

        if not cfg.decision_rule_enabled:
            np.save(self._thresholds_path(), np.ones(len(cfg.class_names)))  # type: ignore[arg-type]
        elif cfg.divisor_fit_on == "out_of_fold":
            cost_matrix = (
                cfg.cost_matrix.build_matrix(cfg.class_names)  # type: ignore[arg-type]
                if cfg.cost_matrix is not None and cfg.calibration_objective != "f1_macro" else None
            )
            thresholds = fit_divisors(oof, y.to_numpy(), cost_matrix)
            np.save(self._thresholds_path(), thresholds)
            logger.info("Divisors for %s from out-of-fold predictions: %s", self.model_type, np.round(thresholds, 4))
        else:
            x_fit_res, y_fit_res = self._apply_resampler(x_fit, y_fit, resampler)

            if use_cost_weight and self.cfg.cost_matrix is not None:
                cw_cal = self.cfg.cost_matrix.class_weights(self.cfg.class_names)  # type: ignore[arg-type]
            elif use_class_weight:
                cw_cal = self.class_weights(y_fit_res)
            else:
                cw_cal = None

            cal_model = self.build_final_model(best_params, class_weight=cw_cal)
            cal_fit_kwargs: dict[str, Any] = {}
            if use_cost_weight and self.cfg.cost_matrix is not None:
                w = self.sample_weight_for(y_fit_res, cw_cal)
                if w is not None:
                    cal_fit_kwargs["sample_weight"] = w
            elif use_class_weight:
                w = self.sample_weight_for(y_fit_res)
                if w is not None:
                    cal_fit_kwargs["sample_weight"] = w
            cal_model.fit(x_fit_res, y_fit_res, **cal_fit_kwargs)

            if hasattr(cal_model, "predict_proba"):
                thresholds = self._optimize_thresholds(cal_model, x_cal, y_cal)
                np.save(self._thresholds_path(), thresholds)
                logger.info(
                    "Calibrated thresholds for %s: %s",
                    self.model_type, np.round(thresholds, 4),
                )

        # --- Final refit on ALL training data ---
        x_res, y_res = self._apply_resampler(x, y, resampler)

        if use_cost_weight and self.cfg.cost_matrix is not None:
            class_weight = self.cfg.cost_matrix.class_weights(self.cfg.class_names)  # type: ignore[arg-type]
        elif use_class_weight:
            class_weight = self.class_weights(y_res)
        else:
            class_weight = None

        model = self.build_final_model(best_params, class_weight=class_weight)

        fit_kwargs: dict[str, Any] = {}
        if use_cost_weight and self.cfg.cost_matrix is not None:
            weights = self.sample_weight_for(y_res, class_weight)
            if weights is not None:
                fit_kwargs["sample_weight"] = weights
        elif use_class_weight:
            weights = self.sample_weight_for(y_res)
            if weights is not None:
                fit_kwargs["sample_weight"] = weights

        model.fit(x_res, y_res, **fit_kwargs)

        model_path = self._model_final_path()
        joblib.dump(model, model_path, compress=3)  # compressed: forests shrink several-fold

        with mlflow.start_run(
            run_name=f"final_model_{self.model_type}",
            tags={"model_type": self.model_type, "stage": "final"},
        ):
            mlflow.log_params(best_params)
            mlflow.log_param("model_type", self.model_type)
            mlflow.log_param("strategy", strategy_name)
            mlflow.log_param("resampler", resampler or "none")
            mlflow.log_param("use_class_weight", use_class_weight)
            mlflow.log_param("parent_cv_run", best_run["run_id"])
            if self._final_n_estimators is not None:
                mlflow.log_param("final_n_estimators", self._final_n_estimators)
            mlflow.set_tag("parent_cv_run", best_run["run_id"])
            mlflow.log_artifact(str(model_path))
            if self._thresholds_path().exists():
                mlflow.log_artifact(str(self._thresholds_path()))
            if self._calibrator_path().exists():
                mlflow.log_artifact(str(self._calibrator_path()))

        return model_path

    # ------------------------------------------------------------------
    # Stage 3: test (labeled test set, this IS your held-out evaluation)
    # ------------------------------------------------------------------

    def run_test(self) -> dict[str, float]:
        """Evaluate the final model on the labeled test split.

        Applies the tuned thresholds when available, writes the confusion
        matrix, classification report and optional per-group breakdown to
        ``work_dir``, and logs the metrics to MLflow.

        Returns:
            Mapping with ``macro_f1``, ``accuracy``, ``cohen_kappa``,
            ``tss_macro`` and one ``f1_class_<label>`` entry per class.
        """
        mlflow.set_experiment(self.cfg.experiment_final)

        model = joblib.load(self._model_final_path())
        x_test, y_test = self.cfg.load_data(split="test")

        thresholds_path = self._thresholds_path()
        test_proba = None
        if hasattr(model, "predict_proba"):
            raw_proba = model.predict_proba(x_test)
            test_proba = apply_calibrator(raw_proba, load_calibrator(self._calibrator_path()))
        if thresholds_path.exists() and test_proba is not None:
            thresholds = np.load(thresholds_path)
            y_pred = (raw_proba / thresholds).argmax(axis=1)
            logger.info(
                "Applied calibrated thresholds for %s: %s",
                self.model_type, np.round(thresholds, 4),
            )
        else:
            y_pred = model.predict(x_test)

        # Every class code, even one missing from this particular y_test/y_pred,
        # so labels/target_names always line up (report.py always shows
        # "name (code)", never a bare int, see ExperimentConfig.display_names).
        all_codes = list(range(len(self.cfg.class_names)))  # type: ignore[arg-type]
        display_names = self.cfg.display_names

        report = classification_report(
            y_test, y_pred, labels=all_codes, target_names=display_names, zero_division=0,
        )
        macro_f1 = f1_score(y_test, y_pred, average="macro")
        accuracy = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred, labels=all_codes)
        # Cohen's kappa and TSS: chance-corrected agreement between this
        # model's predictions and ground truth (unlike Fleiss' kappa
        # elsewhere in this codebase, which measures agreement *among*
        # several models). Reported for comparability with the remote-sensing
        # building-classification literature, which typically reports overall
        # accuracy + kappa + TSS, not macro F1.
        cohen_kappa = cohen_kappa_score(y_test, y_pred, labels=all_codes)
        tss_macro = _macro_true_skill_statistic(cm)

        # Per-class F1: index i corresponds to cfg.inverse_label(i).
        f1_per_class = f1_score(y_test, y_pred, average=None, labels=all_codes)
        per_class_metrics = {
            f"f1_class_{self.cfg.inverse_label(i)}": float(f)
            for i, f in enumerate(f1_per_class)
        }

        logger.info("Classification report for %s:\n%s", self.model_type, report)

        reliability: dict[str, Any] | None = None
        if self.cfg.reliability and test_proba is not None:
            reliability = reliability_metrics(test_proba, np.asarray(y_test), self.cfg.class_names)
            (self.work_dir / "reliability_test.json").write_text(json.dumps(reliability, indent=2))
            logger.info("Reliability for %s: log loss %.4f, Brier %.4f, ECE %.4f.", self.model_type,
                        reliability["log_loss"], reliability["brier_multiclass"], reliability["ece_top_label"])

        cm_path = self.work_dir / "confusion_matrix_test.csv"
        report_path = self.work_dir / "classification_report_test.txt"
        pd.DataFrame(cm, index=display_names, columns=display_names).to_csv(cm_path)
        report_path.write_text(report)

        group_path: Path | None = None
        group_breakdown = self._group_breakdown(y_test, y_pred)
        if group_breakdown is not None:
            group_path = self.work_dir / "group_f1_test.csv"
            group_breakdown.to_csv(group_path, index=False)
            logger.info(
                "Per-group test breakdown for %s:\n%s",
                self.model_type, group_breakdown.to_string(index=False),
            )

        with mlflow.start_run(
            run_name=f"test_{self.model_type}",
            tags={"model_type": self.model_type, "stage": "test"},
        ):
            mlflow.log_param("model_type", self.model_type)
            mlflow.log_metric("test_macro_f1", macro_f1)
            mlflow.log_metric("test_accuracy", accuracy)
            mlflow.log_metric("test_cohen_kappa", cohen_kappa)
            mlflow.log_metric("test_tss_macro", tss_macro)
            for key, val in per_class_metrics.items():
                mlflow.log_metric(key, val)
            if reliability is not None:
                mlflow.log_metric("test_log_loss", reliability["log_loss"])
                mlflow.log_metric("test_brier", reliability["brier_multiclass"])
                mlflow.log_metric("test_ece_top_label", reliability["ece_top_label"])
            mlflow.log_artifact(str(cm_path))
            mlflow.log_text(report, "classification_report_test.txt")
            if group_path is not None:
                mlflow.log_artifact(str(group_path))

        return {
            "macro_f1": macro_f1, "accuracy": accuracy,
            "cohen_kappa": cohen_kappa, "tss_macro": tss_macro,
            **per_class_metrics,
            **({"log_loss": reliability["log_loss"], "brier": reliability["brier_multiclass"],
                "ece_top_label": reliability["ece_top_label"]} if reliability else {}),
        }

    def _group_breakdown(
        self, y_test: pd.Series, y_pred: np.ndarray
    ) -> pd.DataFrame | None:
        """Compute macro F1 and accuracy per group value (e.g. city) on test.

        Group values are read from ``cfg.test_gpkg``, which must have the same
        rows as the test split.

        Args:
            y_test: True test labels.
            y_pred: Predicted test labels.

        Returns:
            One row per group value with columns ``group_column``,
            ``group_value``, ``n``, ``macro_f1`` and ``accuracy``, or None when
            no groups are configured or the file cannot be used.
        """
        if self.cfg.test_gpkg is None or not self.cfg.group_columns:
            return None
        try:
            import geopandas as gpd

            gdf = gpd.read_file(self.cfg.test_gpkg)
        except Exception:  # noqa: BLE001 - breakdown is auxiliary, never fail the test stage
            logger.warning(
                "Could not read %s; skipping per-group test breakdown.",
                self.cfg.test_gpkg, exc_info=True,
            )
            return None

        cols = [c for c in self.cfg.group_columns if c in gdf.columns]
        if not cols:
            return None
        if len(gdf) != len(y_test):
            logger.warning(
                "test_gpkg has %d rows but the test split has %d; "
                "skipping per-group test breakdown.",
                len(gdf), len(y_test),
            )
            return None

        df = pd.DataFrame({col: gdf[col].to_numpy() for col in cols})
        df["y_true"] = np.asarray(y_test)
        df["y_pred"] = y_pred
        rows = []
        for col in cols:
            for value, g in df.groupby(col, dropna=False):
                rows.append({
                    "group_column": col,
                    "group_value": value,
                    "n": len(g),
                    "macro_f1": f1_score(
                        g["y_true"], g["y_pred"], average="macro", zero_division=0
                    ),
                    "accuracy": accuracy_score(g["y_true"], g["y_pred"]),
                })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Convenience: run every stage in order
    # ------------------------------------------------------------------
