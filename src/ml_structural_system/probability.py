"""Class probability tools: decision divisors, calibration, reliability and uncertainty.

All functions work on arrays of class probabilities with one column per class
code. They do not depend on a model, so the same code serves training,
testing and prediction.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import f1_score

EPS = 1e-9
CALIBRATION_METHODS = ("temperature", "temperature_bias", "vector")
DIVISOR_GRID = np.exp(np.linspace(np.log(0.05), np.log(5.0), 120))


def fit_divisors(
    proba: np.ndarray,
    y: np.ndarray,
    cost_matrix: np.ndarray | None = None,
    passes: int = 2,
) -> np.ndarray:
    """Fit one probability divisor per class by coordinate descent.

    Predictions are ``argmax(proba / divisors)``. Each divisor is searched on a
    log grid from 0.05 to 5 and the objective is macro F1, or the mean cost
    when ``cost_matrix`` is given.

    Args:
        proba: Probabilities, shape ``(n, n_classes)``.
        y: True class codes.
        cost_matrix: Optional ``cost[true, predicted]`` matrix to minimise.
        passes: Number of coordinate descent passes.

    Returns:
        One divisor per class.
    """
    y = np.asarray(y)

    def score(t: np.ndarray) -> float:
        pred = (proba / t).argmax(axis=1)
        if cost_matrix is not None:
            return float(cost_matrix[y, pred].mean())
        return -float(f1_score(y, pred, average="macro", zero_division=0))

    divisors = np.ones(proba.shape[1])
    for _ in range(passes):
        for k in range(proba.shape[1]):
            best_t, best_s = divisors[k], score(divisors)
            for t in DIVISOR_GRID:
                trial = divisors.copy()
                trial[k] = t
                s = score(trial)
                if s < best_s:
                    best_s, best_t = s, t
            divisors[k] = best_t
    return divisors


def log_loss_of(proba: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log probability of the true class."""
    y = np.asarray(y)
    return float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1.0))))


def _logit(proba: np.ndarray) -> np.ndarray:
    return np.log(np.clip(proba, EPS, 1.0))


def _apply(logp: np.ndarray, scale: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return softmax(logp * scale + bias, axis=1)


def fit_calibrator(proba: np.ndarray, y: np.ndarray, kind: str) -> dict[str, Any]:
    """Fit a calibrator on out-of-fold probabilities by minimising log loss.

    Args:
        proba: Out-of-fold probabilities, shape ``(n, n_classes)``.
        y: True class codes.
        kind: ``temperature`` (one scale), ``temperature_bias`` (one scale and
            a bias per class) or ``vector`` (a scale and a bias per class).

    Returns:
        A JSON-ready dict with ``kind``, ``scale`` and ``bias`` (one value per
        class) and the fitted ``log_loss``.
    """
    if kind not in CALIBRATION_METHODS:
        raise ValueError(f"Unknown calibration {kind!r}. Choose one of {CALIBRATION_METHODS}.")
    y = np.asarray(y)
    logp = _logit(proba)
    k = proba.shape[1]

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if kind == "temperature":
            return np.full(k, np.exp(-theta[0])), np.zeros(k)
        bias = np.r_[0.0, theta[1:k]]
        if kind == "temperature_bias":
            return np.full(k, np.exp(-theta[0])), bias
        return np.exp(theta[k:2 * k]), bias

    n_params = 1 if kind == "temperature" else (k if kind == "temperature_bias" else 2 * k)
    theta0 = np.zeros(n_params)

    def loss(theta: np.ndarray) -> float:
        return log_loss_of(_apply(logp, *unpack(theta)), y)

    result = minimize(loss, theta0, method="L-BFGS-B")
    scale, bias = unpack(result.x)
    return {"kind": kind, "scale": scale.tolist(), "bias": bias.tolist(), "log_loss": float(result.fun)}


def choose_calibrator(proba: np.ndarray, y: np.ndarray, method: str) -> dict[str, Any] | None:
    """Return the calibrator for ``method``.

    Args:
        proba: Out-of-fold probabilities.
        y: True class codes.
        method: ``none``, one of the calibration kinds, or ``auto`` to pick
            the kind with the lowest out-of-fold log loss.

    Returns:
        The calibrator dict, or None for ``none``. It also holds
        ``log_loss_before`` and, for ``auto``, ``candidates``.
    """
    if method == "none":
        return None
    kinds = CALIBRATION_METHODS if method == "auto" else (method,)
    fits = {kind: fit_calibrator(proba, y, kind) for kind in kinds}
    best = min(fits.values(), key=lambda c: c["log_loss"])
    best = dict(best)
    best["log_loss_before"] = log_loss_of(proba, y)
    if method == "auto":
        best["candidates"] = {kind: fit["log_loss"] for kind, fit in fits.items()}
    return best


def apply_calibrator(proba: np.ndarray, calibrator: dict[str, Any] | None) -> np.ndarray:
    """Apply a calibrator from :func:`fit_calibrator`. None returns ``proba`` unchanged."""
    if calibrator is None:
        return proba
    return _apply(_logit(proba), np.asarray(calibrator["scale"]), np.asarray(calibrator["bias"]))


def save_calibrator(path: Path, calibrator: dict[str, Any]) -> None:
    """Write a calibrator as JSON."""
    Path(path).write_text(json.dumps(calibrator, indent=2))


def load_calibrator(path: Path) -> dict[str, Any] | None:
    """Read a calibrator JSON file, or return None when it does not exist."""
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def reliability(conf: np.ndarray, hit: np.ndarray, bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    """Expected calibration error and reliability bins over equal width bins."""
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            rows.append({"bin": [float(lo), float(hi)], "mean_confidence": float(conf[m].mean()),
                         "observed_frequency": float(hit[m].mean()), "count": int(m.sum())})
            ece += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(ece), rows


def reliability_metrics(proba: np.ndarray, y: np.ndarray, class_names: list[str] | None = None) -> dict[str, Any]:
    """Log loss, multiclass Brier score and ECE (top label and per class).

    Args:
        proba: Probabilities, shape ``(n, n_classes)``. Rows should sum to 1.
        y: True class codes.
        class_names: Names used as keys of the per class entries. Defaults to
            the class codes as strings.

    Returns:
        A JSON-ready dict.
    """
    y = np.asarray(y)
    k = proba.shape[1]
    names = class_names or [str(i) for i in range(k)]
    onehot = np.eye(k)[y]
    pred = proba.argmax(axis=1)
    ece_top, rel_top = reliability(proba.max(axis=1), (pred == y).astype(float))
    ece_class = {}
    for j, name in enumerate(names):
        ece_class[name], _ = reliability(proba[:, j], onehot[:, j])
    return {
        "n": int(len(y)),
        "log_loss": log_loss_of(proba, y),
        "brier_multiclass": float(np.mean(np.sum((proba - onehot) ** 2, axis=1))),
        "ece_top_label": ece_top,
        "reliability_top_label": rel_top,
        "ece_per_class": ece_class,
    }


def uncertainty(proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return normalised entropy and the top-two margin of each row.

    The entropy is divided by the log of the number of classes, so it lies in
    [0, 1]. The margin is the largest probability minus the second largest.
    """
    p = proba / np.clip(proba.sum(axis=1, keepdims=True), EPS, None)
    k = p.shape[1]
    entropy = -(p * np.log(np.clip(p, EPS, 1.0))).sum(axis=1) / np.log(k)
    top2 = np.sort(p, axis=1)[:, -2:]
    return entropy, top2[:, 1] - top2[:, 0]


def decision_proba(proba: np.ndarray, calibrator: dict[str, Any] | None, divisors: np.ndarray | None) -> np.ndarray:
    """Calibrate ``proba`` and divide by the class divisors. Argmax gives the label."""
    out = apply_calibrator(proba, calibrator)
    return out / divisors if divisors is not None else out
