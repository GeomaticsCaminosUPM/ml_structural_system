"""Name the data modes of ``preprocessing.data`` and reject contradictory options.

Modes A to D describe how labelled rows reach train, validation and test.
Mode E holds unlabelled rows of the passed files out and predicts them at the
end. Mode F is ``predict()`` on a new file.
"""

from __future__ import annotations

from ..exceptions import ConfigError
from .config import PreprocessingConfig

MODE_TEXT = {
    "A": "separate train, test and validation files",
    "B": "separate train and test files, no validation split",
    "C": "one labelled file split by fractions",
    "D": "train file, test and/or validation split taken from it",
}


def detect_mode(cfg: PreprocessingConfig) -> str:
    """Return the mode letter (A to D) of the data options.

    Raises:
        ConfigError: If the options are missing or contradict each other.
    """
    has_train, has_test = cfg.train_source is not None, cfg.test_source is not None
    if cfg.source is not None and (has_train or has_test or cfg.val_source is not None):
        raise ConfigError(
            "preprocessing.data: 'source' (one file split by fractions) cannot be combined with "
            "train_source, test_source or val_source. Use one or the other."
        )
    if has_test and not has_train:
        raise ConfigError("preprocessing.data: test_source needs train_source.")
    if cfg.val_source is not None and not has_train:
        raise ConfigError("preprocessing.data: val_source needs train_source.")
    if cfg.source is None and not has_train:
        raise ConfigError(
            "preprocessing.data must set 'source' (one file) or 'train_source' "
            "(plus optional test_source and val_source)."
        )
    if has_test and cfg.test_size_given and cfg.test_size > 0:
        raise ConfigError(
            f"preprocessing.data: test_source is set but test_size is {cfg.test_size}. "
            "Remove test_size or set it to 0."
        )
    if cfg.val_source is not None and cfg.val_size_given and cfg.val_size:
        raise ConfigError(
            f"preprocessing.data: val_source is set but val_size is {cfg.val_size}. "
            "Remove val_size or set it to 0."
        )
    _check_sizes(cfg, has_test)

    if has_test:
        return "A" if cfg.val_source is not None else "B"
    return "C" if cfg.source is not None else "D"


def _check_sizes(cfg: PreprocessingConfig, has_test: bool) -> None:
    """Check that train, validation and test fractions add up to 1 when train_size is set."""
    if cfg.train_size is None:
        return
    if has_test or cfg.val_source is not None:
        raise ConfigError(
            "preprocessing.data: train_size only applies when test and validation rows are "
            "taken from the train file. Remove it when test_source or val_source is set."
        )
    test = cfg.test_size if cfg.test_size_given else 0.0
    val = cfg.val_size or 0.0
    total = cfg.train_size + test + val
    if abs(total - 1.0) > 1e-6:
        raise ConfigError(
            f"preprocessing.data: train_size ({cfg.train_size}) + val_size ({val}) + "
            f"test_size ({test}) = {total:g}, but they must add up to 1."
        )


def describe_mode(cfg: PreprocessingConfig) -> str:
    """Return a one-line description of the chosen mode and its sizes."""
    mode = detect_mode(cfg)
    line = f"Data mode {mode}: {MODE_TEXT[mode]}"
    if mode in ("C", "D"):
        val = cfg.val_size or 0.0
        test = cfg.test_size
        train = cfg.train_size if cfg.train_size is not None else 1 - test - val
        line += f" (train {train:.0%}, val {val:.0%}, test {test:.0%}, seed {cfg.seed}, stratified by label)"
    elif mode == "B" and cfg.val_size:
        line += f" (val {cfg.val_size:.0%} taken from train)"
    return line
