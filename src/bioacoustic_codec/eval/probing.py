"""Linear probes on clip-level features, with a shuffled-label control and bootstrap intervals.

A probe is trained on train-site clips, its regularisation is chosen on val-site clips,
and it is scored on test-site clips. Intervals resample recording files within each
label, so that clips of one file stay together.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

Features = npt.NDArray[np.floating]
Labels = npt.NDArray[np.str_]
Score = Callable[[Labels, npt.NDArray[np.float64]], float]

STRENGTHS = (0.01, 0.1, 1.0, 10.0)


def macro_auc(y: Labels, proba: npt.NDArray[np.float64], classes: Sequence[str]) -> float:
    """Mean one-vs-rest AUC over the classes present in ``y`` (a split may lack a class)."""
    scores = []
    for k, name in enumerate(classes):
        positive = y == name
        if positive.any() and not positive.all():
            scores.append(float(roc_auc_score(positive, proba[:, k])))
    if not scores:
        raise ValueError("no class with both positive and negative examples")
    return float(np.mean(scores))


def balanced_accuracy(y: Labels, proba: npt.NDArray[np.float64], classes: Sequence[str]) -> float:
    predicted = np.asarray(classes)[proba.argmax(axis=1)]
    return float(balanced_accuracy_score(y, predicted))


@dataclass(frozen=True)
class Probe:
    model: Pipeline
    classes: tuple[str, ...]
    strength: float
    val_auc: float

    def proba(self, x: Features) -> npt.NDArray[np.float64]:
        return np.asarray(self.model.predict_proba(x), dtype=np.float64)


def fit_probe(
    x_train: Features,
    y_train: Labels,
    x_val: Features,
    y_val: Labels,
    strengths: Sequence[float] = STRENGTHS,
    seed: int = 0,
) -> Probe:
    """Standardised, class-weighted logistic regression; L2 strength chosen on val by macro AUC.

    The strengths are fitted from the most to the least regularised, each starting from the
    previous solution (warm start). The problem is convex, so the solution is the same; it is
    only reached in fewer iterations.
    """
    best: Probe | None = None
    scaler = StandardScaler().fit(x_train)
    z_train = scaler.transform(x_train)
    lr = LogisticRegression(
        class_weight="balanced", max_iter=2000, random_state=seed, warm_start=True
    )
    for c in sorted(strengths):
        lr.set_params(C=c)
        lr.fit(z_train, y_train)
        model = make_pipeline(scaler, copy.deepcopy(lr))
        classes = tuple(str(k) for k in model.classes_)
        proba = np.asarray(model.predict_proba(x_val), dtype=np.float64)
        candidate = Probe(model, classes, c, macro_auc(y_val, proba, classes))
        if best is None or candidate.val_auc > best.val_auc:
            best = candidate
    if best is None:
        raise ValueError("no regularisation strength given")
    return best


def fit_shuffled(
    x_train: Features, y_train: Labels, x_val: Features, y_val: Labels, seed: int = 0
) -> Probe:
    """Chance control: the same probe trained on permuted training labels."""
    permuted = np.random.default_rng(seed).permutation(y_train)
    return fit_probe(x_train, permuted, x_val, y_val, seed=seed)


def bootstrap_indices(
    y: Labels, groups: npt.NDArray[np.str_], resamples: int, seed: int = 0
) -> Iterator[npt.NDArray[np.intp]]:
    """Index resamples: within each label, files are drawn with replacement."""
    rng = np.random.default_rng(seed)
    strata = []
    for label in np.unique(y):
        members = np.flatnonzero(y == label)
        files = np.unique(groups[members])
        strata.append([members[groups[members] == f] for f in files])
    for _ in range(resamples):
        parts: list[npt.NDArray[np.intp]] = []
        for by_file in strata:
            drawn = rng.integers(0, len(by_file), size=len(by_file))
            parts.extend(by_file[i] for i in drawn)
        yield np.concatenate(parts)


@dataclass(frozen=True)
class Interval:
    value: float
    low: float
    high: float


def interval(
    score: Score,
    y: Labels,
    proba: npt.NDArray[np.float64],
    groups: npt.NDArray[np.str_],
    resamples: int = 2000,
    seed: int = 0,
) -> Interval:
    """Score on the full set with a 95 % percentile bootstrap interval."""
    draws = [score(y[i], proba[i]) for i in bootstrap_indices(y, groups, resamples, seed)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return Interval(score(y, proba), float(low), float(high))


def paired_difference(
    score: Score,
    y: Labels,
    proba_a: npt.NDArray[np.float64],
    proba_b: npt.NDArray[np.float64],
    groups: npt.NDArray[np.str_],
    resamples: int = 2000,
    seed: int = 0,
) -> Interval:
    """``score(a) - score(b)`` with a paired interval: both systems see the same resamples."""
    draws = [
        score(y[i], proba_a[i]) - score(y[i], proba_b[i])
        for i in bootstrap_indices(y, groups, resamples, seed)
    ]
    low, high = np.percentile(draws, [2.5, 97.5])
    return Interval(score(y, proba_a) - score(y, proba_b), float(low), float(high))
