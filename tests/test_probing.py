from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from bioacoustic_codec.eval.probing import (
    balanced_accuracy,
    bootstrap_indices,
    fit_probe,
    fit_shuffled,
    interval,
    macro_auc,
    paired_difference,
)

CLASSES = ("a", "b", "c")


def _data(n: int, seed: int, spread: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.array(CLASSES)[rng.integers(0, 3, size=n)]
    centres = {"a": (3.0, 0.0), "b": (-3.0, 0.0), "c": (0.0, 3.0)}
    x = np.array([centres[k] for k in y]) + spread * rng.standard_normal((n, 2))
    x = np.hstack([x, rng.standard_normal((n, 6))])  # uninformative dimensions
    files = np.array([f"{k}_{i % 12}" for i, k in enumerate(y)])
    return x, y, files


def test_probe_learns_separable_classes() -> None:
    xt, yt, _ = _data(600, 0)
    xv, yv, _ = _data(300, 1)
    xs, ys, _ = _data(300, 2)
    probe = fit_probe(xt, yt, xv, yv)
    assert probe.classes == CLASSES
    assert probe.strength in (0.01, 0.1, 1.0, 10.0)
    proba = probe.proba(xs)
    assert macro_auc(ys, proba, probe.classes) > 0.97
    assert balanced_accuracy(ys, proba, probe.classes) > 0.9


def test_shuffled_labels_sit_at_chance() -> None:
    xt, yt, _ = _data(600, 0)
    xv, yv, _ = _data(300, 1)
    xs, ys, _ = _data(600, 2)
    aucs = [
        macro_auc(ys, fit_shuffled(xt, yt, xv, yv, seed=s).proba(xs), CLASSES) for s in range(5)
    ]
    assert np.mean(aucs) == pytest.approx(0.5, abs=0.12)


def test_macro_auc_skips_absent_classes() -> None:
    y = np.array(["a", "a", "b", "b"])
    proba = np.array([[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.1, 0.8, 0.1]])
    assert macro_auc(y, proba, CLASSES) == 1.0
    with pytest.raises(ValueError, match="no class"):
        macro_auc(np.array(["a", "a"]), proba[:2], CLASSES)
    with pytest.raises(ValueError, match="no regularisation"):
        fit_probe(proba, y, proba, y, strengths=())


def test_bootstrap_keeps_files_together_and_labels_balanced() -> None:
    _, y, files = _data(300, 3)
    for idx in bootstrap_indices(y, files, 20, seed=1):
        counts = {k: int((y[idx] == k).sum()) for k in CLASSES}
        assert all(v > 0 for v in counts.values())
        for f in np.unique(files[idx]):
            assert (files[idx] == f).sum() % (files == f).sum() == 0  # whole files only
    first = [i.tolist() for i in bootstrap_indices(y, files, 3, seed=5)]
    assert first == [i.tolist() for i in bootstrap_indices(y, files, 3, seed=5)]


def test_intervals() -> None:
    xt, yt, _ = _data(600, 0, spread=2.5)
    xv, yv, _ = _data(300, 1, spread=2.5)
    xs, ys, files = _data(400, 2, spread=2.5)
    good = fit_probe(xt, yt, xv, yv).proba(xs)
    chance = fit_shuffled(xt, yt, xv, yv).proba(xs)
    score = partial(macro_auc, classes=CLASSES)
    ci = interval(score, ys, good, files, resamples=200)
    assert ci.low <= ci.value <= ci.high
    assert 0.0 < ci.high - ci.low < 0.2
    same = paired_difference(score, ys, good, good, files, resamples=50)
    assert (same.value, same.low, same.high) == (0.0, 0.0, 0.0)
    diff = paired_difference(score, ys, good, chance, files, resamples=200)
    assert diff.low > 0.1


def test_strength_chosen_across_sites_ignores_a_site_shortcut() -> None:
    from bioacoustic_codec.eval.probing import fit_probe_by_site

    rng = np.random.default_rng(3)
    n = 900
    sites = np.array([f"s{i % 6}" for i in range(n)])
    y = np.array(CLASSES)[rng.integers(0, 3, size=n)]
    signal = np.array([{"a": 1.0, "b": -1.0, "c": 0.0}[k] for k in y])
    site_code = np.array([int(s[1:]) for s in sites], dtype=float)
    x = np.column_stack([signal + rng.standard_normal(n), site_code, rng.standard_normal((n, 4))])
    probe = fit_probe_by_site(x, y, sites)
    assert probe.classes == CLASSES
    assert 0.5 < probe.val_auc < 1.0
    held = rng.standard_normal((300, 6))
    yh = np.array(CLASSES)[rng.integers(0, 3, size=300)]
    held[:, 0] += np.array([{"a": 1.0, "b": -1.0, "c": 0.0}[k] for k in yh])
    held[:, 1] = 99.0  # a site never seen
    assert macro_auc(yh, probe.proba(held), probe.classes) > 0.6
