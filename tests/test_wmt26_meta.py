"""Fast CPU unit tests for WMT26 meta-evaluation, significance clustering, and buckets."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from src.wmt26_meta import (
    compute_mpp,
    compute_screen_pdp,
    compute_source_spa,
    compute_table6_span_stats,
    compute_task3_metrics,
    paired_bootstrap_resampling,
    source_length_quartile_scores,
    sweep_task2_to_task3_thresholds,
    wmt_greedy_clustering,
    word_frequency_bucket_f1,
)


def test_mpp_exact_and_partial_overlap_with_severity_weights() -> None:
    preds = [[{"start": 0, "end": 5, "severity": "major"}]]
    refs = [[{"start": 0, "end": 5, "severity": "major"}]]
    exact = compute_mpp(preds, refs)
    assert exact["f1"] == 100.0

    partial_preds = [[{"start": 0, "end": 5, "severity": "minor"}]]
    partial = compute_mpp(partial_preds, refs)
    assert 0.0 < partial["f1"] < 100.0

    t6 = compute_table6_span_stats(preds)
    assert t6["errors_per_prediction"] == 1.0
    assert t6["mean_span_length"] == 5.0
    assert t6["mean_severity_weight"] == 1.0


def test_screen_pdp_and_source_spa() -> None:
    screens = pd.DataFrame(
        [
            {"screen_id": "sc1", "source_id": "s1", "system_id": "A", "auto": 90.0, "gold": 92.0},
            {"screen_id": "sc1", "source_id": "s1", "system_id": "B", "auto": 70.0, "gold": 72.0},
            {"screen_id": "sc1", "source_id": "s1", "system_id": "C", "auto": 40.0, "gold": 42.0},
            {"screen_id": "sc2", "source_id": "s2", "system_id": "A", "auto": 88.0, "gold": 90.0},
            {"screen_id": "sc2", "source_id": "s2", "system_id": "B", "auto": 68.0, "gold": 70.0},
            {"screen_id": "sc2", "source_id": "s2", "system_id": "C", "auto": 38.0, "gold": 40.0},
            {"screen_id": "sc3", "source_id": "s3", "system_id": "A", "auto": 91.0, "gold": 93.0},
            {"screen_id": "sc3", "source_id": "s3", "system_id": "B", "auto": 71.0, "gold": 73.0},
            {"screen_id": "sc3", "source_id": "s3", "system_id": "C", "auto": 41.0, "gold": 43.0},
        ]
    )
    pdp = compute_screen_pdp(screens, "auto", "gold")
    spa = compute_source_spa(screens, "auto", "gold", n_resamples=200)
    assert pdp > 0.99
    assert spa > 0.85


def test_task3_mcc_and_figure4_threshold_sweep() -> None:
    y_true = [False, False, False, True, True, True]
    scores = [40.0, 55.0, 62.0, 72.0, 88.0, 95.0]
    sweep = sweep_task2_to_task3_thresholds(y_true, scores, submitted_threshold=85.0)
    assert sweep["optimal_mcc"] == 1.0
    assert sweep["optimal_threshold"] == 72.0
    assert sweep["d_mcc"] > 0.0

    m = compute_task3_metrics(y_true, [s >= 72.0 for s in scores])
    assert m["mcc_x100"] == 100.0


def test_bootstrap_and_wmt_greedy_clustering() -> None:
    rng = np.random.default_rng(42)
    sys_best = 85.0 + rng.normal(0, 1.0, size=50)
    sys_tied = sys_best + rng.normal(0.0, 0.05, size=50)
    sys_weak = 60.0 + rng.normal(0, 1.0, size=50)

    boot = paired_bootstrap_resampling(sys_best, sys_weak, n_bootstraps=1000)
    assert boot["significant"] is True
    assert boot["diff"] > 20.0

    clusters = wmt_greedy_clustering(
        {"best": sys_best, "tied": sys_tied, "weak": sys_weak}, n_perms=1000
    )
    by_id = {c["system_id"]: c["cluster"] for c in clusters}
    assert by_id["best"] == 1
    assert by_id["tied"] == 1
    assert by_id["weak"] == 2


def test_compare_mt_buckets_and_length_quartiles() -> None:
    vocab = Counter({"românia": 150, "bulgaria": 50, "rar": 2})
    f1s = word_frequency_bucket_f1(
        ["România Bulgaria rar necunoscut"],
        ["România Bulgaria rar altceva"],
        vocab,
    )
    assert f1s["100+"] == 1.0
    assert f1s["1-4"] == 1.0
    assert f1s["OOV (0)"] == 0.0

    srcs = ["a b", "a b c d", "a b c d e f", "a b c d e f g h"]
    q = source_length_quartile_scores(srcs, [90.0, 80.0, 70.0, 60.0])
    assert q["Q1"]["median"] > q["Q4"]["median"]
