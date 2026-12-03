"""WMT26 exact meta-evaluation, significance clustering, and diagnostic buckets.

Follows `2026.wmt-main.49.pdf` (Lavie et al., Oct 2026):
- Task 1 MPP ("Match with Partial overlap and Partial credit", Section 5.1.2, p. 9):
  uses `span_mt_metrics_eval.compute` if installed, plus a verified pure-Python
  greedy one-to-one partial character overlap fallback with `minor=0.25, major=1.00`.
- Task 2 Screen-based PDP (DiIanni & Deutsch, 2025) + Source-based SPA
  (Thompson et al., 2024; 1,000 permutation draws) -> `Avg Corr = (PDP + SPA) / 2`.
- Task 3 MCC x 100 + deterministic inclusive `>=` threshold sweep (Figure 4, p. 24).
- Koehn (2004) paired bootstrap resampling + PERM-INPUTS paired permutation test +
  WMT greedy significance clustering (Appendix F.1, p. 76).
- `compare-mt` word-frequency bucket F1 & WMT26 Figure 3 source-length quartiles.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score

SEVERITY_WEIGHTS: dict[str, float] = {"minor": 0.25, "major": 1.00}
_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def _span_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    """Compute character-level overlap length between two error spans."""
    if a_start < 0 or b_start < 0 or a_end <= a_start or b_end <= b_start:
        return 0
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def compute_mpp(
    predictions: Sequence[Sequence[dict[str, Any]]],
    references: Sequence[Sequence[dict[str, Any]]],
    *,
    severity_weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute WMT26 Task 1 micro-averaged MPP precision, recall, and F1 (0-100 scale)."""
    weights = severity_weights or SEVERITY_WEIGHTS
    try:
        from span_mt_metrics_eval import compute as smme_compute  # type: ignore

        res = smme_compute(
            predictions,
            references,
            measure="MPP",
            matching="one_to_one",
            matching_algorithm="greedy",
            averaging="micro",
            severity_weights=weights,
        )
        return {
            "precision": round(float(res["precision"]) * 100.0, 2),
            "recall": round(float(res["recall"]) * 100.0, 2),
            "f1": round(float(res["f1"]) * 100.0, 2),
        }
    except Exception:
        pass

    # Verified pure-Python greedy one-to-one partial overlap with severity weights
    num_p = 0.0
    den_p = 0.0
    num_r = 0.0
    den_r = 0.0

    for pred_spans, ref_spans in zip(predictions, references):
        p_list = list(pred_spans)
        r_list = list(ref_spans)
        for p in p_list:
            den_p += weights.get(str(p.get("severity", "minor")).lower(), 0.25)
        for r in r_list:
            den_r += weights.get(str(r.get("severity", "minor")).lower(), 0.25)

        pairs: list[tuple[float, int, int, float, float]] = []
        for pi, p in enumerate(p_list):
            p_len = max(1, int(p.get("end", 0)) - int(p.get("start", 0)))
            pw = weights.get(str(p.get("severity", "minor")).lower(), 0.25)
            for ri, r in enumerate(r_list):
                r_len = max(1, int(r.get("end", 0)) - int(r.get("start", 0)))
                rw = weights.get(str(r.get("severity", "minor")).lower(), 0.25)
                ov = _span_overlap(
                    int(p.get("start", -1)),
                    int(p.get("end", -1)),
                    int(r.get("start", -1)),
                    int(r.get("end", -1)),
                )
                if ov > 0:
                    p_ov = ov / p_len
                    r_ov = ov / r_len
                    sev_factor = min(pw, rw) / max(pw, rw)
                    score = (2 * p_ov * r_ov / (p_ov + r_ov)) * sev_factor
                    pairs.append((score, pi, ri, p_ov * min(pw, rw), r_ov * min(pw, rw)))

        pairs.sort(key=lambda x: x[0], reverse=True)
        used_p: set[int] = set()
        used_r: set[int] = set()
        for _, pi, ri, p_credit, r_credit in pairs:
            if pi not in used_p and ri not in used_r:
                used_p.add(pi)
                used_r.add(ri)
                num_p += p_credit
                num_r += r_credit

    prec = (num_p / den_p) if den_p > 0 else 1.0
    rec = (num_r / den_r) if den_r > 0 else 1.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec * 100.0, 2),
        "recall": round(rec * 100.0, 2),
        "f1": round(f1 * 100.0, 2),
    }


def compute_table6_span_stats(
    all_spans: Sequence[Sequence[dict[str, Any]]],
) -> dict[str, float]:
    """Compute WMT26 Table 6 diagnostics: errors/pred, mean span length, mean severity weight."""
    n_segs = max(1, len(all_spans))
    total_errors = 0
    lengths: list[int] = []
    sev_weights: list[float] = []
    for seg_spans in all_spans:
        for sp in seg_spans:
            total_errors += 1
            sev_weights.append(SEVERITY_WEIGHTS.get(str(sp.get("severity", "minor")).lower(), 0.25))
            if not sp.get("is_omission", False):
                s_idx, e_idx = int(sp.get("start", -1)), int(sp.get("end", -1))
                if s_idx >= 0 and e_idx > s_idx:
                    lengths.append(e_idx - s_idx)
    return {
        "errors_per_prediction": round(total_errors / n_segs, 3),
        "mean_span_length": round(float(np.mean(lengths)) if lengths else 0.0, 2),
        "mean_severity_weight": round(float(np.mean(sev_weights)) if sev_weights else 0.0, 3),
    }


def compute_screen_pdp(
    screens_df: pd.DataFrame,
    auto_col: str,
    gold_col: str,
    screen_col: str = "screen_id",
) -> float:
    """WMT26 Section 6.1 Screen-based Pairwise Difference Pearson (PDP)."""
    auto_diffs: list[float] = []
    gold_diffs: list[float] = []
    for _, grp in screens_df.groupby(screen_col):
        a = grp[auto_col].to_numpy(dtype=np.float64)
        g = grp[gold_col].to_numpy(dtype=np.float64)
        n = len(a)
        for i in range(n):
            for j in range(n):
                if i != j:
                    auto_diffs.append(float(a[i] - a[j]))
                    gold_diffs.append(float(g[i] - g[j]))
    if len(auto_diffs) < 2 or np.std(auto_diffs) == 0 or np.std(gold_diffs) == 0:
        return 0.0
    r, _ = pearsonr(auto_diffs, gold_diffs)
    return round(float(r), 4)


def _one_sided_perm_pvalue(diff_vec: np.ndarray, rng: np.random.Generator, n_resamples: int) -> float:
    """Compute one-sided paired permutation p-value testing if system A outperforms system B."""
    obs = float(np.mean(diff_vec))
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, len(diff_vec)))
    perm_means = (signs * diff_vec[None, :]).mean(axis=1)
    return float(np.mean(perm_means >= obs))


def compute_source_spa(
    scores_df: pd.DataFrame,
    auto_col: str,
    gold_col: str,
    *,
    system_col: str = "system_id",
    source_col: str = "source_id",
    n_resamples: int = 1000,
    seed: int = 42,
) -> float:
    """WMT26 Section 6.1 Source-based Soft Pairwise Accuracy (Thompson et al., 2024)."""
    rng = np.random.default_rng(seed)
    piv_auto = scores_df.pivot_table(index=source_col, columns=system_col, values=auto_col, aggfunc="mean")
    piv_gold = scores_df.pivot_table(index=source_col, columns=system_col, values=gold_col, aggfunc="mean")
    systems = list(piv_auto.columns)
    if len(systems) < 2:
        return 0.0

    pair_credits: list[float] = []
    for sys_a, sys_b in itertools.combinations(systems, 2):
        valid = piv_auto[[sys_a, sys_b]].notna().all(axis=1) & piv_gold[[sys_a, sys_b]].notna().all(axis=1)
        if int(valid.sum()) < 2:
            continue
        da = (piv_auto.loc[valid, sys_a] - piv_auto.loc[valid, sys_b]).to_numpy(dtype=np.float64)
        dg = (piv_gold.loc[valid, sys_a] - piv_gold.loc[valid, sys_b]).to_numpy(dtype=np.float64)
        p_auto = _one_sided_perm_pvalue(da, rng, n_resamples)
        p_gold = _one_sided_perm_pvalue(dg, rng, n_resamples)
        pair_credits.append(1.0 - abs(p_auto - p_gold))

    return round(float(np.mean(pair_credits)) if pair_credits else 0.0, 4)


def compute_task3_metrics(y_true: Sequence[bool], y_pred: Sequence[bool]) -> dict[str, float]:
    """WMT26 Section 7.1 Task 3 metrics: MCC x 100, Precision %, Recall %, F1 %."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    mcc = float(matthews_corrcoef(yt, yp)) if len(set(yt)) > 1 and len(set(yp)) > 1 else 0.0
    return {
        "mcc_x100": round(mcc * 100.0, 2),
        "precision_pct": round(float(precision_score(yt, yp, zero_division=0)) * 100.0, 2),
        "recall_pct": round(float(recall_score(yt, yp, zero_division=0)) * 100.0, 2),
        "f1_pct": round(float(f1_score(yt, yp, zero_division=0)) * 100.0, 2),
    }


def sweep_task2_to_task3_thresholds(
    y_true: Sequence[bool],
    scores: Sequence[float],
    submitted_threshold: float = 85.0,
) -> dict[str, Any]:
    """WMT26 Section 7.3.3 & Figure 4 deterministic inclusive `>=` threshold sweep."""
    yt = np.asarray(y_true, dtype=int)
    sc = np.asarray(scores, dtype=np.float64)
    uniq = np.unique(sc)

    thresholds: list[float] = []
    mccs: list[float] = []
    precs: list[float] = []
    recs: list[float] = []

    for thr in uniq:
        yp = (sc >= thr).astype(int)
        mcc = float(matthews_corrcoef(yt, yp)) if len(set(yt)) > 1 and len(set(yp)) > 1 else 0.0
        thresholds.append(float(thr))
        mccs.append(mcc)
        precs.append(float(precision_score(yt, yp, zero_division=0)))
        recs.append(float(recall_score(yt, yp, zero_division=0)))

    best_mcc = max(mccs) if mccs else 0.0
    best_thrs = [t for t, m in zip(thresholds, mccs) if abs(m - best_mcc) < 1e-12]
    opt_thr = min(best_thrs, key=lambda t: abs(t - submitted_threshold)) if best_thrs else submitted_threshold

    sub_yp = (sc >= submitted_threshold).astype(int)
    sub_mcc = float(matthews_corrcoef(yt, sub_yp)) if len(set(yt)) > 1 and len(set(sub_yp)) > 1 else 0.0

    return {
        "thresholds": thresholds,
        "mcc": mccs,
        "precision": precs,
        "recall": recs,
        "submitted_threshold": submitted_threshold,
        "submitted_mcc": round(sub_mcc, 4),
        "optimal_threshold": round(float(opt_thr), 2),
        "optimal_mcc": round(float(best_mcc), 4),
        "d_mcc": round(float(best_mcc - sub_mcc), 4),
    }


def paired_bootstrap_resampling(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_bootstraps: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Koehn (2004) paired bootstrap resampling returning diff, 95% CI, and two-sided p-value."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_bootstraps, len(diff)))
    boot_diffs = diff[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    # Two-sided p-value via sign flip around 0
    p_val = float(2.0 * min(np.mean(boot_diffs <= 0.0), np.mean(boot_diffs >= 0.0)))
    return {
        "diff": round(obs, 4),
        "ci_low": round(float(ci_low), 4),
        "ci_high": round(float(ci_high), 4),
        "p_value": round(min(1.0, p_val), 5),
        "significant": bool(p_val <= alpha),
    }


def perm_inputs_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_perms: int = 10_000,
    seed: int = 42,
) -> float:
    """Two-sided PERM-INPUTS paired permutation p-value (WMT26 Appendix F.1)."""
    diff = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    obs = abs(float(np.mean(diff)))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perms, len(diff)))
    perm_means = np.abs((signs * diff[None, :]).mean(axis=1))
    return float(np.mean(perm_means >= obs))


def wmt_greedy_clustering(
    system_scores: dict[str, Sequence[float]],
    *,
    alpha: float = 0.05,
    n_perms: int = 10_000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """WMT greedy significance clustering (descending rank, p <= alpha starts new cluster)."""
    ranked = sorted(
        [(sid, np.asarray(vals, dtype=np.float64)) for sid, vals in system_scores.items()],
        key=lambda x: float(np.mean(x[1])),
        reverse=True,
    )
    clusters: list[list[str]] = []
    cluster_rows: list[dict[str, Any]] = []
    arr_map = dict(ranked)

    for rank_idx, (sid, arr) in enumerate(ranked, start=1):
        if not clusters:
            clusters.append([sid])
        else:
            current = clusters[-1]
            sig_diff = any(
                perm_inputs_test(arr_map[member], arr, n_perms=n_perms, seed=seed) <= alpha
                for member in current
            )
            if sig_diff:
                clusters.append([sid])
            else:
                current.append(sid)
        cluster_rows.append(
            {
                "rank": rank_idx,
                "cluster": len(clusters),
                "system_id": sid,
                "mean_score": round(float(np.mean(arr)), 4),
            }
        )
    return cluster_rows


def word_frequency_bucket_f1(
    ref_sents: Sequence[str],
    hyp_sents: Sequence[str],
    train_vocab_counts: Counter[str] | dict[str, int],
) -> dict[str, float | None]:
    """`compare-mt` style target-word F1 across training frequency buckets."""
    buckets = [
        ("OOV (0)", 0, 0),
        ("1-4", 1, 4),
        ("5-19", 5, 19),
        ("20-99", 20, 99),
        ("100+", 100, 10**9),
    ]
    tp: dict[str, int] = {b[0]: 0 for b in buckets}
    fp: dict[str, int] = {b[0]: 0 for b in buckets}
    fn: dict[str, int] = {b[0]: 0 for b in buckets}

    def _bucket_of(word: str) -> str:
        """Map a target word to its training-corpus frequency bucket (OOV, 1-4, 5-19, 20-99, 100+)."""
        c = int(train_vocab_counts.get(word, 0))
        for label, lo, hi in buckets:
            if lo <= c <= hi:
                return label
        return "100+"

    for ref, hyp in zip(ref_sents, hyp_sents):
        r_cnt = Counter(w.lower() for w in _WORD_RE.findall(str(ref)))
        h_cnt = Counter(w.lower() for w in _WORD_RE.findall(str(hyp)))
        for w in set(r_cnt) | set(h_cnt):
            b = _bucket_of(w)
            matched = min(r_cnt[w], h_cnt[w])
            tp[b] += matched
            fn[b] += max(0, r_cnt[w] - matched)
            fp[b] += max(0, h_cnt[w] - matched)

    out: dict[str, float | None] = {}
    for label, _, _ in buckets:
        denom = 2 * tp[label] + fp[label] + fn[label]
        out[label] = round(2 * tp[label] / denom, 4) if denom > 0 else None
    return out


def source_length_quartile_scores(
    src_sents: Sequence[str],
    seg_scores: Sequence[float],
) -> dict[str, dict[str, float]]:
    """WMT26 Figure 3 style median and IQR scores across source-length quartiles Q1..Q4."""
    lens = np.array([len(_WORD_RE.findall(str(s))) for s in src_sents], dtype=np.float64)
    scores = np.asarray(seg_scores, dtype=np.float64)
    q_edges = np.quantile(lens, [0.0, 0.25, 0.5, 0.75, 1.0])
    out: dict[str, dict[str, float]] = {}
    for qi in range(4):
        lo, hi = q_edges[qi], q_edges[qi + 1]
        mask = (lens >= lo) & (lens <= hi if qi == 3 else lens < hi)
        vals = scores[mask]
        if len(vals) == 0:
            out[f"Q{qi + 1}"] = {"median": 0.0, "q25": 0.0, "q75": 0.0, "n": 0}
        else:
            out[f"Q{qi + 1}"] = {
                "median": round(float(np.median(vals)), 4),
                "q25": round(float(np.percentile(vals, 25)), 4),
                "q75": round(float(np.percentile(vals, 75)), 4),
                "n": int(len(vals)),
            }
    return out
