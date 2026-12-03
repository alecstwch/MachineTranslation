"""Grand Synthesis statistical engine: Multi-Way OLS ANOVA, Shapley R² Attribution & AGGREE miner."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols

from src.wmt26_eval import LexicalEvaluator, load_predictions_jsonl


def aggregate_all_experiments(eval_dir: str | Path = "outputs/evaluations", tier: str = "standard") -> pd.DataFrame:
    """Aggregate and deduplicate all evaluated systems across Phases 1–2 for a given run tag (`standard|medium|large`)."""
    root = Path(eval_dir)
    rows: dict[str, dict[str, Any]] = {}
    stems = [
        "exp3_data_results",
        "exp1_genetics_results",
        "exp2_learning_results",
        "exp5_genetics_x_data",
        "exp6_learning_x_data",
        "exp4_genetics_x_learning",
    ]
    for stem in stems:
        p = root / f"{stem}_{tier}.json"
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for sid, info in data.get("systems", {}).items():
            ood = info.get("ood_flores", {})
            lex = ood.get("lexical", {})
            neu = ood.get("neural", {})
            jdg = ood.get("wmt26_judge", {})
            rows[sid] = {
                "system_id": sid,
                "Model": info.get("model", "M2"),
                "Recipe": info.get("recipe", "L1"),
                "Data": info.get("data", "D2"),
                "Harness": info.get("harness", "H0"),
                "BLEU": float(lex.get("bleu", 0.0)),
                "chrF": float(lex.get("chrf", 0.0)),
                "chrFpp": float(lex.get("chrfpp", 0.0)),
                "BERTScore": float(neu.get("bertscore_f1", 0.0) or 0.0),
                "COMET22": float(neu.get("comet22", 0.0) or 0.0),
                "COMETKiwi22": float(neu.get("cometkiwi22", 0.0) or 0.0),
                "cESA": float(jdg.get("task2_direct_cesa", 0.0)),
                "ErrorFree_Pct": float(jdg.get("task3_error_free_pct", 0.0)),
            }
    df = pd.DataFrame(list(rows.values()))
    if len(df) > 0:
        df = df.sort_values("cESA", ascending=False).reset_index(drop=True)
        df.insert(0, "Rank", range(1, len(df) + 1))
    return df


def fit_multiway_anova(
    df: pd.DataFrame,
    target_col: str = "cESA",
    include_interactions: bool = True,
) -> dict[str, Any]:
    """Fit multi-way OLS ANOVA with partial eta-squared (`eta_p^2`) and estimable 2-way interactions."""
    factors = [f for f in ("Model", "Recipe", "Data", "Harness") if f in df.columns and df[f].nunique() > 1]
    if not factors:
        return {"terms": {}, "r_squared": 0.0, "dropped_terms": ["all"]}

    main_terms = [f"C({f})" for f in factors]
    dropped: list[str] = []
    interaction_terms: list[str] = []
    if include_interactions and len(df) >= 16:
        for a, b in (("Model", "Recipe"), ("Recipe", "Data"), ("Model", "Data")):
            if a in factors and b in factors:
                cand_formula = f"{target_col} ~ " + " + ".join(main_terms + interaction_terms + [f"C({a}):C({b})"])
                try:
                    test_m = ols(cand_formula, data=df).fit()
                    if test_m.df_resid >= 2 and np.isfinite(test_m.rsquared):
                        interaction_terms.append(f"C({a}):C({b})")
                    else:
                        dropped.append(f"C({a}):C({b})")
                except Exception:
                    dropped.append(f"C({a}):C({b})")

    formula = f"{target_col} ~ " + " + ".join(main_terms + interaction_terms)
    model = ols(formula, data=df).fit()
    try:
        table = sm.stats.anova_lm(model, typ=2)
    except Exception:
        formula = f"{target_col} ~ " + " + ".join(main_terms)
        model = ols(formula, data=df).fit()
        table = sm.stats.anova_lm(model, typ=2)

    ss_resid = float(table.loc["Residual", "sum_sq"]) if "Residual" in table.index else 1e-8

    terms: dict[str, Any] = {}
    for term in table.index:
        if term == "Residual":
            continue
        ss = float(table.loc[term, "sum_sq"])
        f_val = table.loc[term, "F"]
        p_val = table.loc[term, "PR(>F)"]
        terms[str(term)] = {
            "sum_sq": round(ss, 4),
            "F": None if pd.isna(f_val) else round(float(f_val), 4),
            "p_value": None if pd.isna(p_val) else round(float(p_val), 6),
            "eta_p2": round(ss / max(1e-8, ss + ss_resid), 4),
        }
    return {
        "formula": formula,
        "r_squared": round(float(model.rsquared), 4),
        "terms": terms,
        "dropped_terms": dropped,
    }


def compute_shapley_variance_attribution(
    df: pd.DataFrame,
    target_col: str = "cESA",
    factors: tuple[str, ...] = ("Model", "Recipe", "Data", "Harness"),
) -> dict[str, Any]:
    """Exact 2^K Shapley R² variance decomposition summing cleanly to full-model R²."""
    active = [f for f in factors if f in df.columns and df[f].nunique() > 1]
    k = len(active)
    if k == 0:
        return {"total_r2": 0.0, "shapley_r2": {}, "pct_of_explained": {}}

    r2_cache: dict[frozenset[str], float] = {frozenset(): 0.0}
    for r in range(1, k + 1):
        for comb in itertools.combinations(active, r):
            key = frozenset(comb)
            formula = f"{target_col} ~ " + " + ".join(f"C({f})" for f in comb)
            r2_cache[key] = float(ols(formula, data=df).fit().rsquared)

    shapley: dict[str, float] = {}
    for f in active:
        others = [o for o in active if o != f]
        contrib = 0.0
        for r in range(len(others) + 1):
            weight = math.factorial(r) * math.factorial(k - r - 1) / math.factorial(k)
            for sub in itertools.combinations(others, r):
                s_set = frozenset(sub)
                contrib += weight * (r2_cache[s_set | {f}] - r2_cache[s_set])
        shapley[f] = round(contrib, 6)

    total_r2 = r2_cache[frozenset(active)]
    pct = {
        f: round(100.0 * (val / total_r2), 2) if total_r2 > 1e-12 else 0.0
        for f, val in shapley.items()
    }
    return {
        "total_r2": round(total_r2, 6),
        "shapley_r2": shapley,
        "pct_of_explained": pct,
    }


def mine_aggree_qualitative_cases(
    pred_dir: str | Path = "outputs/predictions",
    n_cases: int = 15,
    tag: str = "standard",
) -> list[dict[str, Any]]:
    """Mine OOD FLORES-200 segments where BLEU and chrF/cESA disagree most strongly for a given run tag."""
    root = Path(pred_dir)
    jsonl_files = sorted(root.glob(f"*/*_flores_ood_{tag}.jsonl"))
    if len(jsonl_files) < 2:
        jsonl_files = sorted(root.glob("*/*_flores_ood*.jsonl"))
    if len(jsonl_files) < 2:
        return []

    lex = LexicalEvaluator(include_spbleu=False)
    sys_a_recs = load_predictions_jsonl(jsonl_files[0])
    sys_b_recs = load_predictions_jsonl(jsonl_files[-1])
    sys_a_name = jsonl_files[0].stem.replace(f"_flores_ood_{tag}", "").replace("_flores_ood", "")
    sys_b_name = jsonl_files[-1].stem.replace(f"_flores_ood_{tag}", "").replace("_flores_ood", "")

    cases: list[dict[str, Any]] = []
    for ra, rb in zip(sys_a_recs, sys_b_recs):
        sa = lex.score([ra["hyp"]], [ra["ref"]])["corpus"]
        sb = lex.score([rb["hyp"]], [rb["ref"]])["corpus"]
        gap = abs((sb["chrf"] - sa["chrf"]) - (sb["bleu"] - sa["bleu"]))
        cases.append(
            {
                "id": ra["id"],
                "src": ra["src"],
                "ref": ra["ref"],
                "sys_a": sys_a_name,
                "hyp_a": ra["hyp"],
                "bleu_a": sa["bleu"],
                "chrf_a": sa["chrf"],
                "sys_b": sys_b_name,
                "hyp_b": rb["hyp"],
                "bleu_b": sb["bleu"],
                "chrf_b": sb["chrf"],
                "disagreement_gap": round(float(gap), 3),
            }
        )
    cases.sort(key=lambda x: x["disagreement_gap"], reverse=True)
    return cases[:n_cases]
