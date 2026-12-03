"""Fast CPU unit tests for Multi-Way OLS ANOVA and exact Shapley R² attribution."""

from __future__ import annotations

import itertools

import pandas as pd

from src.stats_attribution import compute_shapley_variance_attribution, fit_multiway_anova


def test_shapley_r2_sums_to_total_r2_and_recovers_dominant_factor() -> None:
    rows = []
    m_eff = {"M1": 0.0, "M2": 4.0, "M3": 8.0}
    l_eff = {"L1": 0.0, "L2": 10.0, "L3": 20.0}  # Dominant factor
    d_eff = {"D1": 0.0, "D2": 3.0, "D3": 6.0}
    h_eff = {"H0": 0.0, "H1": 2.0}

    for m, l, d, h in itertools.product(m_eff, l_eff, d_eff, h_eff):
        rows.append(
            {
                "Model": m,
                "Recipe": l,
                "Data": d,
                "Harness": h,
                "cESA": 50.0 + m_eff[m] + l_eff[l] + d_eff[d] + h_eff[h],
            }
        )
    df = pd.DataFrame(rows)
    shap = compute_shapley_variance_attribution(df, "cESA")
    assert abs(sum(shap["shapley_r2"].values()) - shap["total_r2"]) < 1e-5
    assert shap["shapley_r2"]["Recipe"] > shap["shapley_r2"]["Model"] > shap["shapley_r2"]["Data"] > shap["shapley_r2"]["Harness"]

    anova = fit_multiway_anova(df, "cESA")
    assert anova["r_squared"] > 0.99
    assert "C(Recipe)" in anova["terms"]
