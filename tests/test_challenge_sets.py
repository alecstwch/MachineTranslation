"""Fast CPU unit tests for all 5 WMT26 Challenge Sets and plotting helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.challenge_sets import (
    build_all_challenge_sets,
    build_fece_bg_ro,
    build_gambit_plus_bg_ro,
    build_ligatur_bg_ro,
    build_qebreak_bg_ro,
    mine_aggree_bg_ro,
    unicode_hygiene_audit,
)
from src.plotting import plot_attribution_donut, plot_incremental_waterfall


def _sample_flores() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": f"flores_{i:04d}",
                "domain": "news",
                "src": f"В {2020 + i} година България и Румъния подписаха важно споразумение за наука.",
                "ref": f"În anul {2020 + i}, Bulgaria și România au semnat un acord important pentru știință.",
            }
            for i in range(15)
        ]
    )


def test_all_five_wmt26_challenge_sets_and_unicode_audit(tmp_path: Path) -> None:
    flores = _sample_flores()
    paths = build_all_challenge_sets(flores, output_dir=tmp_path, mode="smoke")
    assert set(paths.keys()) == {"qebreak", "gambit_plus", "ligatur", "fece"}

    qeb = build_qebreak_bg_ro(flores, n_items=5)
    assert len(qeb) == 5
    assert (qeb["hyp_omission"].str.len() < qeb["ref"].str.len()).all()

    gam = build_gambit_plus_bg_ro(n_items=10)
    assert len(gam) == 10
    assert (gam["hyp_masculine"] != gam["hyp_feminine"]).all()

    lig = build_ligatur_bg_ro(flores, n_items=5)
    assert unicode_hygiene_audit(lig.loc[0, "hyp_clean"])["is_clean"] is True
    assert unicode_hygiene_audit(lig.loc[0, "hyp_homoglyph"])["has_cyrillic_leak"] is True
    assert unicode_hygiene_audit(lig.loc[0, "hyp_zero_width"])["has_zero_width"] is True

    fece = build_fece_bg_ro(flores, n_items=5)
    assert len(fece) == 5
    assert (fece["hyp_error_correcting"] != fece["hyp_polished_error_preserving"]).all()

    seg_df = pd.DataFrame(
        [
            {"id": "s1", "bleu": 90.0, "cesa": 20.0},
            {"id": "s2", "bleu": 50.0, "cesa": 55.0},
            {"id": "s3", "bleu": 10.0, "cesa": 95.0},
        ]
    )
    agg = mine_aggree_bg_ro(seg_df, n_items=2)
    assert len(agg) == 2
    assert set(agg["id"].tolist()) == {"s1", "s3"}


def test_plotting_exports_cleanly(tmp_path: Path) -> None:
    png = plot_incremental_waterfall(
        ["L0", "L1", "L2", "L3", "L3+H1"],
        [52.0, 61.5, 69.0, 77.5, 82.0],
        out_png=tmp_path / "wf.png",
    )
    assert png.exists()

    html_path = tmp_path / "donut.html"
    plot_attribution_donut(
        {"Genetics": 0.25, "Learning": 0.42, "Environment": 0.21, "Harness": 0.12},
        out_html=html_path,
    )
    assert html_path.exists()
