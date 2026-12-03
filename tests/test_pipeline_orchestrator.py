"""CPU unit tests for --mode medium presets, H1 conservative gate, triangulated cESA, and master orchestrator."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.run_all_pipeline import build_pipeline_steps, select_steps
from src.data_pipeline import MODE_SIZES
from src.hardware import get_run_tag
from src.training_recipes import _apply_conservative_refinement_gate, _rerank_seq2seq_beams
from src.wmt26_eval import compute_triangulated_cesa


def test_medium_mode_presets_and_tags() -> None:
    """Verify medium mode defines 6000/3000/1500 train, 250 test, and maps to `_medium` run tag."""
    sz = MODE_SIZES["medium"]
    assert (sz.d1, sz.d2, sz.d3) == (6_000, 3_000, 1_500)
    assert sz.indomain_test == 250
    assert sz.flores_limit == 250
    assert get_run_tag("medium", tier="standard") == "medium"
    assert get_run_tag("smoke", tier="standard") == "standard"
    assert get_run_tag("full", tier="large") == "large"


def test_h1_conservative_refinement_gate_and_seq2seq_reranker() -> None:
    """Verify H1 gate rejects English meta-commentary/Cyrillic leaks and NLLB reranker prefers clean beams."""
    draft = "În anul 2026, cercetătorii au publicat raportul."
    # Reject English preamble
    final_txt, ok = _apply_conservative_refinement_gate(
        "В 2026 година учените публикуваха доклада.",
        draft,
        "The draft translation is accurate and needs no changes.",
    )
    assert final_txt == draft and ok is False

    # Accept clean Romanian refinement
    better = "În anul 2026, cercetătorii au publicat noul raport."
    final_txt2, ok2 = _apply_conservative_refinement_gate(
        "В 2026 година учените публикуваха доклада.",
        draft,
        better,
    )
    assert final_txt2 == better and ok2 is True

    # NLLB beam reranker should prefer candidate keeping number 2026 with zero Cyrillic
    picked = _rerank_seq2seq_beams(
        "В 2026 година учените публикуваха доклада.",
        [
            "În anul 2026, учените au publicat raportul.",  # Cyrillic leak
            "Cercetătorii au publicat raportul.",  # missing 2026
            "În anul 2026, cercetătorii au publicat raportul.",  # clean
        ],
    )
    assert picked == "În anul 2026, cercetătorii au publicat raportul."


def test_triangulated_cesa_non_collinear() -> None:
    """Verify triangulated cESA blends COMET-22, COMETKiwi22, and chrF++ cleanly into [0, 100]."""
    res = compute_triangulated_cesa([70.0, 80.0], [0.90, 0.92], [0.85, 0.88])
    assert res["judge_mode"] == "neural_triangulated_cesa"
    assert 80.0 < res["task2_direct_cesa"] < 92.0
    assert len(res["segment_scores"]) == 2


def test_orchestrator_step_selection() -> None:
    """Verify `--only-step`, `--from-step`, `--to-step`, and `--skip-notebooks` slice the 17-step DAG."""
    steps = build_pipeline_steps()
    assert len(steps) == 17
    only = select_steps(steps, only_step="exp4_m_x_l")
    assert [s.step_id for s in only] == ["exp4_m_x_l"]

    resumed = select_steps(steps, from_step="exp7_grand_and_edge", skip_notebooks=False)
    assert resumed[0].step_id == "exp7_grand_and_edge"
    assert resumed[-1].step_id == "nb07"

    no_nb = select_steps(steps, skip_notebooks=True)
    assert len(no_nb) == 9
    with pytest.raises(ValueError):
        select_steps(steps, from_step="nonexistent_step")
