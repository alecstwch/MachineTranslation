"""Fast CPU unit tests for WMT26 lexical & serialized neural evaluators."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from src.wmt26_eval import (
    LexicalEvaluator,
    SerializedNeuralEvaluator,
    load_predictions_jsonl,
    save_predictions_jsonl,
)


def test_lexical_evaluator_signatures_and_monotonicity() -> None:
    ev = LexicalEvaluator(include_spbleu=False)
    refs = [
        "Bulgaria și România colaborează strâns în domeniul educației.",
        "Proiectul analizează traducerea automată neuronală.",
    ]
    good_hyps = list(refs)
    bad_hyps = [
        "Bulgaria colaborează.",
        "Traducerea este.",
    ]

    good_res = ev.score(good_hyps, refs)
    bad_res = ev.score(bad_hyps, refs)

    assert good_res["corpus"]["bleu"] > bad_res["corpus"]["bleu"]
    assert good_res["corpus"]["chrf"] > bad_res["corpus"]["chrf"]
    assert good_res["corpus"]["chrfpp"] > bad_res["corpus"]["chrfpp"]
    assert len(good_res["segment"]["chrf"]) == 2
    assert "nc:6" in good_res["signatures"]["chrf"]
    assert "nw:0" in good_res["signatures"]["chrf"]
    assert "nw:2" in good_res["signatures"]["chrfpp"]


def test_predictions_jsonl_roundtrip(tmp_path: Path) -> None:
    records = [
        {
            "id": "flores_0001",
            "domain": "news",
            "src": "София е столицата на България.",
            "hyp": "Sofia este capitala Bulgariei.",
            "ref": "Sofia este capitala Bulgariei.",
            "intermediate_state": "[Bridge: Sofia, Bulgaria]",
            "latency_ms": 42.5,
        }
    ]
    out_file = save_predictions_jsonl(records, tmp_path / "preds.jsonl")
    loaded = load_predictions_jsonl(out_file)
    assert loaded == records


def test_serialized_neural_evaluator_flushes_vram_between_models() -> None:
    events: list[str] = []

    def fake_flush(tag: str = "", gpu_id: int = 0) -> dict[str, float]:
        events.append(f"flush:{tag}")
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_allocated_mb": 0.0}

    ev = SerializedNeuralEvaluator(enabled_metrics=("bertscore", "comet22", "cometkiwi22"))
    with (
        patch("src.hardware.flush_vram", side_effect=fake_flush),
        patch("src.wmt26_eval.flush_vram", side_effect=fake_flush),
        patch.object(ev, "_score_bertscore", side_effect=lambda h, r: (events.append("bertscore"), [0.9, 0.8])[1]),
        patch.object(
            ev,
            "_score_comet",
            side_effect=lambda mid, s, h, r: (events.append(mid), [0.85, 0.75])[1],
        ),
    ):
        res = ev.score(["s1", "s2"], ["h1", "h2"], ["r1", "r2"])

    assert res["corpus"]["bertscore_f1"] == 0.85
    assert res["corpus"]["comet22"] == 0.8
    assert res["corpus"]["cometkiwi22"] == 0.8
    # Verify strict serialization: flush occurs after every model before the next loads
    assert events.index("bertscore") < events.index("flush:neural_bertscore") < events.index("Unbabel/wmt22-comet-da")
    assert events.index("Unbabel/wmt22-comet-da") < events.index("flush:neural_comet22") < events.index("Unbabel/wmt22-cometkiwi-da")
