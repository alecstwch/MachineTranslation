"""Offline CPU unit tests for src/data_pipeline.py (zero network downloads)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import (
    assert_zero_leakage,
    build_d1_d2_d3_from_pools,
    compute_corpus_ttr,
    compute_dataset_eda,
    enforce_disjoint_splits,
    greedy_ttr_diverse_select,
    is_clean_bg_ro_pair,
    normalize_source_key,
)


def _make_synthetic_pool(n: int = 300) -> pd.DataFrame:
    vocab_bg = [
        "България", "Румъния", "София", "Букурещ", "наука", "образование",
        "технология", "икономика", "история", "култура", "проект", "система",
        "превод", "модел", "мрежа", "алгоритъм", "университет", "студент",
    ]
    vocab_ro = [
        "Bulgaria", "România", "Sofia", "București", "știință", "educație",
        "tehnologie", "economie", "istorie", "cultură", "proiect", "sistem",
        "traducere", "model", "rețea", "algoritm", "universitate", "student",
    ]
    rows = []
    for i in range(n):
        w1 = vocab_bg[i % len(vocab_bg)]
        w2 = vocab_bg[(i * 3 + 1) % len(vocab_bg)]
        r1 = vocab_ro[i % len(vocab_ro)]
        r2 = vocab_ro[(i * 3 + 1) % len(vocab_ro)]
        rows.append(
            {
                "src": f"Днес разглеждаме {w1} и {w2} в детайли номер {i}.",
                "tgt": f"Astăzi analizăm {r1} și {r2} în detaliu numărul {i}.",
                "provenance": "opus_raw",
            }
        )
    # Inject noisy HTML and wrong-script rows
    rows.append({"src": "<b>Лош HTML</b> тест тук сега", "tgt": "<b>Bad HTML</b> test aici acum", "provenance": "opus_raw"})
    rows.append({"src": "English only source sentence here", "tgt": "Propoziție în română aici acum", "provenance": "opus_raw"})
    return pd.DataFrame(rows)


def test_heuristic_hygiene_filters_html_and_wrong_script() -> None:
    assert is_clean_bg_ro_pair(
        "България и Румъния си сътрудничат успешно.",
        "Bulgaria și România colaborează cu succes.",
        use_langid=False,
    )
    assert not is_clean_bg_ro_pair(
        "<b>България</b> и Румъния си сътрудничат.",
        "Bulgaria și România colaborează.",
        use_langid=False,
    )
    assert not is_clean_bg_ro_pair(
        "This is purely English text here.",
        "Aceasta este o propoziție în română.",
        use_langid=False,
    )


def test_strict_train_test_disjointness() -> None:
    train = pd.DataFrame(
        [
            {"src": "София е столицата на България!", "tgt": "Sofia este capitala Bulgariei."},
            {"src": "Букурещ е красив град в Румъния.", "tgt": "București este un oraș frumos în România."},
        ]
    )
    test = pd.DataFrame(
        [
            {"src": "софия е столицата на българия", "tgt": "Sofia este capitala Bulgariei."}
        ]
    )
    with pytest.raises(AssertionError):
        assert_zero_leakage({"D1": train}, {"flores": test})

    cleaned = enforce_disjoint_splits({"D1": train}, {"flores": test})
    assert len(cleaned["D1"]) == 1
    assert_zero_leakage(cleaned, {"flores": test})


def test_greedy_ttr_select_beats_repetitive_subset() -> None:
    repetitive = [
        {"src": f"изречение {i}", "tgt": "același text repetat mereu aici", "labse_score": 0.90}
        for i in range(30)
    ]
    diverse = [
        {"src": f"уникално {i}", "tgt": f"cuvânt_{i} termen_{i} expresie_{i} rar_{i}", "labse_score": 0.88}
        for i in range(20)
    ]
    df = pd.DataFrame(repetitive + diverse)
    selected = greedy_ttr_diverse_select(df, target_n=15, alpha_quality=0.3)
    assert compute_corpus_ttr(selected["tgt"].tolist()) > compute_corpus_ttr(
        df.head(15)["tgt"].tolist()
    )


def test_build_d1_d2_d3_smoke_pipeline_and_eda() -> None:
    raw = _make_synthetic_pool(300)
    extra = _make_synthetic_pool(80)
    extra["provenance"] = "europarl"
    extra["src"] = extra["src"] + " парламент"
    extra["tgt"] = extra["tgt"] + " parlament"
    flores = pd.DataFrame(
        [{"src": "Уникално тестово изречение от Флорес двеста.", "ref": "Propoziție unică de test din FLORES."}]
    )

    def fake_labse(srcs, tgts):
        return np.linspace(0.75, 0.95, num=len(srcs), dtype=np.float32)

    datasets_dict, indomain_test = build_d1_d2_d3_from_pools(
        raw,
        extra,
        test_dfs={"flores": flores},
        mode="smoke",
        use_langid=False,
        scorer_fn=fake_labse,
    )
    assert set(datasets_dict.keys()) == {"D1", "D2", "D3"}
    assert len(datasets_dict["D3"]) == 100
    assert len(indomain_test) > 0
    assert_zero_leakage(datasets_dict, {"flores": flores, "indomain": indomain_test})

    eda = compute_dataset_eda(datasets_dict)
    assert eda["D3"]["mean_labse"] is not None
    assert eda["D2"]["n_pairs"] == len(datasets_dict["D2"])
