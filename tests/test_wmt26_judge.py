"""Offline CPU unit tests for verbatim WMT26 Appendix E GEMBA-ESA Judge."""

from __future__ import annotations

from pathlib import Path

from src.wmt26_judge import (
    ErrorSpan,
    GEMBAESAJudge,
    SYSTEM_PROMPT,
    build_stage1_prompt,
    build_stage2_prompt,
    deduplicate_error_spans,
    parse_stage1_output,
    parse_stage2_score,
    task1_to_task2_score,
    task1_to_task3_error_free,
    task2_to_task3_error_free,
)


def test_verbatim_prompt_templates_ref_free_and_ref_based() -> None:
    p_free = build_stage1_prompt("Здравей", "Salut", domain="news")
    assert "and machine translation surrounded by triple backticks" in p_free
    assert "Human reference translation:" not in p_free
    assert "journalistic standards" in p_free

    p_ref = build_stage1_prompt("Здравей", "Salut", ref_text="Bună ziua", ref_type="human")
    assert ", machine translation, and reference translation surrounded by triple backticks" in p_ref
    assert "Human reference translation:" in p_ref

    p2 = build_stage2_prompt("Здравей", "Salut", "Major:\nno-error\nMinor:\nno-error")
    assert '{"score": N}' in p2


def test_stage1_parsing_and_section42_deduplication() -> None:
    src = "София е столицата на България."
    hyp = "Sofia este satul din Bulgaria."
    raw = (
        "Major:\n"
        'accuracy/mistranslation - "satul"\n'
        "Minor:\n"
        'fluency/register - "satul"\n'
        'fluency/punctuation - "."\n'
    )
    spans = parse_stage1_output(raw, src, hyp)
    # "satul" appeared as both major and minor at identical (start, end) -> keep major only!
    assert len(spans) == 2
    satul_spans = [s for s in spans if s.span_text == "satul"]
    assert len(satul_spans) == 1
    assert satul_spans[0].severity == "major"
    assert hyp[satul_spans[0].start : satul_spans[0].end] == "satul"


def test_wmt26_cross_task_conversions_and_edge_cases() -> None:
    hyp = "Sofia este capitala Bulgariei."
    spans = [
        ErrorSpan("major", "accuracy/mistranslation", "Sofia", 0, 5),
        ErrorSpan("minor", "fluency/spelling", "este", 6, 10),
        ErrorSpan("minor", "fluency/punctuation", ".", 29, 30),
    ]
    # 100 - 10*1 - 2.5*2 = 85.0
    assert task1_to_task2_score(spans, hyp) == 85.0
    assert task1_to_task3_error_free(spans) is False
    assert task1_to_task3_error_free([]) is True
    assert task2_to_task3_error_free(85.0, threshold=85.0, inclusive=True) is True
    assert task2_to_task3_error_free(84.9, threshold=85.0, inclusive=True) is False

    # Empty translation = 0.0
    assert task1_to_task2_score([], "   ") == 0.0

    # Single major error spanning entire segment = 0.0
    full_span = [ErrorSpan("major", "non-translation", hyp, 0, len(hyp))]
    assert task1_to_task2_score(full_span, hyp) == 0.0


def test_stage2_json_recovery_and_judge_disk_cache(tmp_path: Path) -> None:
    assert parse_stage2_score('{"score": 92}') == 92.0
    assert parse_stage2_score('Here is the JSON: {"score": 78} thanks') == 78.0
    assert parse_stage2_score("Score: 105") == 100.0

    calls = {"count": 0}

    def fake_llm(sys_p: str, user_p: str, temp: float, max_tok: int) -> str:
        assert sys_p == SYSTEM_PROMPT
        calls["count"] += 1
        if max_tok == 64:
            return '{"score": 88}'
        return 'Major:\nno-error\nMinor:\nfluency/style - "aici"'

    cache_file = tmp_path / "cache.jsonl"
    judge = GEMBAESAJudge(model="gemma4:12b", cache_path=cache_file, completion_fn=fake_llm)
    res1 = judge.evaluate_segment("Тест тук", "Test aici")
    assert calls["count"] == 2
    assert res1["task2_direct_cesa"] == 88.0
    assert res1["task2_converted_t1_to_t2"] == 97.5

    # Second call with same input hits disk/memory cache -> 0 new LLM calls
    judge2 = GEMBAESAJudge(model="gemma4:12b", cache_path=cache_file, completion_fn=fake_llm)
    res2 = judge2.evaluate_segment("Тест тук", "Test aici")
    assert calls["count"] == 2
    assert res2["task2_direct_cesa"] == 88.0
