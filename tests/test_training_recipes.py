"""Fast CPU unit tests for model_registry.py and training_recipes.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from src.hardware import _build_profile_from_specs
from src.model_registry import apply_v100_fp16_stability_guard, get_model_spec
from src.training_recipes import (
    build_competence_curriculum_order,
    build_orpo_preference_pairs,
    checkpoint_exists,
    extract_morpho_syntactic_bridge,
    format_translation_prompt,
)


def test_dual_tier_model_registry_and_arch_isolation() -> None:
    m1_std = get_model_spec("M1", "standard")
    m3_std = get_model_spec("M3", "standard")
    m3_lg = get_model_spec("M3", "large")

    assert m1_std.arch_type == "seq2seq"
    assert "fc1" in m1_std.l2_target_modules
    assert m3_std.arch_type == "causal"
    assert "gate_proj" in m3_std.l2_target_modules
    assert m3_std.hf_id == "google/gemma-4-E4B-it"
    assert m3_lg.hf_id == "google/gemma-4-12B-it"


def test_v100_fp16_stability_guard_upcasts_norms_and_lm_head() -> None:
    class TinyGemmaLike(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(8).half()
            self.proj = nn.Linear(8, 8).half()
            self.lm_head = nn.Linear(8, 16).half()

    model = TinyGemmaLike()
    v100 = _build_profile_from_specs(
        gpu_id=0, gpu_name="Tesla V100-SXM2-32GB", gpu_count=3, vram_gb=32.0, compute_capability=(7, 0), cpu_count=64
    )
    rtx4070 = _build_profile_from_specs(
        gpu_id=0, gpu_name="RTX 4070", gpu_count=1, vram_gb=8.0, compute_capability=(8, 9), cpu_count=24
    )
    m3 = get_model_spec("M3", "standard")

    # On RTX 4070 (bf16), guard is a no-op
    assert apply_v100_fp16_stability_guard(model, rtx4070, m3) == 0
    assert model.norm.weight.dtype == torch.float16

    # On V100 (fp16), norm and lm_head are upcasted to float32 while inner proj stays float16
    n_up = apply_v100_fp16_stability_guard(model, v100, m3)
    assert n_up == 2
    assert model.norm.weight.dtype == torch.float32
    assert model.lm_head.weight.dtype == torch.float32
    assert model.proj.weight.dtype == torch.float16


def test_curriculum_bridge_and_preference_pairs(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {"src": "Сложно дълго изречение с уникални редки термини 2026 София.", "tgt": "Propoziție lungă complexă 2026 Sofia."},
            {"src": "Кратко изречение.", "tgt": "Propoziție scurtă."},
        ]
    )
    ordered = build_competence_curriculum_order(df)
    assert ordered.loc[0, "src"] == "Кратко изречение."

    bridge = extract_morpho_syntactic_bridge("В 2026 София и Букурещ подписаха договор.")
    assert "2026" in bridge
    assert "София" in bridge

    prompt = format_translation_prompt("Тест.", domain="news", use_bridge=True)
    assert "[Bridge:" in prompt

    pairs = build_orpo_preference_pairs(df)
    assert len(pairs) == 2
    assert pairs[0]["chosen"] != pairs[0]["rejected"]

    assert checkpoint_exists(tmp_path) is False
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert checkpoint_exists(tmp_path) is True
