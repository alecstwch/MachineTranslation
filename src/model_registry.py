"""Dual-tier Model Registry isolating Seq2Seq (M1) vs. Causal LLMs (M2, M3) and V100 fp16 guards.

Supports:
- `--tier standard` (Default — laptop 4070 smoke & fast V100):
    M1 = facebook/nllb-200-distilled-600M (Seq2Seq M2M100)
    M2 = Qwen/Qwen2.5-3B-Instruct (Causal LLM)
    M3 = google/gemma-4-E4B-it (2026 Gemma 4 Compact Multilingual LLM)
- `--tier large` (3x V100 32 GB scale-up option):
    M1 = facebook/nllb-200-distilled-1.3B
    M2 = Qwen/Qwen2.5-7B-Instruct
    M3 = google/gemma-4-12B-it
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn

from src.hardware import HardwareProfile, get_bnb_4bit_config

logger = logging.getLogger(__name__)
_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


@dataclass(frozen=True)
class ModelSpec:
    """Architecture-isolated specification for an MT model slot."""

    slot: str
    tier: str
    hf_id: str
    arch_type: str  # "seq2seq" or "causal"
    peft_task_type: str  # "SEQ_2_SEQ_LM" or "CAUSAL_LM"
    l1_target_modules: tuple[str, ...]
    l2_target_modules: tuple[str, ...]
    src_lang: str = "bul_Cyrl"
    tgt_lang: str = "ron_Latn"
    requires_hf_token: bool = False
    needs_fp32_norm_guard_on_v100: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize this model specification to a plain JSON-friendly dictionary."""
        return asdict(self)


MODEL_REGISTRY: dict[str, dict[str, ModelSpec]] = {
    "standard": {
        "M1": ModelSpec(
            slot="M1",
            tier="standard",
            hf_id="facebook/nllb-200-distilled-600M",
            arch_type="seq2seq",
            peft_task_type="SEQ_2_SEQ_LM",
            l1_target_modules=("q_proj", "v_proj"),
            l2_target_modules=("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"),
        ),
        "M2": ModelSpec(
            slot="M2",
            tier="standard",
            hf_id="Qwen/Qwen2.5-3B-Instruct",
            arch_type="causal",
            peft_task_type="CAUSAL_LM",
            l1_target_modules=("q_proj", "v_proj"),
            l2_target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        ),
        "M3": ModelSpec(
            slot="M3",
            tier="standard",
            hf_id="google/gemma-4-E4B-it",
            arch_type="causal",
            peft_task_type="CAUSAL_LM",
            l1_target_modules=("q_proj", "v_proj"),
            l2_target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
            requires_hf_token=True,
            needs_fp32_norm_guard_on_v100=True,
        ),
    },
    "large": {
        "M1": ModelSpec(
            slot="M1",
            tier="large",
            hf_id="facebook/nllb-200-distilled-1.3B",
            arch_type="seq2seq",
            peft_task_type="SEQ_2_SEQ_LM",
            l1_target_modules=("q_proj", "v_proj"),
            l2_target_modules=("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"),
        ),
        "M2": ModelSpec(
            slot="M2",
            tier="large",
            hf_id="Qwen/Qwen2.5-7B-Instruct",
            arch_type="causal",
            peft_task_type="CAUSAL_LM",
            l1_target_modules=("q_proj", "v_proj"),
            l2_target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        ),
        "M3": ModelSpec(
            slot="M3",
            tier="large",
            hf_id="google/gemma-4-12B-it",
            arch_type="causal",
            peft_task_type="CAUSAL_LM",
            l1_target_modules=("q_proj", "v_proj"),
            l2_target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
            requires_hf_token=True,
            needs_fp32_norm_guard_on_v100=True,
        ),
    },
}


def get_model_spec(slot: str, tier: str = "standard") -> ModelSpec:
    """Resolve `ModelSpec` for `(slot in M1/M2/M3, tier in standard/large)`."""
    if tier not in MODEL_REGISTRY:
        raise ValueError(f"Unknown tier '{tier}'. Expected one of {list(MODEL_REGISTRY)}.")
    if slot not in MODEL_REGISTRY[tier]:
        raise ValueError(f"Unknown model slot '{slot}'. Expected M1, M2, or M3.")
    return MODEL_REGISTRY[tier][slot]


def apply_v100_fp16_stability_guard(
    model: nn.Module,
    profile: HardwareProfile,
    spec: ModelSpec,
) -> int:
    """Upcast RMSNorm/LayerNorm and `lm_head` to float32 on V100 (SM 7.0) for Gemma 4 stability.

    Returns the number of modules upcasted to `torch.float32`.
    """
    if not (profile.needs_fp32_norm_guard and spec.needs_fp32_norm_guard_on_v100):
        return 0

    upcasted = 0
    for name, module in model.named_modules():
        cls_name = module.__class__.__name__.lower()
        if "norm" in cls_name or name.endswith("lm_head"):
            module.to(torch.float32)
            upcasted += 1
    logger.info(
        "Applied V100 fp16 stability guard to %s (%d norm/lm_head modules -> float32)",
        spec.hf_id,
        upcasted,
    )
    return upcasted


def load_base_model_and_tokenizer(
    spec: ModelSpec,
    profile: HardwareProfile,
    *,
    use_4bit: bool | None = None,
) -> tuple[Any, Any]:
    """Load Seq2Seq or Causal model + tokenizer with profile-safe dtype and attention backend."""
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
    if spec.arch_type == "seq2seq":
        tokenizer.src_lang = spec.src_lang
        tokenizer.tgt_lang = spec.tgt_lang
    elif tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantize = profile.use_4bit_default if use_4bit is None else use_4bit
    attn_impl = "eager" if spec.slot == "M3" else profile.attn_implementation
    load_kwargs: dict[str, Any] = {
        "device_map": {"": profile.device} if profile.device.startswith("cuda") else "auto",
        "attn_implementation": attn_impl,
    }
    if quantize and profile.device.startswith("cuda"):
        load_kwargs["quantization_config"] = get_bnb_4bit_config(
            profile, force_fp32_compute=profile.needs_fp32_norm_guard and spec.needs_fp32_norm_guard_on_v100
        )
    else:
        load_kwargs["torch_dtype"] = profile.compute_dtype

    cls = AutoModelForSeq2SeqLM if spec.arch_type == "seq2seq" else AutoModelForCausalLM
    model = cls.from_pretrained(spec.hf_id, **load_kwargs)
    apply_v100_fp16_stability_guard(model, profile, spec)
    return model, tokenizer


def inspect_model_anatomy(
    model: nn.Module,
    tokenizer: Any,
    bg_samples: Sequence[str],
    ro_samples: Sequence[str],
) -> dict[str, Any]:
    """Tabulate architectural properties and BG/RO tokenizer fertility."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    cfg = getattr(model, "config", None)

    bg_words = max(1, sum(len(_WORD_RE.findall(str(s))) for s in bg_samples))
    ro_words = max(1, sum(len(_WORD_RE.findall(str(s))) for s in ro_samples))
    bg_toks = sum(len(tokenizer.encode(str(s), add_special_tokens=False)) for s in bg_samples)
    ro_toks = sum(len(tokenizer.encode(str(s), add_special_tokens=False)) for s in ro_samples)

    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "hidden_size": getattr(cfg, "hidden_size", getattr(cfg, "d_model", None)),
        "num_layers": getattr(cfg, "num_hidden_layers", getattr(cfg, "encoder_layers", None)),
        "vocab_size": getattr(cfg, "vocab_size", len(tokenizer)),
        "bg_fertility": round(bg_toks / bg_words, 3),
        "ro_fertility": round(ro_toks / ro_words, 3),
    }
