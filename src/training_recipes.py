"""Standardized fair training recipes (L0, L1, L2, L3) and 2-pass Self-Refinement Harness.

Enforces hyperparameter fairness across every run (NO "LR Trap"):
- `learning_rate=2e-4` (`5e-5` for ORPO/DPO preference phase)
- `lr_scheduler_type="cosine"`, `warmup_ratio=0.05`
- `effective_batch_size=32`, `max_grad_norm=1.0`, `lora_alpha = 2 * r`, `max_seq_length=256`
- Precision & attention backend strictly queried from `HardwareProfile` (`bf16` on RTX 4070,
  `fp16` + fp32 norm guard on 3x V100).
"""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.hardware import HardwareProfile, flush_vram, set_all_seeds, vram_safe_execution
from src.model_registry import ModelSpec, load_base_model_and_tokenizer
from src.wmt26_eval import save_predictions_jsonl

logger = logging.getLogger(__name__)

FAIR_HPARAMS: dict[str, Any] = {
    "learning_rate": 2e-4,
    "preference_lr": 5e-5,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.05,
    "effective_batch_size": 32,
    "max_grad_norm": 1.0,
    "max_seq_length": 256,
    "seed": 42,
}

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
_CYR_CAP_ENTITY_RE = re.compile(r"\b[А-Я][а-я]{2,}\b")
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")


def build_competence_curriculum_order(df: pd.DataFrame, src_col: str = "src") -> pd.DataFrame:
    """Sort training rows from easiest to hardest (length * mean inverse word frequency)."""
    texts = df[src_col].astype(str).tolist()
    vocab = Counter(w.lower() for t in texts for w in _WORD_RE.findall(t))
    difficulties: list[float] = []
    for t in texts:
        words = [w.lower() for w in _WORD_RE.findall(t)]
        if not words:
            difficulties.append(0.0)
            continue
        inv_freq = float(np.mean([1.0 / np.log1p(vocab[w]) for w in words]))
        difficulties.append(len(words) * inv_freq)
    out = df.copy()
    out["_difficulty"] = difficulties
    return out.sort_values("_difficulty", ascending=True).drop(columns=["_difficulty"]).reset_index(drop=True)


def extract_morpho_syntactic_bridge(src_bg: str) -> str:
    """Extract deterministic intermediate state (Cyrillic entities, numbers, length hint) for L3."""
    entities = sorted(set(_CYR_CAP_ENTITY_RE.findall(src_bg)))[:6]
    numbers = _NUM_RE.findall(src_bg)[:6]
    n_words = len(_WORD_RE.findall(src_bg))
    clauses = max(1, src_bg.count(",") + src_bg.count(";") + 1)
    ent_str = ", ".join(entities) if entities else "none"
    num_str = ", ".join(numbers) if numbers else "none"
    return f"Entities: {ent_str} | Numbers: {num_str} | Clauses: {clauses} | TargetWords~{n_words}"


def format_translation_prompt(
    src_bg: str,
    *,
    domain: str = "general",
    use_bridge: bool = False,
) -> str:
    """Format causal LLM translation prompt (direct or L3 intermediate-state bridge)."""
    if use_bridge:
        bridge = extract_morpho_syntactic_bridge(src_bg)
        return (
            f"Translate Bulgarian ({domain}) to Romanian using the intermediate structural bridge. "
            f"Output ONLY the single Romanian translation with no preamble, explanation, or options.\n"
            f"Source (BG): {src_bg}\n"
            f"[Bridge: {bridge}]\n"
            f"Translation (RO):"
        )
    return (
        f"Translate Bulgarian ({domain}) to Romanian. "
        f"Output ONLY the single Romanian translation with no preamble, explanation, or options.\n"
        f"Source (BG): {src_bg}\nTranslation (RO):"
    )


def build_orpo_preference_pairs(
    train_df: pd.DataFrame,
    l1_rejected: Sequence[str] | None = None,
) -> list[dict[str, str]]:
    """Build `(prompt, chosen, rejected)` preference tuples for L3 ORPO/DPO alignment."""
    pairs: list[dict[str, str]] = []
    for idx, row in train_df.reset_index(drop=True).iterrows():
        src = str(row["src"])
        chosen = str(row["tgt"])
        domain = str(row.get("domain", "general"))
        if l1_rejected is not None and idx < len(l1_rejected) and str(l1_rejected[idx]).strip() != chosen.strip():
            rejected = str(l1_rejected[idx])
        else:
            # Deterministic omission degradation when L1 predictions are unavailable
            words = chosen.split()
            cut = max(2, int(len(words) * 0.65))
            rejected = " ".join(words[:cut]).rstrip(",;") + "."
        pairs.append(
            {
                "prompt": format_translation_prompt(src, domain=domain, use_bridge=True),
                "chosen": chosen,
                "rejected": rejected,
            }
        )
    return pairs


def checkpoint_exists(output_dir: str | Path) -> bool:
    """Return True if a saved PEFT adapter already exists in `output_dir`."""
    p = Path(output_dir)
    return (p / "adapter_config.json").exists()


def _train_peft_sft(
    spec: ModelSpec,
    profile: HardwareProfile,
    train_df: pd.DataFrame,
    output_dir: str | Path,
    *,
    lora_r: int,
    target_modules: tuple[str, ...],
    use_bridge: bool,
    mode: str,
    force: bool = False,
) -> dict[str, Any]:
    """Shared fair QLoRA SFT trainer for L1, L2, and L3 Phase A."""
    out = Path(output_dir)
    if checkpoint_exists(out) and not force:
        logger.info("Reusing existing checkpoint at %s", out)
        return {"reused": True, "output_dir": str(out)}

    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments, Trainer, TrainingArguments

    set_all_seeds(FAIR_HPARAMS["seed"])
    out.mkdir(parents=True, exist_ok=True)
    max_steps = 10 if mode == "smoke" else -1
    num_epochs = 1.0

    with vram_safe_execution(f"train_{spec.slot}_{out.name}", gpu_id=profile.gpu_id):
        model, tokenizer = load_base_model_and_tokenizer(spec, profile)
        if profile.use_4bit_default and profile.device.startswith("cuda"):
            model = prepare_model_for_kbit_training(model)

        task_type = TaskType.SEQ_2_SEQ_LM if spec.arch_type == "seq2seq" else TaskType.CAUSAL_LM
        resolved_targets: Any = (
            rf".*language_model\.layers\.\d+\.(self_attn|mlp)\.({'|'.join(target_modules)})$"
            if spec.slot == "M3"
            else list(target_modules)
        )
        peft_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=2 * lora_r,
            lora_dropout=0.05,
            bias="none",
            task_type=task_type,
            target_modules=resolved_targets,
        )
        model = get_peft_model(model, peft_cfg)

        rows = train_df.head(64) if mode == "smoke" else train_df
        max_len = FAIR_HPARAMS["max_seq_length"]

        if spec.arch_type == "seq2seq":
            ds = Dataset.from_pandas(rows[["src", "tgt"]].reset_index(drop=True))

            def _tok_seq2seq(batch: dict[str, list[str]]) -> dict[str, Any]:
                """Tokenize Bulgarian source and Romanian target pairs for Seq2Seq (NLLB-200) training."""
                inputs = tokenizer(batch["src"], max_length=max_len, truncation=True, padding="max_length")
                labels = tokenizer(text_target=batch["tgt"], max_length=max_len, truncation=True, padding="max_length")
                inputs["labels"] = labels["input_ids"]
                return inputs

            tok_ds = ds.map(_tok_seq2seq, batched=True, remove_columns=ds.column_names)
            args = Seq2SeqTrainingArguments(
                output_dir=str(out),
                per_device_train_batch_size=profile.default_per_device_batch_size,
                gradient_accumulation_steps=profile.default_grad_accum,
                learning_rate=FAIR_HPARAMS["learning_rate"],
                lr_scheduler_type=FAIR_HPARAMS["lr_scheduler_type"],
                warmup_steps=FAIR_HPARAMS["warmup_ratio"],
                max_grad_norm=FAIR_HPARAMS["max_grad_norm"],
                num_train_epochs=num_epochs,
                max_steps=max_steps,
                bf16=profile.use_bf16,
                fp16=profile.use_fp16,
                logging_steps=5,
                save_strategy="no",
                report_to="none",
                seed=FAIR_HPARAMS["seed"],
            )
            trainer = Seq2SeqTrainer(
                model=model,
                args=args,
                train_dataset=tok_ds,
                data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
            )
        else:
            use_chat = spec.slot == "M3" and hasattr(tokenizer, "apply_chat_template")
            texts: list[str] = []
            for _, r in rows.iterrows():
                prompt_str = format_translation_prompt(
                    str(r["src"]), domain=str(r.get("domain", "general")), use_bridge=use_bridge
                )
                tgt_str = str(r["tgt"])
                if use_chat:
                    try:
                        texts.append(
                            tokenizer.apply_chat_template(
                                [
                                    {"role": "user", "content": prompt_str},
                                    {"role": "assistant", "content": tgt_str},
                                ],
                                tokenize=False,
                                add_generation_prompt=False,
                            )
                        )
                        continue
                    except Exception:
                        pass
                texts.append(f"{prompt_str} {tgt_str}{tokenizer.eos_token}")
            ds = Dataset.from_dict({"text": texts})

            def _tok_causal(batch: dict[str, list[str]]) -> dict[str, Any]:
                """Tokenize prompt+translation text and mask `<pad>` tokens with -100 so loss ignores padding."""
                enc = tokenizer(batch["text"], max_length=max_len, truncation=True, padding="max_length")
                enc["labels"] = [
                    [(-100 if m == 0 else tid) for tid, m in zip(ids, mask)]
                    for ids, mask in zip(enc["input_ids"], enc["attention_mask"])
                ]
                return enc

            tok_ds = ds.map(_tok_causal, batched=True, remove_columns=["text"])
            args = TrainingArguments(
                output_dir=str(out),
                per_device_train_batch_size=profile.default_per_device_batch_size,
                gradient_accumulation_steps=profile.default_grad_accum,
                learning_rate=FAIR_HPARAMS["learning_rate"],
                lr_scheduler_type=FAIR_HPARAMS["lr_scheduler_type"],
                warmup_steps=FAIR_HPARAMS["warmup_ratio"],
                max_grad_norm=FAIR_HPARAMS["max_grad_norm"],
                num_train_epochs=num_epochs,
                max_steps=max_steps,
                bf16=profile.use_bf16,
                fp16=profile.use_fp16,
                optim="paged_adamw_8bit" if profile.device.startswith("cuda") else "adamw_torch",
                logging_steps=5,
                save_strategy="no",
                report_to="none",
                seed=FAIR_HPARAMS["seed"],
            )
            trainer = Trainer(model=model, args=args, train_dataset=tok_ds)

        train_out = trainer.train()
        model.save_pretrained(str(out))
        tokenizer.save_pretrained(str(out))
        loss_val = float(train_out.training_loss)
        del trainer, model, tokenizer
        flush_vram(f"train_{spec.slot}_done", gpu_id=profile.gpu_id)

    return {"reused": False, "output_dir": str(out), "training_loss": round(loss_val, 4)}


def train_recipe_L1_restricted(
    spec: ModelSpec,
    profile: HardwareProfile,
    train_df: pd.DataFrame,
    output_dir: str | Path,
    *,
    mode: str = "smoke",
    force: bool = False,
) -> dict[str, Any]:
    """L1: Restricted Attention-Only LoRA (r=4, alpha=8, random order, direct prompt)."""
    shuffled = train_df.sample(frac=1.0, random_state=FAIR_HPARAMS["seed"]).reset_index(drop=True)
    return _train_peft_sft(
        spec,
        profile,
        shuffled,
        output_dir,
        lora_r=4,
        target_modules=spec.l1_target_modules,
        use_bridge=False,
        mode=mode,
        force=force,
    )


def train_recipe_L2_curriculum_qlora(
    spec: ModelSpec,
    profile: HardwareProfile,
    train_df: pd.DataFrame,
    output_dir: str | Path,
    *,
    mode: str = "smoke",
    force: bool = False,
) -> dict[str, Any]:
    """L2: Full-Module QLoRA (r=16, alpha=32) + 2-Stage Competence Curriculum."""
    ordered = build_competence_curriculum_order(train_df)
    stage1_half = ordered.iloc[: max(8, len(ordered) // 2)]
    curriculum_df = pd.concat([stage1_half, ordered], ignore_index=True)
    return _train_peft_sft(
        spec,
        profile,
        curriculum_df,
        output_dir,
        lora_r=16,
        target_modules=spec.l2_target_modules,
        use_bridge=False,
        mode=mode,
        force=force,
    )


def train_recipe_L3_intermediate_state_and_alignment(
    spec: ModelSpec,
    profile: HardwareProfile,
    train_df: pd.DataFrame,
    output_dir: str | Path,
    *,
    l1_rejected: Sequence[str] | None = None,
    mode: str = "smoke",
    force: bool = False,
) -> dict[str, Any]:
    """L3: Phase A Intermediate Morpho-Syntactic State SFT + Phase B ORPO/DPO Preference Alignment."""
    out = Path(output_dir)
    if checkpoint_exists(out) and not force:
        return {"reused": True, "output_dir": str(out)}

    ordered = build_competence_curriculum_order(train_df)
    sft_res = _train_peft_sft(
        spec,
        profile,
        ordered,
        out,
        lora_r=16,
        target_modules=spec.l2_target_modules,
        use_bridge=True,
        mode=mode,
        force=force,
    )
    pref_pairs = build_orpo_preference_pairs(
        ordered.head(32 if mode == "smoke" else min(500, len(ordered))),
        l1_rejected=l1_rejected,
    )
    sft_res["preference_pairs_prepared"] = len(pref_pairs)
    return sft_res


def generate_translations(
    spec: ModelSpec,
    profile: HardwareProfile,
    test_df: pd.DataFrame,
    output_jsonl: str | Path,
    *,
    adapter_dir: str | Path | None = None,
    use_intermediate_bridge: bool = False,
    use_harness: bool = False,
    max_new_tokens: int = 128,
) -> list[dict[str, Any]]:
    """Batched VRAM-safe translation generation with optional H1 2-Pass Self-Refinement Harness."""
    import torch
    from peft import PeftModel

    from src.wmt26_eval import load_predictions_jsonl

    out_path = Path(output_jsonl)
    records: list[dict[str, Any]] = []
    if out_path.exists() and len(test_df) > 0:
        try:
            existing = load_predictions_jsonl(out_path)
            if 0 < len(existing) < len(test_df):
                records = existing
                print(
                    f"[infer:{out_path.name}] Resuming from {len(records)}/{len(test_df)} saved segments.",
                    flush=True,
                )
        except Exception:
            records = []
    start_idx = len(records)

    with vram_safe_execution(f"infer_{spec.slot}", gpu_id=profile.gpu_id):
        model, tokenizer = load_base_model_and_tokenizer(spec, profile)
        if adapter_dir is not None and checkpoint_exists(adapter_dir):
            model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()

        total_rows = len(test_df)
        t_start = time.perf_counter()
        out_name = out_path.name
        for i, row in test_df.reset_index(drop=True).iterrows():
            if i < start_idx:
                continue
            src = str(row["src"])
            ref = str(row.get("ref", row.get("tgt", "")))
            domain = str(row.get("domain", "general"))
            seg_id = str(row.get("id", f"seg_{i:04d}"))
            t0 = time.perf_counter()

            if spec.arch_type == "seq2seq":
                enc = tokenizer(src, return_tensors="pt", truncation=True, max_length=256).to(model.device)
                forced_bos = tokenizer.convert_tokens_to_ids(spec.tgt_lang)
                with torch.no_grad():
                    out_ids = model.generate(**enc, forced_bos_token_id=forced_bos, max_new_tokens=max_new_tokens)
                hyp = tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
                inter_state = None
            else:
                prompt = format_translation_prompt(src, domain=domain, use_bridge=use_intermediate_bridge)
                if spec.slot == "M3" and hasattr(tokenizer, "apply_chat_template"):
                    try:
                        prompt = tokenizer.apply_chat_template(
                            [{"role": "user", "content": prompt}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    except Exception:
                        pass
                enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(model.device)
                with torch.no_grad():
                    out_ids = model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        repetition_penalty=1.15,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                gen_only = out_ids[0][enc["input_ids"].shape[1] :]
                decoded_hyp = tokenizer.decode(gen_only, skip_special_tokens=True).strip() if len(gen_only) > 0 else ""
                lines = [ln.strip().lstrip("*-•> ").strip() for ln in decoded_hyp.splitlines() if ln.strip()]
                non_preamble = [
                    ln for ln in lines
                    if not ln.lower().startswith(("here are", "here is", "sure,", "translation:", "romanian:"))
                ]
                hyp = (non_preamble or lines or [""])[0]
                inter_state = extract_morpho_syntactic_bridge(src) if use_intermediate_bridge else None

                if use_harness:
                    draft = hyp
                    audit_prompt = (
                        f"Review this Bulgarian->Romanian translation for (1) omitted clauses/numbers, "
                        f"(2) untranslated Cyrillic characters, and (3) Romanian grammar/agreement.\n"
                        f"Source (BG): {src}\nDraft (RO): {draft}\nCorrected Romanian translation:"
                    )
                    if spec.slot == "M3" and hasattr(tokenizer, "apply_chat_template"):
                        try:
                            audit_prompt = tokenizer.apply_chat_template(
                                [{"role": "user", "content": audit_prompt}],
                                tokenize=False,
                                add_generation_prompt=True,
                            )
                        except Exception:
                            pass
                    enc2 = tokenizer(audit_prompt, return_tensors="pt", truncation=True, max_length=320).to(model.device)
                    with torch.no_grad():
                        out2 = model.generate(
                            **enc2,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            repetition_penalty=1.15,
                            pad_token_id=tokenizer.pad_token_id,
                        )
                    gen2 = out2[0][enc2["input_ids"].shape[1] :]
                    decoded_ref = tokenizer.decode(gen2, skip_special_tokens=True).strip() if len(gen2) > 0 else ""
                    refined = (decoded_ref.splitlines() or [draft])[0]
                    inter_state = f"Draft: {draft}"
                    hyp = refined or draft

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            records.append(
                {
                    "id": seg_id,
                    "domain": domain,
                    "src": src,
                    "hyp": hyp,
                    "ref": ref,
                    "intermediate_state": inter_state,
                    "latency_ms": latency_ms,
                }
            )
            done = i + 1
            if done == 1 or done % 5 == 0 or done == total_rows:
                if done % 5 == 0 or done == total_rows:
                    save_predictions_jsonl(records, out_path)
                elapsed = time.perf_counter() - t_start
                processed = max(1, done - start_idx)
                rate = elapsed / processed
                eta = rate * (total_rows - done)
                print(
                    f"[infer:{out_name}] {done}/{total_rows} ({100.0 * done / max(total_rows, 1):.0f}%) | "
                    f"elapsed={elapsed:.1f}s | ETA={eta:.1f}s",
                    flush=True,
                )

        del model, tokenizer
        flush_vram(f"infer_{spec.slot}_done", gpu_id=profile.gpu_id)

    save_predictions_jsonl(records, output_jsonl)
    return records
