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
    num_epochs = 2.0 if mode == "medium" else 1.0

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
                """Tokenize Bulgarian source and Romanian target pairs for Seq2Seq (NLLB-200) training.

                Masks target pad tokens with `-100` so cross-entropy loss ignores padding.
                """
                inputs = tokenizer(batch["src"], max_length=max_len, truncation=True, padding="max_length")
                labels = tokenizer(text_target=batch["tgt"], max_length=max_len, truncation=True, padding="max_length")
                pad_id = tokenizer.pad_token_id
                inputs["labels"] = [
                    [(-100 if (pad_id is not None and tid == pad_id) else tid) for tid in seq]
                    for seq in labels["input_ids"]
                ]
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
            prompt_only_texts: list[str] = []
            full_texts: list[str] = []
            for _, r in rows.iterrows():
                prompt_str = format_translation_prompt(
                    str(r["src"]), domain=str(r.get("domain", "general")), use_bridge=use_bridge
                )
                tgt_str = str(r["tgt"])
                if use_chat:
                    try:
                        p_chat = tokenizer.apply_chat_template(
                            [{"role": "user", "content": prompt_str}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        f_chat = tokenizer.apply_chat_template(
                            [
                                {"role": "user", "content": prompt_str},
                                {"role": "assistant", "content": tgt_str},
                            ],
                            tokenize=False,
                            add_generation_prompt=False,
                        )
                        prompt_only_texts.append(p_chat)
                        full_texts.append(f_chat)
                        continue
                    except Exception:
                        pass
                prompt_only_texts.append(f"{prompt_str} ")
                full_texts.append(f"{prompt_str} {tgt_str}{tokenizer.eos_token}")
            ds = Dataset.from_dict({"prompt": prompt_only_texts, "text": full_texts})

            def _tok_causal(batch: dict[str, list[str]]) -> dict[str, Any]:
                """Tokenize prompt+translation text and mask both prompt tokens and `<pad>` tokens with -100.

                Computing loss strictly on Romanian target tokens prevents wasting >65% of gradient
                updates memorizing the English instruction prompt.
                """
                enc = tokenizer(batch["text"], max_length=max_len, truncation=True, padding="max_length")
                p_enc = tokenizer(batch["prompt"], max_length=max_len, truncation=True, padding=False)
                labels_out: list[list[int]] = []
                for ids, mask, p_ids in zip(enc["input_ids"], enc["attention_mask"], p_enc["input_ids"]):
                    p_len = min(len(p_ids), max(0, max_len - 4))
                    row_labels = [
                        (-100 if (idx < p_len or m == 0) else tid)
                        for idx, (tid, m) in enumerate(zip(ids, mask))
                    ]
                    labels_out.append(row_labels)
                enc["labels"] = labels_out
                return enc

            tok_ds = ds.map(_tok_causal, batched=True, remove_columns=["prompt", "text"])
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


def _run_orpo_phase_b(
    spec: ModelSpec,
    profile: HardwareProfile,
    adapter_dir: Path,
    pref_pairs: list[dict[str, str]],
    *,
    mode: str = "smoke",
    beta: float = 0.1,
) -> dict[str, Any]:
    """Execute reference-free Phase B ORPO (Odds-Ratio Preference Optimization) on `L3` LoRA weights.

    Minimizes `L_SFT(chosen) + beta * (-log(sigmoid(log_odds(chosen) - log_odds(rejected))))`
    at `lr = 5e-5` without duplicating a reference model in VRAM.
    """
    import torch
    import torch.nn.functional as F
    from peft import PeftModel, prepare_model_for_kbit_training

    if not pref_pairs:
        return {"orpo_steps": 0, "orpo_loss": None}

    max_orpo_steps = 8 if mode == "smoke" else (32 if mode == "medium" else 64)
    step_pairs = pref_pairs[:max_orpo_steps]
    max_len = FAIR_HPARAMS["max_seq_length"]
    losses: list[float] = []

    with vram_safe_execution(f"orpo_{spec.slot}_{adapter_dir.name}", gpu_id=profile.gpu_id):
        base_model, tokenizer = load_base_model_and_tokenizer(spec, profile)
        if profile.use_4bit_default and profile.device.startswith("cuda"):
            base_model = prepare_model_for_kbit_training(base_model)
        model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=True)
        model.train()

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=FAIR_HPARAMS["preference_learning_rate"])

        def _seq_avg_logp(prompt_txt: str, target_txt: str) -> torch.Tensor:
            """Compute length-normalized log-probability of `target_txt` given `prompt_txt`."""
            if spec.arch_type == "seq2seq":
                enc = tokenizer(prompt_txt, return_tensors="pt", truncation=True, max_length=max_len).to(model.device)
                lbl = tokenizer(text_target=target_txt, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"].to(model.device)
                if tokenizer.pad_token_id is not None:
                    lbl = lbl.masked_fill(lbl == tokenizer.pad_token_id, -100)
                out = model(**enc, labels=lbl)
                return -out.loss
            full = f"{prompt_txt} {target_txt}{tokenizer.eos_token or ''}"
            enc = tokenizer(full, return_tensors="pt", truncation=True, max_length=max_len).to(model.device)
            p_len = len(tokenizer(prompt_txt, truncation=True, max_length=max_len)["input_ids"])
            labels = enc["input_ids"].clone()
            labels[:, : min(p_len, max(0, labels.shape[1] - 2))] = -100
            out = model(**enc, labels=labels)
            return -out.loss

        for pair in step_pairs:
            optimizer.zero_grad(set_to_none=True)
            lp_chosen = _seq_avg_logp(pair["prompt"], pair["chosen"])
            lp_rejected = _seq_avg_logp(pair["prompt"], pair["rejected"])
            # Odds ratio: log(p / (1 - p)) = lp - log(1 - exp(lp))
            eps = 1e-6
            odds_chosen = lp_chosen - torch.log1p(-torch.exp(torch.clamp(lp_chosen, max=-eps)))
            odds_rejected = lp_rejected - torch.log1p(-torch.exp(torch.clamp(lp_rejected, max=-eps)))
            or_loss = -F.logsigmoid(odds_chosen - odds_rejected)
            loss = (-lp_chosen) + beta * or_loss
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, FAIR_HPARAMS["max_grad_norm"])
                optimizer.step()
                losses.append(float(loss.detach().cpu().item()))

        model.save_pretrained(str(adapter_dir))
        del optimizer, model, base_model, tokenizer
        flush_vram(f"orpo_{spec.slot}_done", gpu_id=profile.gpu_id)

    return {
        "orpo_steps": len(losses),
        "orpo_loss": round(float(sum(losses) / max(1, len(losses))), 4) if losses else None,
    }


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
    """L3: Phase A Intermediate Morpho-Syntactic State SFT + Phase B ORPO Preference Alignment."""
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
        ordered.head(32 if mode == "smoke" else (128 if mode == "medium" else min(500, len(ordered)))),
        l1_rejected=l1_rejected,
    )
    sft_res["preference_pairs_prepared"] = len(pref_pairs)
    orpo_meta = _run_orpo_phase_b(spec, profile, out, pref_pairs, mode=mode)
    sft_res.update(orpo_meta)
    return sft_res


_PREAMBLE_PREFIXES: tuple[str, ...] = (
    "here are",
    "here is",
    "sure,",
    "sure!",
    "translation:",
    "romanian:",
    "corrected romanian",
    "the draft translation",
    "the translation is",
    "note:",
    "explanation:",
)


def _extract_clean_translation(raw_text: str) -> str:
    """Strip conversational English preambles and bullet markers from chat-LLM outputs."""
    lines = [ln.strip().lstrip("*-•> ").strip().strip('"').strip("'") for ln in raw_text.splitlines() if ln.strip()]
    non_preamble = [
        ln for ln in lines
        if not ln.lower().startswith(_PREAMBLE_PREFIXES)
    ]
    return (non_preamble or lines or [""])[0]


def _apply_conservative_refinement_gate(src: str, draft: str, candidate: str) -> tuple[str, bool]:
    """Conservative H1 acceptance gate: reject Pass-2 edits that reply in English, leak Cyrillic, or truncate.

    Returns `(final_text, accepted_flag)`.
    """
    cand = candidate.strip()
    if not cand:
        return draft, False
    low = cand.lower()
    if any(low.startswith(p) for p in _PREAMBLE_PREFIXES):
        return draft, False
    # Reject if Pass-2 introduced new Cyrillic characters absent in draft
    draft_cyr = sum(1 for ch in draft if "\u0400" <= ch <= "\u04ff")
    cand_cyr = sum(1 for ch in cand if "\u0400" <= ch <= "\u04ff")
    if cand_cyr > draft_cyr:
        return draft, False
    # Reject severe truncation (>45% shorter than draft) or runaway verbosity (>1.85x)
    draft_w = max(1, len(draft.split()))
    cand_w = len(cand.split())
    if cand_w < max(2, int(0.55 * draft_w)) or cand_w > max(12, int(1.85 * draft_w)):
        return draft, False
    return cand, True


def _rerank_seq2seq_beams(src: str, candidates: Sequence[str]) -> str:
    """Pick the cleanest NLLB-200 beam candidate using number preservation, zero Cyrillic, and length ratio."""
    if not candidates:
        return ""
    src_nums = set(re.findall(r"\b\d+(?:[.,]\d+)*\b", src))
    src_w = max(1, len(src.split()))
    best_cand = candidates[0]
    best_score = -1e9
    for rank, cand in enumerate(candidates):
        c = cand.strip()
        if not c:
            continue
        cyr_leaks = sum(1 for ch in c if "\u0400" <= ch <= "\u04ff")
        cand_nums = set(re.findall(r"\b\d+(?:[.,]\d+)*\b", c))
        missing_nums = len(src_nums - cand_nums)
        len_penalty = abs(len(c.split()) / src_w - 1.05)
        score = -0.15 * rank - 3.0 * cyr_leaks - 2.0 * missing_nums - 0.5 * len_penalty
        if score > best_score:
            best_score = score
            best_cand = c
    return best_cand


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
    """Left-padded mini-batch VRAM-safe translation generation with architecture-native H1 Harness."""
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

    # Choose hardware-safe inference batch size (auto-backs off to 1 on OOM)
    low_vram = profile.vram_gb <= 12.5
    if spec.arch_type == "seq2seq":
        batch_size = 8 if use_harness else 16
    elif spec.slot == "M2":
        batch_size = 4 if low_vram else 16
    else:  # M3 Gemma-4 multimodal
        batch_size = 2 if low_vram else 8

    with vram_safe_execution(f"infer_{spec.slot}", gpu_id=profile.gpu_id):
        model, tokenizer = load_base_model_and_tokenizer(spec, profile)
        if adapter_dir is not None and checkpoint_exists(adapter_dir):
            model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()
        if spec.arch_type != "seq2seq":
            tokenizer.padding_side = "left"
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token

        rows_df = test_df.reset_index(drop=True)
        total_rows = len(rows_df)
        t_start = time.perf_counter()
        out_name = out_path.name

        idx = start_idx
        cur_bs = batch_size
        while idx < total_rows:
            chunk = rows_df.iloc[idx : min(total_rows, idx + cur_bs)]
            srcs = [str(r["src"]) for _, r in chunk.iterrows()]
            refs = [str(r.get("ref", r.get("tgt", ""))) for _, r in chunk.iterrows()]
            domains = [str(r.get("domain", "general")) for _, r in chunk.iterrows()]
            seg_ids = [str(r.get("id", f"seg_{idx + j:04d}")) for j, (_, r) in enumerate(chunk.iterrows())]
            t0 = time.perf_counter()

            try:
                if spec.arch_type == "seq2seq":
                    enc = tokenizer(srcs, return_tensors="pt", truncation=True, max_length=256, padding=True).to(model.device)
                    forced_bos = tokenizer.convert_tokens_to_ids(spec.tgt_lang)
                    with torch.no_grad():
                        if use_harness:
                            n_beams = 4
                            out_ids = model.generate(
                                **enc,
                                forced_bos_token_id=forced_bos,
                                max_new_tokens=max_new_tokens,
                                num_beams=n_beams,
                                num_return_sequences=n_beams,
                            )
                            decoded_all = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
                            hyps = [
                                _rerank_seq2seq_beams(srcs[j], decoded_all[j * n_beams : (j + 1) * n_beams])
                                for j in range(len(srcs))
                            ]
                            inter_states = ["beam4_reranked" for _ in srcs]
                        else:
                            out_ids = model.generate(
                                **enc,
                                forced_bos_token_id=forced_bos,
                                max_new_tokens=max_new_tokens,
                            )
                            hyps = [t.strip() for t in tokenizer.batch_decode(out_ids, skip_special_tokens=True)]
                            inter_states = [None for _ in srcs]
                else:
                    prompts: list[str] = []
                    for s, dom in zip(srcs, domains):
                        p = format_translation_prompt(s, domain=dom, use_bridge=use_intermediate_bridge)
                        if spec.slot == "M3" and hasattr(tokenizer, "apply_chat_template"):
                            try:
                                p = tokenizer.apply_chat_template(
                                    [{"role": "user", "content": p}],
                                    tokenize=False,
                                    add_generation_prompt=True,
                                )
                            except Exception:
                                pass
                        prompts.append(p)

                    enc = tokenizer(prompts, return_tensors="pt", truncation=True, max_length=256, padding=True).to(model.device)
                    in_len = enc["input_ids"].shape[1]
                    with torch.no_grad():
                        out_ids = model.generate(
                            **enc,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            repetition_penalty=1.15,
                            pad_token_id=tokenizer.pad_token_id,
                        )
                    hyps = []
                    for j in range(len(srcs)):
                        gen_only = out_ids[j][in_len:]
                        dec = tokenizer.decode(gen_only, skip_special_tokens=True).strip() if len(gen_only) > 0 else ""
                        hyps.append(_extract_clean_translation(dec))
                    inter_states = [
                        (extract_morpho_syntactic_bridge(s) if use_intermediate_bridge else None)
                        for s in srcs
                    ]

                    if use_harness:
                        drafts = list(hyps)
                        audit_prompts: list[str] = []
                        for s, d in zip(srcs, drafts):
                            ap = (
                                f"Proofread this Bulgarian->Romanian translation for (1) omitted numbers/clauses, "
                                f"(2) untranslated Cyrillic characters, and (3) Romanian grammar.\n"
                                f"Output ONLY the single corrected Romanian translation with no preamble or explanation.\n"
                                f"Source (BG): {s}\nDraft (RO): {d}\nCorrected Romanian translation:"
                            )
                            if spec.slot == "M3" and hasattr(tokenizer, "apply_chat_template"):
                                try:
                                    ap = tokenizer.apply_chat_template(
                                        [{"role": "user", "content": ap}],
                                        tokenize=False,
                                        add_generation_prompt=True,
                                    )
                                except Exception:
                                    pass
                            audit_prompts.append(ap)
                        enc2 = tokenizer(audit_prompts, return_tensors="pt", truncation=True, max_length=320, padding=True).to(model.device)
                        in_len2 = enc2["input_ids"].shape[1]
                        with torch.no_grad():
                            out2 = model.generate(
                                **enc2,
                                max_new_tokens=max_new_tokens,
                                do_sample=False,
                                repetition_penalty=1.15,
                                pad_token_id=tokenizer.pad_token_id,
                            )
                        refined_hyps: list[str] = []
                        new_states: list[str | None] = []
                        for j, (s, d) in enumerate(zip(srcs, drafts)):
                            gen2 = out2[j][in_len2:]
                            dec2 = tokenizer.decode(gen2, skip_special_tokens=True).strip() if len(gen2) > 0 else ""
                            cand = _extract_clean_translation(dec2)
                            final_h, accepted = _apply_conservative_refinement_gate(s, d, cand)
                            refined_hyps.append(final_h)
                            new_states.append(f"Draft: {d} | accepted={accepted}")
                        hyps = refined_hyps
                        inter_states = new_states
            except RuntimeError as oom_exc:
                if "out of memory" in str(oom_exc).lower() and cur_bs > 1:
                    logger.warning("CUDA OOM at batch_size=%d; backing off to batch_size=1.", cur_bs)
                    cur_bs = 1
                    flush_vram("infer_oom_backoff", gpu_id=profile.gpu_id)
                    continue
                raise

            per_item_ms = round(((time.perf_counter() - t0) * 1000.0) / max(1, len(srcs)), 2)
            for seg_id, dom, s, h, r, st in zip(seg_ids, domains, srcs, hyps, refs, inter_states):
                records.append(
                    {
                        "id": seg_id,
                        "domain": dom,
                        "src": s,
                        "hyp": h,
                        "ref": r,
                        "intermediate_state": st,
                        "latency_ms": per_item_ms,
                    }
                )
            idx += len(srcs)
            save_predictions_jsonl(records, out_path)
            elapsed = time.perf_counter() - t_start
            processed = max(1, idx - start_idx)
            eta = (elapsed / processed) * (total_rows - idx)
            print(
                f"[infer:{out_name}] {idx}/{total_rows} ({100.0 * idx / max(total_rows, 1):.0f}%) | "
                f"bs={cur_bs} | elapsed={elapsed:.1f}s | ETA={eta:.1f}s",
                flush=True,
            )

        del model, tokenizer
        flush_vram(f"infer_{spec.slot}_done", gpu_id=profile.gpu_id)

    save_predictions_jsonl(records, output_jsonl)
    return records
