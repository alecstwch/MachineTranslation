"""Experiment 1 CLI Runner (Factor G — Genetics: Model Architecture & Inductive Bias).

Holds Dataset (D2) and Learning Recipe (L1) strictly constant while varying:
- M1: Legacy Seq2Seq Encoder-Decoder (NLLB-200)
- M2: General-Purpose Decoder-Only LLM (Qwen2.5 — reuses Exp 3 checkpoint if present)
- M3: 2026 Compact Multilingual LLM (Gemma 4 E4B / 12B)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.hardware import (
    ensure_project_dirs,
    get_cache_dir,
    get_checkpoint_dir,
    get_hardware_profile,
    get_run_tag,
    gpu_lock,
    resolve_data_file,
    save_dual_eval_json,
    set_all_seeds,
)
from src.model_registry import get_model_spec
from src.training_recipes import generate_translations, train_recipe_L1_restricted
from src.wmt26_eval import (
    load_cached_system_predictions,
    load_predictions_jsonl,
    save_cached_system_predictions,
    save_predictions_jsonl,
    score_or_load_cached_metrics,
)
from src.wmt26_meta import (
    paired_bootstrap_resampling,
    source_length_quartile_scores,
    wmt_greedy_clustering,
    word_frequency_bucket_f1,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _dry_run_predictions(test_df: pd.DataFrame, quality_level: float, out_jsonl: Path) -> list[dict[str, Any]]:
    """Generate deterministic synthetic predictions for fast offline pipeline smoke tests."""
    recs = []
    for i, row in test_df.reset_index(drop=True).iterrows():
        ref = str(row.get("ref", row.get("tgt", "")))
        words = ref.split()
        keep = max(2, int(len(words) * quality_level))
        recs.append(
            {
                "id": str(row.get("id", f"seg_{i:04d}")),
                "domain": str(row.get("domain", "general")),
                "src": str(row["src"]),
                "hyp": " ".join(words[:keep]),
                "ref": ref,
                "intermediate_state": None,
                "latency_ms": 15.0,
            }
        )
    save_predictions_jsonl(recs, out_jsonl)
    return recs


def main() -> None:
    """Run Experiment 1 (Genetics): compare M1 (NLLB-200), M2 (Qwen2.5), and M3 (Gemma 4) on fixed D2 and L1."""
    parser = argparse.ArgumentParser(description="Exp 1 (Genetics): M1 vs M2 vs M3 on fixed D2, L1")
    parser.add_argument("--mode", choices=["smoke", "medium", "full"], default="smoke")
    parser.add_argument("--tier", choices=["standard", "large"], default="standard")
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--judge-backend", choices=["ollama", "api", "none"], default="none")
    parser.add_argument("--dry-run-smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse existing prediction JSONL files if complete")
    args = parser.parse_args()

    set_all_seeds(42)
    ensure_project_dirs(ROOT)
    profile = get_hardware_profile(gpu_id=args.gpu)
    run_tag = get_run_tag(args.mode, profile, tier=args.tier)
    cache_dir = get_cache_dir(ROOT, args.mode, tier=args.tier)
    train_df = pd.read_parquet(resolve_data_file(ROOT, "D2.parquet", args.mode, tier=args.tier))
    flores_df = pd.read_parquet(resolve_data_file(ROOT, "flores200_devtest.parquet", args.mode, tier=args.tier))
    import re
    train_vocab = Counter(w.lower() for t in train_df["tgt"].astype(str) for w in re.findall(r"\w+", t))

    systems_out: dict[str, Any] = {}
    ood_seg_scores: dict[str, list[float]] = {}
    dry_qualities = {"M1": 0.72, "M2": 0.84, "M3": 0.94}

    with gpu_lock(gpu_id=args.gpu, lock_dir=ROOT / "outputs"):
        # Pass 1: Train/infer all models first (keeps memory clean before M3 loads)
        staged: list[tuple[str, Any, str, list[dict[str, Any]], dict[str, Any]]] = []
        for slot in ("M1", "M2", "M3"):
            spec = get_model_spec(slot, tier=args.tier)
            sys_id = f"{slot}_L1_D2"
            ckpt_dir = get_checkpoint_dir(ROOT, args.mode, args.tier, sys_id)
            ood_jsonl = ROOT / f"outputs/predictions/exp1_genetics/{sys_id}_flores_ood_{run_tag}.jsonl"

            if args.dry_run_smoke:
                train_meta = {"reused": False, "dry_run": True}
                ood_recs = _dry_run_predictions(flores_df, dry_qualities[slot], ood_jsonl)
            else:
                cached_ood = (
                    load_cached_system_predictions(cache_dir, sys_id, "flores_ood", len(flores_df), dest_jsonl=ood_jsonl)
                    if (args.resume and not args.force)
                    else None
                )
                if cached_ood is not None:
                    logger.info("Reusing cached predictions for %s (%d rows)", sys_id, len(cached_ood))
                    train_meta = {"reused_predictions": True}
                    ood_recs = cached_ood
                elif args.resume and not args.force and ood_jsonl.exists() and len(load_predictions_jsonl(ood_jsonl)) == len(flores_df):
                    ood_recs = load_predictions_jsonl(ood_jsonl)
                    save_cached_system_predictions(cache_dir, sys_id, "flores_ood", ood_recs)
                    train_meta = {"reused_predictions": True}
                else:
                    train_meta = train_recipe_L1_restricted(spec, profile, train_df, ckpt_dir, mode=args.mode, force=args.force)
                    ood_recs = generate_translations(
                        spec,
                        profile,
                        flores_df,
                        ood_jsonl,
                        adapter_dir=ckpt_dir,
                        max_new_tokens=64 if args.mode == "smoke" else 128,
                    )
                    save_cached_system_predictions(cache_dir, sys_id, "flores_ood", ood_recs)
            staged.append((slot, spec, sys_id, ood_recs, train_meta))

        # Pass 2: Score all predictions sequentially (using shared neural-eval cache)
        for slot, spec, sys_id, ood_recs, train_meta in staged:
            srcs = [r["src"] for r in ood_recs]
            hyps = [r["hyp"] for r in ood_recs]
            refs = [r["ref"] for r in ood_recs]
            scored = score_or_load_cached_metrics(
                cache_dir,
                sys_id,
                "flores_ood",
                ood_recs,
                gpu_id=args.gpu,
                dry_run_smoke=args.dry_run_smoke,
                force=args.force,
            )
            seg_scores = scored["segment"]["cesa"]

            ood_seg_scores[sys_id] = seg_scores
            systems_out[sys_id] = {
                "model": slot,
                "hf_id": spec.hf_id,
                "arch_type": spec.arch_type,
                "recipe": "L1",
                "data": "D2",
                "harness": "H0",
                "train_meta": train_meta,
                "ood_flores": {
                    "lexical": scored["lexical"],
                    "neural": scored["neural"],
                    "wmt26_judge": scored["wmt26_judge"],
                },
                "compare_mt_freq_f1": word_frequency_bucket_f1(refs, hyps, train_vocab),
                "wmt26_fig3_length_quartiles": source_length_quartile_scores(srcs, seg_scores),
            }

    payload = {
        "experiment": "exp1_genetics_models",
        "mode": args.mode,
        "tier": args.tier,
        "dry_run_smoke": args.dry_run_smoke,
        "hardware_profile": profile.to_dict(),
        "systems": systems_out,
        "bootstrap": {
            "M2_vs_M1": paired_bootstrap_resampling(ood_seg_scores["M2_L1_D2"], ood_seg_scores["M1_L1_D2"], n_bootstraps=2000),
            "M3_vs_M2": paired_bootstrap_resampling(ood_seg_scores["M3_L1_D2"], ood_seg_scores["M2_L1_D2"], n_bootstraps=2000),
            "M3_vs_M1": paired_bootstrap_resampling(ood_seg_scores["M3_L1_D2"], ood_seg_scores["M1_L1_D2"], n_bootstraps=2000),
        },
        "wmt_clusters": wmt_greedy_clustering(ood_seg_scores, n_perms=2000),
    }
    tagged, _ = save_dual_eval_json(
        payload, "exp1_genetics_results", args.mode, profile, ROOT / "outputs/evaluations", tier=args.tier
    )
    logger.info("Saved %s", tagged)


if __name__ == "__main__":
    main()
