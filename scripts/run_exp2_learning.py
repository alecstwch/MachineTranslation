"""Experiment 2 CLI Runner (Factor L & H — Learning Recipes, Intermediate States & Harness).

Centerpiece rebuttal holding BOTH Model (M2) and Dataset (D2) 100% constant:
- L0: Zero-shot pre-trained baseline
- L1: Restricted attention-only LoRA (reused from Exp 3 if present)
- L2: Full-module QLoRA (r=16) + 2-Stage Competence Curriculum
- L3: Intermediate Morpho-Syntactic State SFT + ORPO Preference Alignment
- L3+H1: L3 + 2-Pass Self-Refinement Inference Harness
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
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
from src.training_recipes import (
    extract_morpho_syntactic_bridge,
    generate_translations,
    train_recipe_L1_restricted,
    train_recipe_L2_curriculum_qlora,
    train_recipe_L3_intermediate_state_and_alignment,
)
from src.wmt26_eval import (
    load_cached_system_predictions,
    load_predictions_jsonl,
    save_cached_system_predictions,
    save_predictions_jsonl,
    score_or_load_cached_metrics,
)
from src.wmt26_meta import paired_bootstrap_resampling, wmt_greedy_clustering

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _dry_run_predictions(
    test_df: pd.DataFrame,
    quality_level: float,
    out_jsonl: Path,
    *,
    with_bridge: bool = False,
    with_harness: bool = False,
) -> list[dict[str, Any]]:
    """Generate deterministic synthetic predictions for fast offline pipeline smoke tests."""
    recs = []
    for i, row in test_df.reset_index(drop=True).iterrows():
        src = str(row["src"])
        ref = str(row.get("ref", row.get("tgt", "")))
        words = ref.split()
        keep = max(2, int(len(words) * quality_level))
        inter = None
        if with_bridge:
            inter = extract_morpho_syntactic_bridge(src)
        if with_harness:
            inter = f"Draft: {' '.join(words[: max(2, keep - 2)])}"
        recs.append(
            {
                "id": str(row.get("id", f"seg_{i:04d}")),
                "domain": str(row.get("domain", "general")),
                "src": src,
                "hyp": " ".join(words[:keep]),
                "ref": ref,
                "intermediate_state": inter,
                "latency_ms": 18.0 if with_harness else 12.0,
            }
        )
    save_predictions_jsonl(recs, out_jsonl)
    return recs


def main() -> None:
    """Run Experiment 2 (Learning): step through L0 -> L1 -> L2 -> L3 -> L3+H1 on fixed M2 and D2."""
    parser = argparse.ArgumentParser(description="Exp 2 (Learning): L0->L1->L2->L3->L3+H1 on fixed M2, D2")
    parser.add_argument("--mode", choices=["smoke", "medium", "full"], default="smoke")
    parser.add_argument("--tier", choices=["standard", "large"], default="standard")
    parser.add_argument("--gpu", type=int, default=2)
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
    spec = get_model_spec("M2", tier=args.tier)
    train_df = pd.read_parquet(resolve_data_file(ROOT, "D2.parquet", args.mode, tier=args.tier))
    flores_df = pd.read_parquet(resolve_data_file(ROOT, "flores200_devtest.parquet", args.mode, tier=args.tier))

    stages = [
        ("M2_L0_D2", "L0", "H0", 0.58),
        ("M2_L1_D2", "L1", "H0", 0.74),
        ("M2_L2_D2", "L2", "H0", 0.84),
        ("M2_L3_D2", "L3", "H0", 0.92),
        ("M2_L3_D2_H1", "L3", "H1", 0.98),
    ]
    systems_out: dict[str, Any] = {}
    ood_seg_scores: dict[str, list[float]] = {}

    with gpu_lock(gpu_id=args.gpu, lock_dir=ROOT / "outputs"):
        for sys_id, recipe, harness, dry_q in stages:
            ckpt_dir = get_checkpoint_dir(ROOT, args.mode, args.tier, f"M2_{recipe}_D2")
            ood_jsonl = ROOT / f"outputs/predictions/exp2_learning/{sys_id}_flores_ood_{run_tag}.jsonl"

            if args.dry_run_smoke:
                train_meta = {"reused": False, "dry_run": True}
                ood_recs = _dry_run_predictions(
                    flores_df,
                    dry_q,
                    ood_jsonl,
                    with_bridge=(recipe == "L3"),
                    with_harness=(harness == "H1"),
                )
            else:
                cached = (
                    load_cached_system_predictions(cache_dir, sys_id, "flores_ood", len(flores_df), dest_jsonl=ood_jsonl)
                    if (args.resume and not args.force)
                    else None
                )
                if cached is not None:
                    logger.info("Reusing cached predictions for %s (%d rows)", sys_id, len(cached))
                    train_meta = {"reused_predictions": True}
                    ood_recs = cached
                else:
                    max_tok = 64 if args.mode == "smoke" else 128
                    if recipe == "L0":
                        train_meta = {"zeroshot": True}
                        ood_recs = generate_translations(spec, profile, flores_df, ood_jsonl, adapter_dir=None, max_new_tokens=max_tok)
                    elif recipe == "L1":
                        train_meta = train_recipe_L1_restricted(spec, profile, train_df, ckpt_dir, mode=args.mode, force=args.force)
                        ood_recs = generate_translations(spec, profile, flores_df, ood_jsonl, adapter_dir=ckpt_dir, max_new_tokens=max_tok)
                    elif recipe == "L2":
                        train_meta = train_recipe_L2_curriculum_qlora(spec, profile, train_df, ckpt_dir, mode=args.mode, force=args.force)
                        ood_recs = generate_translations(spec, profile, flores_df, ood_jsonl, adapter_dir=ckpt_dir, max_new_tokens=max_tok)
                    else:
                        train_meta = train_recipe_L3_intermediate_state_and_alignment(
                            spec, profile, train_df, ckpt_dir, mode=args.mode, force=args.force
                        )
                        ood_recs = generate_translations(
                            spec,
                            profile,
                            flores_df,
                            ood_jsonl,
                            adapter_dir=ckpt_dir,
                            use_intermediate_bridge=True,
                            use_harness=(harness == "H1"),
                            max_new_tokens=max_tok,
                        )
                    save_cached_system_predictions(cache_dir, sys_id, "flores_ood", ood_recs)

            scored = score_or_load_cached_metrics(
                cache_dir, sys_id, "flores_ood", ood_recs,
                gpu_id=args.gpu, dry_run_smoke=args.dry_run_smoke, force=args.force,
            )
            seg_scores = scored["segment"]["cesa"]
            ood_seg_scores[sys_id] = seg_scores
            systems_out[sys_id] = {
                "model": "M2",
                "recipe": recipe,
                "data": "D2",
                "harness": harness,
                "train_meta": train_meta,
                "ood_flores": {
                    "lexical": scored["lexical"],
                    "neural": scored["neural"],
                    "wmt26_judge": scored["wmt26_judge"],
                },
            }

    step_pairs = [
        ("L1_vs_L0", "M2_L1_D2", "M2_L0_D2"),
        ("L2_vs_L1", "M2_L2_D2", "M2_L1_D2"),
        ("L3_vs_L2", "M2_L3_D2", "M2_L2_D2"),
        ("L3H1_vs_L3", "M2_L3_D2_H1", "M2_L3_D2"),
    ]
    bootstrap = {
        k: paired_bootstrap_resampling(ood_seg_scores[a], ood_seg_scores[b], n_bootstraps=2000)
        for k, a, b in step_pairs
    }
    payload = {
        "experiment": "exp2_learning_recipes",
        "mode": args.mode,
        "tier": args.tier,
        "dry_run_smoke": args.dry_run_smoke,
        "hardware_profile": profile.to_dict(),
        "systems": systems_out,
        "bootstrap_sequential": bootstrap,
        "wmt_clusters": wmt_greedy_clustering(ood_seg_scores, n_perms=2000),
    }
    tagged, _ = save_dual_eval_json(payload, "exp2_learning_results", args.mode, profile, ROOT / "outputs/evaluations", tier=args.tier)
    logger.info("Saved %s", tagged)


if __name__ == "__main__":
    main()
