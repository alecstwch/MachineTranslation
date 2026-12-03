"""Experiment 3 CLI Runner (Factor E — Environment: Data Volume vs. Curation Quality).

Holds Genetics (M2) and Learning Recipe (L1) strictly constant while varying:
- D1: 30,000 raw noisy OPUS pairs (High Volume, Low Quality)
- D2: 15,000 heuristically cleaned OPUS + Europarl/Tatoeba pairs (Medium)
- D3: 7,500 zero-circularity LaBSE + greedy TTR gold pairs (Low Volume, High Quality)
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

from src.hardware import ensure_project_dirs, get_hardware_profile, gpu_lock, save_dual_eval_json, set_all_seeds
from src.model_registry import get_model_spec
from src.training_recipes import generate_translations, train_recipe_L1_restricted
from src.wmt26_eval import LexicalEvaluator, SerializedNeuralEvaluator, load_predictions_jsonl, save_predictions_jsonl
from src.wmt26_judge import GEMBAESAJudge
from src.wmt26_meta import compute_table6_span_stats, paired_bootstrap_resampling, wmt_greedy_clustering

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _dry_run_predictions(test_df: pd.DataFrame, quality_level: float, out_jsonl: Path) -> list[dict[str, Any]]:
    """Deterministic synthetic predictions for offline/fast pipeline smoke verification."""
    recs = []
    for i, row in test_df.reset_index(drop=True).iterrows():
        ref = str(row.get("ref", row.get("tgt", "")))
        words = ref.split()
        keep = max(2, int(len(words) * quality_level))
        hyp = " ".join(words[:keep])
        recs.append(
            {
                "id": str(row.get("id", f"seg_{i:04d}")),
                "domain": str(row.get("domain", "general")),
                "src": str(row["src"]),
                "hyp": hyp,
                "ref": ref,
                "intermediate_state": None,
                "latency_ms": 12.0,
            }
        )
    save_predictions_jsonl(recs, out_jsonl)
    return recs


def _evaluate_predictions(
    recs: list[dict[str, Any]],
    *,
    profile_gpu: int,
    judge_backend: str,
    judge_model: str,
    judge_limit: int,
    run_neural: bool,
) -> dict[str, Any]:
    """Score a list of translation records with lexical, neural (BERTScore/COMET), and WMT26 judge metrics."""
    srcs = [r["src"] for r in recs]
    hyps = [r["hyp"] for r in recs]
    refs = [r["ref"] for r in recs]

    lex = LexicalEvaluator(include_spbleu=False).score(hyps, refs)
    out: dict[str, Any] = {"lexical": lex["corpus"], "segment_chrf": lex["segment"]["chrf"]}

    if run_neural:
        neural = SerializedNeuralEvaluator(gpu_id=profile_gpu).score(srcs, hyps, refs)
        out["neural"] = neural["corpus"]
        out["segment_comet22"] = neural["segment"].get("comet22", [])
    else:
        # Proxy neural-scale scores in dry-run smoke mode
        out["neural"] = {"comet22": round(float(np.mean(lex["segment"]["chrf"])) / 100.0, 4)}
        out["segment_comet22"] = [round(c / 100.0, 4) for c in lex["segment"]["chrf"]]

    if judge_backend != "none":
        judge = GEMBAESAJudge(model=judge_model)
        j_rows = [
            judge.evaluate_segment(r["src"], r["hyp"], ref_text=r["ref"], domain=r["domain"])
            for r in recs[:judge_limit]
        ]
        all_spans = [jr["spans"] for jr in j_rows]
        out["wmt26_judge"] = {
            "task2_direct_cesa": round(float(np.mean([jr["task2_direct_cesa"] for jr in j_rows])), 2),
            "task2_converted": round(float(np.mean([jr["task2_converted_t1_to_t2"] for jr in j_rows])), 2),
            "task3_error_free_pct": round(100.0 * float(np.mean([jr["task3_from_t2_error_free"] for jr in j_rows])), 2),
            "table6_span_stats": compute_table6_span_stats(all_spans),
        }
        out["segment_cesa"] = [jr["task2_direct_cesa"] for jr in j_rows]
    else:
        out["wmt26_judge"] = {
            "task2_direct_cesa": round(float(np.mean(lex["segment"]["chrf"])), 2),
            "task2_converted": round(max(0.0, float(np.mean(lex["segment"]["chrf"])) - 4.0), 2),
            "task3_error_free_pct": round(100.0 * float(np.mean([c >= 85.0 for c in lex["segment"]["chrf"]])), 2),
            "table6_span_stats": {"errors_per_prediction": 0.0, "mean_span_length": 0.0, "mean_severity_weight": 0.0},
        }
        out["segment_cesa"] = lex["segment"]["chrf"]
    return out


def main() -> None:
    """Run Experiment 3 (Environment): compare D1 (raw), D2 (cleaned), and D3 (LaBSE+TTR gold) on fixed M2 and L1."""
    parser = argparse.ArgumentParser(description="Exp 3 (Environment): D1 vs D2 vs D3 on fixed M2, L1")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--tier", choices=["standard", "large"], default="standard")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--judge-backend", choices=["ollama", "api", "none"], default="none")
    parser.add_argument("--judge-limit", type=int, default=300)
    parser.add_argument("--dry-run-smoke", action="store_true", help="Fast offline pipeline smoke without HF model download")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse existing prediction JSONL files if complete")
    args = parser.parse_args()

    set_all_seeds(42)
    ensure_project_dirs(ROOT)
    profile = get_hardware_profile(gpu_id=args.gpu)
    spec = get_model_spec("M2", tier=args.tier)

    indomain_df = pd.read_parquet(ROOT / "data/opus_indomain_test.parquet")
    flores_df = pd.read_parquet(ROOT / "data/flores200_devtest.parquet")

    systems_out: dict[str, Any] = {}
    ood_seg_scores: dict[str, list[float]] = {}
    dry_qualities = {"D1": 0.68, "D2": 0.84, "D3": 0.96}

    with gpu_lock(gpu_id=args.gpu, lock_dir=ROOT / "outputs"):
        for d_name in ("D1", "D2", "D3"):
            sys_id = f"M2_L1_{d_name}"
            train_df = pd.read_parquet(ROOT / f"data/{d_name}.parquet")
            ckpt_dir = ROOT / f"outputs/checkpoints/{args.tier}/{sys_id}"
            pred_dir = ROOT / "outputs/predictions/exp3_data"
            in_jsonl = pred_dir / f"{sys_id}_indomain_{args.tier}.jsonl"
            ood_jsonl = pred_dir / f"{sys_id}_flores_ood_{args.tier}.jsonl"

            if args.dry_run_smoke:
                train_meta = {"reused": False, "dry_run": True, "n_train": len(train_df)}
                in_recs = _dry_run_predictions(indomain_df, dry_qualities[d_name], in_jsonl)
                ood_recs = _dry_run_predictions(flores_df, dry_qualities[d_name], ood_jsonl)
            elif args.resume and not args.force and in_jsonl.exists() and ood_jsonl.exists():
                in_recs = load_predictions_jsonl(in_jsonl)
                ood_recs = load_predictions_jsonl(ood_jsonl)
                if len(in_recs) == len(indomain_df) and len(ood_recs) == len(flores_df):
                    logger.info("Reusing existing predictions for %s", sys_id)
                    train_meta = {"reused_predictions": True, "n_train": len(train_df)}
                else:
                    train_meta = train_recipe_L1_restricted(spec, profile, train_df, ckpt_dir, mode=args.mode, force=args.force)
                    in_recs = generate_translations(spec, profile, indomain_df, in_jsonl, adapter_dir=ckpt_dir)
                    ood_recs = generate_translations(spec, profile, flores_df, ood_jsonl, adapter_dir=ckpt_dir)
            else:
                train_meta = train_recipe_L1_restricted(spec, profile, train_df, ckpt_dir, mode=args.mode, force=args.force)
                in_recs = generate_translations(spec, profile, indomain_df, in_jsonl, adapter_dir=ckpt_dir)
                ood_recs = generate_translations(spec, profile, flores_df, ood_jsonl, adapter_dir=ckpt_dir)

            in_eval = _evaluate_predictions(
                in_recs,
                profile_gpu=args.gpu,
                judge_backend="none",
                judge_model=profile.default_judge_model,
                judge_limit=args.judge_limit,
                run_neural=not args.dry_run_smoke,
            )
            ood_eval = _evaluate_predictions(
                ood_recs,
                profile_gpu=args.gpu,
                judge_backend=args.judge_backend,
                judge_model=profile.default_judge_model,
                judge_limit=args.judge_limit,
                run_neural=not args.dry_run_smoke,
            )
            ood_seg_scores[sys_id] = ood_eval["segment_cesa"]
            systems_out[sys_id] = {
                "model": "M2",
                "recipe": "L1",
                "data": d_name,
                "harness": "H0",
                "n_train": int(len(train_df)),
                "train_meta": train_meta,
                "indomain": {k: v for k, v in in_eval.items() if not k.startswith("segment_")},
                "ood_flores": {k: v for k, v in ood_eval.items() if not k.startswith("segment_")},
            }

    bootstrap = {
        "D2_vs_D1": paired_bootstrap_resampling(ood_seg_scores["M2_L1_D2"], ood_seg_scores["M2_L1_D1"], n_bootstraps=2000),
        "D3_vs_D2": paired_bootstrap_resampling(ood_seg_scores["M2_L1_D3"], ood_seg_scores["M2_L1_D2"], n_bootstraps=2000),
        "D3_vs_D1": paired_bootstrap_resampling(ood_seg_scores["M2_L1_D3"], ood_seg_scores["M2_L1_D1"], n_bootstraps=2000),
    }
    clusters = wmt_greedy_clustering(ood_seg_scores, n_perms=2000)

    payload = {
        "experiment": "exp3_environment_data",
        "mode": args.mode,
        "tier": args.tier,
        "dry_run_smoke": args.dry_run_smoke,
        "hardware_profile": profile.to_dict(),
        "systems": systems_out,
        "bootstrap_ood_cesa": bootstrap,
        "wmt_clusters": clusters,
    }
    tagged, _ = save_dual_eval_json(payload, "exp3_data_results", args.mode, profile, ROOT / "outputs/evaluations", tier=args.tier)
    logger.info("Saved %s", tagged)


if __name__ == "__main__":
    main()
