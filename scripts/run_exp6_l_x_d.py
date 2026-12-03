"""Experiment 6 CLI Runner (Combo 2+3: Learning Recipe x Environment / Recipe x Data 3x3 grid)."""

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
import statsmodels.api as sm
from statsmodels.formula.api import ols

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
    generate_translations,
    train_recipe_L1_restricted,
    train_recipe_L2_curriculum_qlora,
    train_recipe_L3_intermediate_state_and_alignment,
)
from src.wmt26_eval import (
    load_cached_system_predictions,
    save_cached_system_predictions,
    save_predictions_jsonl,
    score_or_load_cached_metrics,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    """Run Experiment 6 (Learning x Environment): 3x3 interaction grid (L1/L2/L3 x D1/D2/D3) on fixed M2."""
    parser = argparse.ArgumentParser(description="Exp 6 (Combo 2+3): Recipe x Data interaction on M2")
    parser.add_argument("--mode", choices=["smoke", "medium", "full"], default="smoke")
    parser.add_argument("--tier", choices=["standard", "large"], default="standard")
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--dry-run-smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse cached predictions/metrics if complete")
    args = parser.parse_args()

    set_all_seeds(42)
    ensure_project_dirs(ROOT)
    profile = get_hardware_profile(gpu_id=args.gpu)
    run_tag = get_run_tag(args.mode, profile, tier=args.tier)
    cache_dir = get_cache_dir(ROOT, args.mode, tier=args.tier)
    spec = get_model_spec("M2", tier=args.tier)
    flores_df = pd.read_parquet(resolve_data_file(ROOT, "flores200_devtest.parquet", args.mode, tier=args.tier))

    dry_grid = {
        ("L1", "D1"): 0.66, ("L1", "D2"): 0.78, ("L1", "D3"): 0.86,
        ("L2", "D1"): 0.72, ("L2", "D2"): 0.85, ("L2", "D3"): 0.93,
        ("L3", "D1"): 0.74, ("L3", "D2"): 0.91, ("L3", "D3"): 0.99,
    }
    systems_out: dict[str, Any] = {}
    seg_rows: list[dict[str, Any]] = []

    with gpu_lock(gpu_id=args.gpu, lock_dir=ROOT / "outputs"):
        for recipe in ("L1", "L2", "L3"):
            for d_name in ("D1", "D2", "D3"):
                sys_id = f"M2_{recipe}_{d_name}"
                train_df = pd.read_parquet(resolve_data_file(ROOT, f"{d_name}.parquet", args.mode, tier=args.tier))
                ckpt_dir = get_checkpoint_dir(ROOT, args.mode, args.tier, sys_id)
                ood_jsonl = ROOT / f"outputs/predictions/exp6_l_x_d/{sys_id}_flores_ood_{run_tag}.jsonl"

                if args.dry_run_smoke:
                    q = dry_grid[(recipe, d_name)]
                    recs = [
                        {
                            "id": str(r["id"]),
                            "domain": str(r["domain"]),
                            "src": str(r["src"]),
                            "hyp": " ".join(str(r["ref"]).split()[: max(2, int(len(str(r["ref"]).split()) * q))]),
                            "ref": str(r["ref"]),
                            "intermediate_state": None,
                            "latency_ms": 14.0,
                        }
                        for _, r in flores_df.iterrows()
                    ]
                    save_predictions_jsonl(recs, ood_jsonl)
                    train_meta = {"dry_run": True}
                else:
                    cached = (
                        load_cached_system_predictions(cache_dir, sys_id, "flores_ood", len(flores_df), dest_jsonl=ood_jsonl)
                        if not args.force
                        else None
                    )
                    if cached is not None:
                        logger.info("Reusing cached predictions for %s", sys_id)
                        recs = cached
                        train_meta = {"reused_predictions": True}
                    else:
                        if recipe == "L1":
                            train_meta = train_recipe_L1_restricted(spec, profile, train_df, ckpt_dir, mode=args.mode, force=args.force)
                        elif recipe == "L2":
                            train_meta = train_recipe_L2_curriculum_qlora(spec, profile, train_df, ckpt_dir, mode=args.mode, force=args.force)
                        else:
                            train_meta = train_recipe_L3_intermediate_state_and_alignment(spec, profile, train_df, ckpt_dir, mode=args.mode, force=args.force)
                        recs = generate_translations(
                            spec, profile, flores_df, ood_jsonl, adapter_dir=ckpt_dir,
                            use_intermediate_bridge=(recipe == "L3"),
                            max_new_tokens=64 if args.mode == "smoke" else 128,
                        )
                        save_cached_system_predictions(cache_dir, sys_id, "flores_ood", recs)

                scored = score_or_load_cached_metrics(
                    cache_dir, sys_id, "flores_ood", recs,
                    gpu_id=args.gpu, dry_run_smoke=args.dry_run_smoke, force=args.force,
                )
                seg_cesa = scored["segment"]["cesa"]
                for sc in seg_cesa:
                    seg_rows.append({"Recipe": recipe, "Data": d_name, "cesa": float(sc)})

                systems_out[sys_id] = {
                    "model": "M2",
                    "recipe": recipe,
                    "data": d_name,
                    "harness": "H0",
                    "train_meta": train_meta,
                    "ood_flores": {
                        "lexical": scored["lexical"],
                        "neural": scored["neural"],
                        "wmt26_judge": scored["wmt26_judge"],
                    },
                }

    df_seg = pd.DataFrame(seg_rows)
    model = ols("cesa ~ C(Recipe) + C(Data) + C(Recipe):C(Data)", data=df_seg).fit()
    table = sm.stats.anova_lm(model, typ=2)
    ss_resid = float(table.loc["Residual", "sum_sq"])
    anova = {
        str(t): {
            "sum_sq": round(float(table.loc[t, "sum_sq"]), 4),
            "F": None if pd.isna(table.loc[t, "F"]) else round(float(table.loc[t, "F"]), 4),
            "p_value": None if pd.isna(table.loc[t, "PR(>F)"]) else round(float(table.loc[t, "PR(>F)"]), 6),
            "eta_p2": round(float(table.loc[t, "sum_sq"]) / max(1e-8, float(table.loc[t, "sum_sq"]) + ss_resid), 4),
        }
        for t in table.index
        if t != "Residual"
    }

    payload = {
        "experiment": "exp6_learning_x_data",
        "mode": args.mode,
        "tier": args.tier,
        "dry_run_smoke": args.dry_run_smoke,
        "systems": systems_out,
        "two_way_anova": anova,
    }
    tagged, _ = save_dual_eval_json(payload, "exp6_learning_x_data", args.mode, profile, ROOT / "outputs/evaluations", tier=args.tier)
    logger.info("Saved %s", tagged)


if __name__ == "__main__":
    main()
