"""Master Resumable Pipeline Orchestrator for the BG->RO 4-Factor NMT Study.

Runs every stage of the study end-to-end in topological dependency order:
  1. phase0_data          -> Real BG->RO corpora (OPUS + Europarl + FLORES-200) & Challenge Sets
  2. exp3_data            -> Factor E: Environment (D1 vs. D2 vs. D3)
  3. exp1_genetics        -> Factor G: Genetics (M1 vs. M2 vs. M3)
  4. exp2_learning        -> Factor L & H: Learning Recipes (L0 -> L1 -> L2 -> L3 -> L3+H1)
  5. exp5_m_x_d           -> Interaction 1+3: Genetics x Data (3x3 grid)
  6. exp6_l_x_d           -> Interaction 2+3: Learning x Data (3x3 grid)
  7. exp4_m_x_l           -> Interaction 1+2: Genetics x Learning + Harness on D3 (3x4 grid)
  8. surrogate_meta_eval  -> WMT26 Meta-Evaluation (MPP, PDP, SPA, MCC, Fig. 4, Self-Preference)
  9. exp7_grand_and_edge  -> Grand Synthesis (24-system Leaderboard, Multi-Way ANOVA, Shapley R2)
 10..17. nb00 .. nb07     -> Execute & render all 8 Jupyter Notebooks in-place with inline charts

Key Resume & Control Flags:
  --mode smoke|medium|full   Select dataset scale (smoke->_standard, medium->_medium, full->_large)
  --resume                   Skip steps already marked done (with valid output) & resume mid-step
  --from-step <step_id>      Resume the entire pipeline starting from <step_id> onwards
  --only-step <step_id>      Run (or re-run) exactly one single step
  --to-step <step_id>        Stop after completing <step_id>
  --skip-notebooks           Run only the 9 CLI experiment stages (skip nb00..nb07)
  --force                    Force retraining/re-inference even if cached files exist
  --list-steps               Print all 17 step IDs, current saved status, and exit
  --dry-run                  Print the exact commands that would run without executing them

Examples:
  # Run the full medium-scale study end-to-end on RTX 4070:
  python scripts/run_all_pipeline.py --mode medium --resume

  # Resume from Experiment 4 onwards (exp4 -> meta_eval -> exp7 -> nb00..nb07):
  python scripts/run_all_pipeline.py --mode medium --from-step exp4_m_x_l --resume

  # Re-run only Notebook 07:
  python scripts/run_all_pipeline.py --mode medium --only-step nb07
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hardware import ensure_project_dirs, get_hardware_profile, get_run_tag


@dataclass(frozen=True)
class PipelineStep:
    """Metadata describing a single atomic stage in the master NMT pipeline."""

    step_id: str
    phase: str
    description: str
    kind: str  # "cli" or "notebook"
    target: str  # relative path to script or notebook
    expected_output: str | None  # relative path template using `{tag}`


def build_pipeline_steps() -> list[PipelineStep]:
    """Return the canonical 17-step topological execution order (9 CLI scripts + 8 notebooks)."""
    return [
        PipelineStep(
            step_id="phase0_data",
            phase="Phase 0",
            description="Download & curate real BG->RO D1/D2/D3, FLORES-200 OOD & 5 Challenge Sets",
            kind="cli",
            target="scripts/run_phase0_data.py",
            expected_output="outputs/evaluations/phase0_data_eda_{tag}.json",
        ),
        PipelineStep(
            step_id="exp3_data",
            phase="Phase 1",
            description="Exp 3 (Environment): D1 vs. D2 vs. D3 on fixed M2 + L1",
            kind="cli",
            target="scripts/run_exp3_data.py",
            expected_output="outputs/evaluations/exp3_data_results_{tag}.json",
        ),
        PipelineStep(
            step_id="exp1_genetics",
            phase="Phase 1",
            description="Exp 1 (Genetics): M1 (NLLB) vs. M2 (Qwen2.5) vs. M3 (Gemma 4) on D2 + L1",
            kind="cli",
            target="scripts/run_exp1_genetics.py",
            expected_output="outputs/evaluations/exp1_genetics_results_{tag}.json",
        ),
        PipelineStep(
            step_id="exp2_learning",
            phase="Phase 1",
            description="Exp 2 (Learning): L0 -> L1 -> L2 -> L3 -> L3+H1 on fixed M2 + D2",
            kind="cli",
            target="scripts/run_exp2_learning.py",
            expected_output="outputs/evaluations/exp2_learning_results_{tag}.json",
        ),
        PipelineStep(
            step_id="exp5_m_x_d",
            phase="Phase 2",
            description="Exp 5 (Genetics x Data): 3x3 M1/M2/M3 x D1/D2/D3 interaction grid",
            kind="cli",
            target="scripts/run_exp5_m_x_d.py",
            expected_output="outputs/evaluations/exp5_genetics_x_data_{tag}.json",
        ),
        PipelineStep(
            step_id="exp6_l_x_d",
            phase="Phase 2",
            description="Exp 6 (Learning x Data): 3x3 L1/L2/L3 x D1/D2/D3 interaction grid",
            kind="cli",
            target="scripts/run_exp6_l_x_d.py",
            expected_output="outputs/evaluations/exp6_learning_x_data_{tag}.json",
        ),
        PipelineStep(
            step_id="exp4_m_x_l",
            phase="Phase 2",
            description="Exp 4 (Genetics x Learning + Harness): 3x4 plasticity grid on gold D3",
            kind="cli",
            target="scripts/run_exp4_m_x_l.py",
            expected_output="outputs/evaluations/exp4_genetics_x_learning_{tag}.json",
        ),
        PipelineStep(
            step_id="surrogate_meta_eval",
            phase="Phase 2",
            description="WMT26 Cross-Family Surrogate Gold Meta-Evaluation (MPP, PDP, SPA, MCC, Fig. 4)",
            kind="cli",
            target="scripts/run_surrogate_meta_eval.py",
            expected_output="outputs/evaluations/wmt26_surrogate_meta_eval_{tag}.json",
        ),
        PipelineStep(
            step_id="exp7_grand_and_edge",
            phase="Phase 3",
            description="Exp 7 (Grand Synthesis): 24-system Leaderboard, Multi-Way ANOVA & Shapley R2",
            kind="cli",
            target="scripts/run_exp7_grand_and_edge.py",
            expected_output="outputs/evaluations/exp7_grand_and_edge_{tag}.json",
        ),
        PipelineStep("nb00", "Notebooks", "Execute Notebook 00 (Setup & Data EDA)", "notebook", "notebooks/00_Setup_Data_and_WMT26_Evaluator.ipynb", None),
        PipelineStep("nb01", "Notebooks", "Execute Notebook 01 (Exp 3 Environment)", "notebook", "notebooks/01_Exp3_Environment_Data_Quality_vs_Size.ipynb", None),
        PipelineStep("nb02", "Notebooks", "Execute Notebook 02 (Exp 1 Genetics)", "notebook", "notebooks/02_Exp1_Genetics_Model_Architectures.ipynb", None),
        PipelineStep("nb03", "Notebooks", "Execute Notebook 03 (Exp 2 Learning)", "notebook", "notebooks/03_Exp2_Learning_Recipes_and_Pipelines.ipynb", None),
        PipelineStep("nb04", "Notebooks", "Execute Notebook 04 (Exp 5 M x D)", "notebook", "notebooks/04_Exp5_Interaction_Genetics_x_Data.ipynb", None),
        PipelineStep("nb05", "Notebooks", "Execute Notebook 05 (Exp 6 L x D)", "notebook", "notebooks/05_Exp6_Interaction_Learning_x_Data.ipynb", None),
        PipelineStep("nb06", "Notebooks", "Execute Notebook 06 (Exp 4 M x L)", "notebook", "notebooks/06_Exp4_Interaction_Genetics_x_Learning.ipynb", None),
        PipelineStep("nb07", "Notebooks", "Execute Notebook 07 (Exp 7 Grand Synthesis)", "notebook", "notebooks/07_Exp7_Grand_Synthesis_1_2_3_and_ANOVA.ipynb", None),
    ]


def select_steps(
    all_steps: list[PipelineStep],
    *,
    from_step: str | None = None,
    to_step: str | None = None,
    only_step: str | None = None,
    skip_notebooks: bool = False,
) -> list[PipelineStep]:
    """Slice the ordered step list according to `--only-step`, `--from-step`, `--to-step`, and `--skip-notebooks`."""
    ids = [s.step_id for s in all_steps]
    if only_step is not None:
        if only_step not in ids:
            raise ValueError(f"Unknown --only-step '{only_step}'. Valid IDs: {ids}")
        return [s for s in all_steps if s.step_id == only_step]

    start_idx = 0
    end_idx = len(all_steps) - 1
    if from_step is not None:
        if from_step not in ids:
            raise ValueError(f"Unknown --from-step '{from_step}'. Valid IDs: {ids}")
        start_idx = ids.index(from_step)
    if to_step is not None:
        if to_step not in ids:
            raise ValueError(f"Unknown --to-step '{to_step}'. Valid IDs: {ids}")
        end_idx = ids.index(to_step)
    if start_idx > end_idx:
        raise ValueError(f"--from-step '{from_step}' comes after --to-step '{to_step}'.")

    selected = all_steps[start_idx : end_idx + 1]
    if skip_notebooks:
        selected = [s for s in selected if s.kind != "notebook"]
    return selected


def build_step_command(
    step: PipelineStep,
    python_exe: str,
    *,
    mode: str,
    tier: str,
    gpu: int,
    judge_backend: str,
    surrogate_backend: str,
    resume: bool,
    force: bool,
    dry_run_smoke: bool,
    offline_fallback: bool,
) -> list[str]:
    """Construct the exact subprocess command list for a CLI runner or Jupyter notebook step."""
    if step.kind == "notebook":
        return [
            python_exe,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            "--ExecutePreprocessor.timeout=600",
            step.target,
        ]

    cmd = [python_exe, step.target, "--mode", mode, "--tier", tier, "--gpu", str(gpu)]
    if step.step_id == "phase0_data":
        if offline_fallback:
            cmd.append("--offline-fallback")
        return cmd

    if step.step_id == "surrogate_meta_eval":
        cmd.extend(["--surrogate-backend", surrogate_backend])
        return cmd

    if step.step_id in ("exp3_data", "exp1_genetics", "exp2_learning"):
        cmd.extend(["--judge-backend", judge_backend])

    if step.step_id in ("exp3_data", "exp1_genetics", "exp2_learning", "exp5_m_x_d", "exp6_l_x_d", "exp4_m_x_l"):
        if resume and not force:
            cmd.append("--resume")
        if force:
            cmd.append("--force")

    if dry_run_smoke and step.step_id != "surrogate_meta_eval":
        cmd.append("--dry-run-smoke")

    return cmd


def load_pipeline_state(state_path: Path) -> dict[str, Any]:
    """Load persisted step statuses and timing telemetry from `outputs/pipeline_state_<tag>.json`."""
    if state_path.exists():
        try:
            return json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"steps": {}}


def save_pipeline_state(state_path: Path, state: dict[str, Any]) -> None:
    """Persist updated pipeline progress state to disk atomically."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now().isoformat(timespec="seconds")
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def step_output_exists(step: PipelineStep, root: Path, tag: str) -> bool:
    """Verify whether a CLI step's expected output JSON artifact exists on disk."""
    if step.expected_output is None:
        return True
    return (root / step.expected_output.format(tag=tag)).exists()


def main() -> None:
    """Parse CLI arguments and orchestrate the selected pipeline stages with live logging and resume."""
    parser = argparse.ArgumentParser(
        description="Master Resumable Pipeline Orchestrator for BG->RO NMT Study",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=["smoke", "medium", "full"], default="medium")
    parser.add_argument("--tier", choices=["standard", "large"], default="standard")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--judge-backend", choices=["ollama", "api", "none"], default="none")
    parser.add_argument(
        "--surrogate-backend",
        choices=["hybrid_local", "qwen36_local", "gemini_api", "mock_smoke"],
        default="hybrid_local",
    )
    parser.add_argument("--from-step", type=str, default=None, help="Resume pipeline starting from this step ID onwards")
    parser.add_argument("--to-step", type=str, default=None, help="Stop pipeline after completing this step ID")
    parser.add_argument("--only-step", type=str, default=None, help="Execute only this single step ID")
    parser.add_argument("--skip-notebooks", action="store_true", help="Skip nb00..nb07 execution")
    parser.add_argument("--resume", action="store_true", help="Skip already-done steps & resume interrupted steps")
    parser.add_argument("--force", action="store_true", help="Force re-running steps even if already done")
    parser.add_argument("--dry-run-smoke", action="store_true", help="Pass --dry-run-smoke to experiment scripts")
    parser.add_argument("--offline-fallback", action="store_true", help="Allow offline synthetic fallback in Phase 0")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without executing anything")
    parser.add_argument("--list-steps", action="store_true", help="List all 17 pipeline steps and current state")
    args = parser.parse_args()

    ensure_project_dirs(ROOT)
    profile = get_hardware_profile(gpu_id=args.gpu)
    run_tag = get_run_tag(args.mode, profile, tier=args.tier)
    state_path = ROOT / f"outputs/pipeline_state_{run_tag}.json"
    log_path = ROOT / f"outputs/pipeline_{run_tag}.log"

    all_steps = build_pipeline_steps()
    state = load_pipeline_state(state_path)
    state.setdefault("mode", args.mode)
    state.setdefault("tier", args.tier)
    state.setdefault("run_tag", run_tag)

    if args.list_steps:
        print(f"=== Pipeline Steps (mode={args.mode}, tier={args.tier}, tag={run_tag}) ===")
        for idx, s in enumerate(all_steps, start=1):
            st = state.get("steps", {}).get(s.step_id, {})
            status = st.get("status", "pending")
            dur = st.get("elapsed_s")
            dur_str = f" ({dur:.1f}s)" if isinstance(dur, (int, float)) else ""
            print(f"  {idx:2d}. {s.step_id:<20s} [{status:<8s}]{dur_str}  -- {s.description}")
        return

    selected = select_steps(
        all_steps,
        from_step=args.from_step,
        to_step=args.to_step,
        only_step=args.only_step,
        skip_notebooks=args.skip_notebooks,
    )

    python_exe = sys.executable
    t_pipeline_start = time.perf_counter()
    print(
        f"=== Starting Master Pipeline | mode={args.mode} | tier={args.tier} | tag={run_tag} | "
        f"steps={len(selected)} | resume={args.resume} | force={args.force} ===",
        flush=True,
    )

    with log_path.open("a", encoding="utf-8") as log_fh:
        log_fh.write(f"\n--- Run started {datetime.now().isoformat(timespec='seconds')} (mode={args.mode}, tag={run_tag}) ---\n")
        for step_idx, step in enumerate(selected, start=1):
            prev = state.get("steps", {}).get(step.step_id, {})
            if (
                args.resume
                and not args.force
                and prev.get("status") == "done"
                and step_output_exists(step, ROOT, run_tag)
            ):
                print(
                    f"[{step_idx}/{len(selected)}] SKIP {step.step_id} (already done & verified on disk)",
                    flush=True,
                )
                continue

            cmd = build_step_command(
                step,
                python_exe,
                mode=args.mode,
                tier=args.tier,
                gpu=args.gpu,
                judge_backend=args.judge_backend,
                surrogate_backend=args.surrogate_backend,
                resume=args.resume,
                force=args.force,
                dry_run_smoke=args.dry_run_smoke,
                offline_fallback=args.offline_fallback,
            )
            cmd_str = " ".join(cmd)
            print(f"\n[{step_idx}/{len(selected)}] RUN  {step.step_id}: {step.description}", flush=True)
            print(f"    CMD: {cmd_str}", flush=True)
            log_fh.write(f"[{step_idx}/{len(selected)}] {step.step_id}: {cmd_str}\n")
            log_fh.flush()

            if args.dry_run:
                continue

            state["steps"][step.step_id] = {
                "status": "in_progress",
                "started_at": datetime.now().isoformat(timespec="seconds"),
            }
            save_pipeline_state(state_path, state)

            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
            elapsed = round(time.perf_counter() - t0, 2)

            if proc.returncode != 0:
                state["steps"][step.step_id] = {
                    "status": "failed",
                    "exit_code": proc.returncode,
                    "elapsed_s": elapsed,
                }
                save_pipeline_state(state_path, state)
                msg = (
                    f"[ERROR] Step '{step.step_id}' failed with exit code {proc.returncode} after {elapsed:.1f}s.\n"
                    f"To resume from this exact step after fixing, run:\n"
                    f"  {python_exe} scripts/run_all_pipeline.py --mode {args.mode} --tier {args.tier} "
                    f"--from-step {step.step_id} --resume"
                )
                print(msg, flush=True)
                log_fh.write(msg + "\n")
                sys.exit(proc.returncode)

            state["steps"][step.step_id] = {
                "status": "done",
                "exit_code": 0,
                "elapsed_s": elapsed,
                "finished_at": datetime.now().isoformat(timespec="seconds"),
            }
            save_pipeline_state(state_path, state)
            total_elapsed = round(time.perf_counter() - t_pipeline_start, 1)
            print(
                f"[{step_idx}/{len(selected)}] DONE {step.step_id} in {elapsed:.1f}s "
                f"(pipeline total={total_elapsed:.1f}s)",
                flush=True,
            )
            log_fh.write(f"DONE {step.step_id} in {elapsed:.1f}s\n")
            log_fh.flush()

    print(
        f"\n=== Master Pipeline COMPLETE ({run_tag}) in {time.perf_counter() - t_pipeline_start:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
