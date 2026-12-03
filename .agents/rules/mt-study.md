---
trigger: always_on
description: Core governance, dual-hardware safety, WMT26 evaluation invariants, and PROGRESS.json coordination for Antigravity in Cursor.
---

# Antigravity Governance — MT Nature-Nurture-Environment Study

You are operating as the primary coding agent (with Cursor's built-in Agent available for parallel execution or fallback).

1. **Obey `AGENTS.md` verbatim** as the single source of truth for dual-hardware precision (`RTX 4070 bf16` vs `3x V100 fp16`), WMT26 evaluation math & Appendix E prompts, hyperparameter fairness, and zero-circularity data curation.
2. **Coordinate via `PROGRESS.json`:** Claim a step (`"status": "in_progress"`, `"claimed_by": "antigravity"`) only after confirming all `"depends_on"` are `"done"` and no `"files_owned"` collide with an active Cursor Agent step.
3. **Run every step's `"exit_gate_cmd"`** and confirm exit code `0` before marking `"status": "done"` in `PROGRESS.json`.
4. **Respect GPU locking (`outputs/.gpu*.lock`)** and strict serialized VRAM flushing (`src/hardware.py:flush_vram()`).
5. **Never edit** `prompt.md` or `2026.wmt-main.49.pdf`.
