"""CPU-safe unit tests for dual-hardware profile detection, VRAM hygiene, and GPU locks."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest

from src.hardware import (
    _build_profile_from_specs,
    ensure_project_dirs,
    flush_vram,
    gpu_lock,
    set_all_seeds,
    vram_safe_execution,
)


def test_seed_determinism() -> None:
    set_all_seeds(42)
    py_a = [random.random() for _ in range(5)]
    np_a = np.random.rand(5).tolist()

    set_all_seeds(42)
    py_b = [random.random() for _ in range(5)]
    np_b = np.random.rand(5).tolist()

    assert py_a == py_b
    assert np_a == np_b


def test_laptop_rtx4070_profile_uses_bf16_and_sdpa() -> None:
    profile = _build_profile_from_specs(
        gpu_id=0,
        gpu_name="NVIDIA GeForce RTX 4070 Laptop GPU",
        gpu_count=1,
        vram_gb=8.0,
        compute_capability=(8, 9),
        cpu_count=24,
    )
    assert profile.name == "LAPTOP_RTX4070_8GB"
    assert profile.supports_bf16 is True
    assert profile.use_bf16 is True
    assert profile.use_fp16 is False
    assert profile.compute_dtype_name == "bfloat16"
    assert profile.attn_implementation == "sdpa"
    assert profile.needs_fp32_norm_guard is False
    assert profile.default_per_device_batch_size * profile.default_grad_accum == 32
    assert profile.default_judge_model == "gemma4:12b"
    assert profile.default_mode == "smoke"


def test_workstation_v100_profile_disables_bf16_and_enables_fp32_norm_guard() -> None:
    profile = _build_profile_from_specs(
        gpu_id=1,
        gpu_name="Tesla V100-SXM2-32GB",
        gpu_count=3,
        vram_gb=32.0,
        compute_capability=(7, 0),
        cpu_count=64,
    )
    assert profile.name == "WORKSTATION_3xV100_32GB"
    assert profile.device == "cuda:1"
    assert profile.supports_bf16 is False
    assert profile.use_bf16 is False
    assert profile.use_fp16 is True
    assert profile.compute_dtype_name == "float16"
    assert profile.attn_implementation == "eager"
    assert profile.needs_fp32_norm_guard is True
    assert profile.default_per_device_batch_size * profile.default_grad_accum == 32
    assert profile.default_judge_model == "gemma4:31b"
    assert profile.default_mode == "full"


def test_cpu_fallback_profile() -> None:
    profile = _build_profile_from_specs(
        gpu_id=-1,
        gpu_name="CPU",
        gpu_count=0,
        vram_gb=0.0,
        compute_capability=(0, 0),
        cpu_count=12,
    )
    assert profile.name == "CPU_ONLY"
    assert profile.device == "cpu"
    assert profile.use_bf16 is False
    assert profile.use_fp16 is False
    assert profile.compute_dtype_name == "float32"


def test_gpu_lock_exclusivity_and_release(tmp_path: Path) -> None:
    with gpu_lock(gpu_id=0, lock_dir=tmp_path, timeout_s=0.2) as lock_path:
        assert lock_path.exists()
        with pytest.raises(TimeoutError):
            with gpu_lock(gpu_id=0, lock_dir=tmp_path, timeout_s=0.1, poll_interval_s=0.02):
                pass
        # A different GPU ID (e.g. GPU 1 on 3x V100) must acquire cleanly in parallel
        with gpu_lock(gpu_id=1, lock_dir=tmp_path, timeout_s=0.2) as lock_path_1:
            assert lock_path_1.exists()
        assert not lock_path_1.exists()
    assert not lock_path.exists()


def test_vram_safe_execution_and_flush() -> None:
    with vram_safe_execution("unit_test_step", gpu_id=0) as telemetry:
        stats = flush_vram("inner")
        assert "allocated_mb" in stats
    assert telemetry["elapsed_s"] >= 0.0
    assert "end_vram" in telemetry


def test_ensure_project_dirs(tmp_path: Path) -> None:
    created = ensure_project_dirs(tmp_path)
    assert len(created) >= 8
    assert (tmp_path / "outputs" / "evaluations").is_dir()
    assert (tmp_path / "data" / "challenge_sets").is_dir()
