"""Strict FP32 numerical precision, deterministic seeding, and VRAM reporting helpers."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class PrecisionReport:
    device: str
    cuda_available: bool
    device_name: str
    fp32_mode: str
    tf32_disabled: bool


def configure_strict_fp32(seed: int = 42, requested_device: str = "cuda") -> PrecisionReport:
    """Force strict IEEE FP32 (disabling TF32 on Ampere+) and initialize seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cuda_available = torch.cuda.is_available()
    use_cuda = requested_device.startswith("cuda") and cuda_available
    device = requested_device if use_cuda else "cpu"

    if cuda_available:
        torch.cuda.manual_seed_all(seed)

    torch.set_default_dtype(torch.float32)

    fp32_mode = "default"
    tf32_disabled = False

    # PyTorch 2.9+ strict FP32 API
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        fp32_mode = "ieee"
        tf32_disabled = True
    elif hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
        fp32_mode = "allow_tf32=False"
        tf32_disabled = True

    if hasattr(torch.backends, "cudnn"):
        if hasattr(torch.backends.cudnn.conv, "fp32_precision"):
            torch.backends.cudnn.conv.fp32_precision = "ieee"
        elif hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False

    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU"
    return PrecisionReport(
        device=device,
        cuda_available=cuda_available,
        device_name=device_name,
        fp32_mode=fp32_mode,
        tf32_disabled=tf32_disabled,
    )


def get_vram_stats_mb(device: str | torch.device = "cuda") -> tuple[float, float, float]:
    """Return (allocated_mb, peak_mb, reserved_mb) on CUDA, or zeros on CPU."""
    if not torch.cuda.is_available() or str(device) == "cpu":
        return (0.0, 0.0, 0.0)
    scale = 1024.0 * 1024.0
    alloc = torch.cuda.memory_allocated() / scale
    peak = torch.cuda.max_memory_allocated() / scale
    reserved = torch.cuda.memory_reserved() / scale
    return (alloc, peak, reserved)
