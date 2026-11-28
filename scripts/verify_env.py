#!/usr/bin/env python3
"""Environment verifier for Ubuntu 24.04 + RTX 5070 Ti (Blackwell sm_120) + ROS 2 Jazzy."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys


def _section(title: str) -> None:
    print(f"\n=== {title} ===")


def check_python() -> bool:
    _section("1. Python & Environment")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"WAPR_CACHE_DIR: {os.environ.get('WAPR_CACHE_DIR', '<unset>')}")
    print(f"WAPR_BACKEND:   {os.environ.get('WAPR_BACKEND', '<unset>')}")
    print(f"HF_HOME:        {os.environ.get('HF_HOME', '<unset>')}")
    print(f"TORCH_CUDA_ARCH_LIST: {os.environ.get('TORCH_CUDA_ARCH_LIST', '<unset>')}")
    print(f"PYOPENGL_PLATFORM:    {os.environ.get('PYOPENGL_PLATFORM', '<unset>')}")
    return True


def check_cuda_torch_trt() -> bool:
    _section("2. PyTorch (CUDA 12.8 / Blackwell sm_120) & TensorRT")
    ok = True
    try:
        import torch

        print(f"PyTorch:        {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()} (compiled CUDA: {torch.version.cuda})")
        arch_list = torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else []
        print(f"Arch list:      {arch_list}")
        has_sm120 = any("120" in a or "12.0" in a for a in arch_list)
        if not has_sm120:
            print("[WARN] sm_120 not found in torch.cuda.get_arch_list(). Install PyTorch cu128 for RTX 5070 Ti!")
            ok = False
        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0)
            cap = torch.cuda.get_device_capability(0)
            print(f"GPU[0]:         {dev_name} (compute capability sm_{cap[0]}{cap[1]})")
            # Tiny matmul smoke test
            x = torch.randn((64, 64), device="cuda", dtype=torch.float16)
            _ = (x @ x).sum().item()
            print("[OK] CUDA FP16 tensor op succeeded.")
        else:
            print("[WARN] No CUDA GPU visible inside container (check NVIDIA Container Toolkit).")
            ok = False
    except Exception as exc:
        print(f"[FAIL] PyTorch/CUDA check failed: {exc}")
        ok = False

    try:
        import tensorrt as trt

        print(f"TensorRT:       {trt.__version__}")
    except Exception as exc:
        print(f"[WARN] TensorRT import failed: {exc}")
        ok = False
    return ok


def check_egl() -> bool:
    _section("3. Headless OpenGL / NVIDIA EGL")
    egl_header = Path("/usr/include/EGL/egl.h")
    icd = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    print(f"/usr/include/EGL/egl.h exists: {egl_header.exists()}")
    print(f"NVIDIA EGL ICD config exists:  {icd.exists()}")
    if shutil.which("eglinfo"):
        proc = subprocess.run(["eglinfo"], capture_output=True, text=True, check=False)
        nvidia_lines = [ln for ln in proc.stdout.splitlines() if "nvidia" in ln.lower()]
        if nvidia_lines:
            print(f"[OK] eglinfo detected NVIDIA EGL: {nvidia_lines[0].strip()}")
            return True
        print("[WARN] eglinfo ran but did not list NVIDIA vendor (check NVIDIA_DRIVER_CAPABILITIES=all).")
        return False
    print("[INFO] eglinfo binary not found; header check only.")
    return egl_header.exists()


def check_models_and_ros() -> bool:
    _section("4. WAPR, SAM 3 & ROS 2 Jazzy Packages")
    ok = True
    for mod in ("wapr", "sam3", "trimesh", "cv2", "rclpy", "vision_msgs", "tf2_ros"):
        try:
            __import__(mod)
            print(f"[OK] import {mod}")
        except Exception as exc:
            print(f"[WARN] import {mod} failed: {exc}")
            if mod in ("rclpy", "vision_msgs", "tf2_ros"):
                ok = False

    cache_dir = Path(os.environ.get("WAPR_CACHE_DIR", "/workspace/cache/wapr"))
    weights_dir = cache_dir / "weights"
    if weights_dir.exists():
        files = sorted(p.name for p in weights_dir.iterdir())
        print(f"WAPR weights/engines ({weights_dir}): {files}")
    else:
        print(f"[INFO] WAPR weights dir not populated yet: {weights_dir}")
    return ok


def main() -> int:
    check_python()
    cuda_ok = check_cuda_torch_trt()
    egl_ok = check_egl()
    pkg_ok = check_models_and_ros()
    print("\n=== Summary ===")
    print(f"CUDA/TRT={cuda_ok} | EGL={egl_ok} | ROS2/Packages={pkg_ok}")
    return 0 if (pkg_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
