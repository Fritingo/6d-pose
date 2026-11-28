#!/usr/bin/env python3
"""Bootstrap script for downloading WAPR/SAM 3 weights and building TensorRT FP16 engines.

Run inside the GPU container via:
    docker compose --profile setup run --rm bootstrap
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


EXPECTED_WAPR_WEIGHTS = (
    "wapr_w_mask.pth",
    "wapr_wo_mask.pth",
    "sapr.pth",
    "wbps.pth",
)


def run_cmd(cmd: list[str], env: dict | None = None) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def bootstrap_wapr(features: list[str], build_trt: bool) -> None:
    env = os.environ.copy()
    env.setdefault("TORCH_CUDA_ARCH_LIST", "8.9;12.0")
    env.setdefault("PYOPENGL_PLATFORM", "egl")
    cache_dir = Path(env.setdefault("WAPR_CACHE_DIR", "/workspace/cache/wapr"))
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Official WAPR bootstrap (downloads SA6D checkpoints & compiles CUDA/OpenGL/TRT components)
    run_cmd([sys.executable, "-m", "wapr.bootstrap", "--feature", *features], env=env)

    # 2. Check downloaded checkpoints & TensorRT engines
    weights_dir = cache_dir / "weights"
    if not weights_dir.exists():
        # Some wapr versions place weights under cache_dir/cache/weights
        alt = cache_dir / "cache" / "weights"
        if alt.exists():
            weights_dir = alt

    print(f"\n[WAPR] Checking cache directory: {weights_dir}")
    if weights_dir.exists():
        existing = {p.name for p in weights_dir.iterdir()}
        for w in EXPECTED_WAPR_WEIGHTS:
            status = "FOUND" if w in existing else "MISSING"
            print(f"  - {w:20s}: {status}")
        engines = sorted(p.name for p in weights_dir.glob("*.engine")) + sorted(
            p.name for p in weights_dir.glob("*.plan")
        )
        print(f"  - TensorRT engines  : {engines if engines else 'none yet'}")

        if build_trt and not engines:
            print(
                "\n[WAPR] No pre-built .engine files detected yet. "
                "Attempting warm initialization with WAPR_BACKEND=trt to trigger/verify engine build..."
            )
            env["WAPR_BACKEND"] = "trt"
            try:
                run_cmd(
                    [
                        sys.executable,
                        "-c",
                        "import torch; from wapr import WAPREstimator; "
                        "est = WAPREstimator(device=torch.device('cuda')); "
                        "print('[OK] WAPREstimator initialized with TRT backend.')",
                    ],
                    env=env,
                )
            except subprocess.CalledProcessError:
                print(
                    "[WARN] Automatic TRT engine initialization failed. "
                    "If your upstream WAPR version requires an explicit TRT export command, "
                    "run it inside `docker compose --profile setup run --rm bootstrap bash`, "
                    "or set WAPR_BACKEND=torch in .env to run PyTorch CUDA 12.8 immediately."
                )


def verify_sam3_access(prefetch: bool) -> None:
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token or token == "hf_your_token_here":
        print(
            "\n[SAM 3] HF_TOKEN is not set in `.env`. "
            "Meta SAM 3 weights (`facebook/sam3`) are gated on Hugging Face:\n"
            "  1. Request access at https://huggingface.co/facebook/sam3\n"
            "  2. Put your token into `.env` as HF_TOKEN=hf_...\n"
            "  3. Re-run `make bootstrap` (or pass `--prefetch-sam3`)."
        )
        return

    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        info = api.model_info("facebook/sam3")
        print(f"\n[SAM 3] Hugging Face access verified for repo: {info.id}")
    except Exception as exc:
        print(f"\n[WARN] Could not verify Hugging Face access to `facebook/sam3`: {exc}")
        return

    if prefetch:
        print("[SAM 3] Pre-loading SAM 3 image model into HF cache...")
        run_cmd(
            [
                sys.executable,
                "-c",
                "from sam3.model_builder import build_sam3_image_model; "
                "m = build_sam3_image_model(); print('[OK] SAM 3 weights cached.')",
            ]
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Bootstrap WAPR + SAM 3 assets for Docker.")
    parser.add_argument(
        "--features",
        nargs="+",
        default=["core"],
        help="Features passed to `python -m wapr.bootstrap --feature` (default: core).",
    )
    parser.add_argument(
        "--build-trt",
        action="store_true",
        help="Verify/trigger TensorRT FP16 engine setup for RTX 5070 Ti (sm_120).",
    )
    parser.add_argument(
        "--prefetch-sam3",
        action="store_true",
        help="Download Meta SAM 3 checkpoint into HF_HOME during bootstrap.",
    )
    args = parser.parse_args()

    bootstrap_wapr(features=args.features, build_trt=args.build_trt)
    verify_sam3_access(prefetch=args.prefetch_sam3)
    print("\n[DONE] Bootstrap completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
