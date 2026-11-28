#!/usr/bin/env python3
"""Generate a colored metric demo CAD box (.ply) in meters (0.12m x 0.08m x 0.06m)."""

from __future__ import annotations

import argparse
from pathlib import Path


def write_ascii_box_ply(output_path: Path, sx: float, sy: float, sz: float) -> None:
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    vertices = [
        (-hx, -hy, -hz, 38, 128, 235),
        (hx, -hy, -hz, 66, 165, 245),
        (hx, hy, -hz, 30, 136, 229),
        (-hx, hy, -hz, 25, 118, 210),
        (-hx, -hy, hz, 21, 101, 192),
        (hx, -hy, hz, 100, 181, 246),
        (hx, hy, hz, 66, 165, 245),
        (-hx, hy, hz, 38, 128, 235),
    ]
    faces = [
        (0, 2, 1), (0, 3, 2),  # -Z
        (4, 5, 6), (4, 6, 7),  # +Z
        (0, 1, 5), (0, 5, 4),  # -Y
        (2, 3, 7), (2, 7, 6),  # +Y
        (0, 4, 7), (0, 7, 3),  # -X
        (1, 2, 6), (1, 6, 5),  # +X
    ]
    lines = [
        "ply",
        "format ascii 1.0",
        "comment Metric demo box in meters (WAPR requires meter units)",
        f"element vertex {len(vertices)}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        f"element face {len(faces)}",
        "property list uchar int vertex_indices",
        "end_header",
    ]
    for vx, vy, vz, r, g, b in vertices:
        lines.append(f"{vx:.6f} {vy:.6f} {vz:.6f} {r} {g} {b}")
    for i, j, k in faces:
        lines.append(f"3 {i} {j} {k}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a metric demo CAD box (.ply).")
    parser.add_argument(
        "--output",
        default="/workspace/assets/meshes/demo_box.ply",
        help="Output .ply path.",
    )
    parser.add_argument("--size", nargs=3, type=float, default=[0.12, 0.08, 0.06])
    args = parser.parse_args()

    out = Path(args.output)
    write_ascii_box_ply(out, args.size[0], args.size[1], args.size[2])
    print(f"[OK] Generated metric demo mesh ({args.size[0]}m x {args.size[1]}m x {args.size[2]}m): {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
