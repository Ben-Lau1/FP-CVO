"""Register two point clouds with the frozen FP-CVO implementation."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[1]
IDENTITY = "1 0 0 0 0 1 0 0 0 0 1 0"
POSE_PREFIX = "POSE MRFPN_CSK JOINT "


def parse_pose(raw: str, size: int) -> list[str]:
    values = raw.split()
    if len(values) != size or not all(math.isfinite(float(x)) for x in values):
        raise ValueError(f"Expected {size} finite row-major pose values.")
    return values


def runtime_environment(threads: int) -> dict[str, str]:
    # Keep CUDA device selection and clear settings left by prior experiment runs.
    env = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("GCVO_", "FPCVO_", "FP_SINGLE_"))
    }
    env.update(
        FPCVO_ENDPOINT_GPU_MODE="evidence",
        FPCVO_RELATIVE_CONTACT_MODE="evidence",
        OMP_NUM_THREADS=str(threads),
        OMP_DYNAMIC="FALSE",
    )
    return env


def main() -> int:
    presets = json.loads((PROJECT / "configs/single_resolution.json").read_text(encoding="utf-8"))
    paper_presets = json.loads((PROJECT / "configs/paper_benchmarks.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, required=True, help="Reference cloud")
    parser.add_argument("--moving", type=Path, required=True, help="Cloud to transform")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--mode", choices=("single", "multi"), help="General-purpose mode (default: single)")
    group.add_argument("--paper-dataset", choices=sorted(paper_presets), help="Archived paper benchmark")
    parser.add_argument("--preset", choices=sorted(presets), help="Single-resolution settings (default: kitti)")
    parser.add_argument("--build-dir", type=Path, default=PROJECT / "build")
    parser.add_argument("--initial", type=Path, help="Text file with 12 row-major initial transform values")
    parser.add_argument("--threads", type=int, help="CPU threads (default: 8 or the archived benchmark setting)")
    parser.add_argument("--raw", action="store_true", help="Print the native solver diagnostics")
    args = parser.parse_args()

    mode = args.mode or "single"
    paper = paper_presets.get(args.paper_dataset)
    default_threads = paper["threads"] if paper else 8
    threads = args.threads if args.threads is not None else default_threads
    if threads < 1:
        parser.error("--threads must be positive.")
    if args.preset and (paper or mode == "multi"):
        parser.error("--preset requires the general-purpose single-resolution mode.")
    fixed = str(args.fixed.resolve())
    moving = str(args.moving.resolve())
    if not (args.fixed.is_file() and args.moving.is_file()):
        parser.error("Both input clouds must exist.")
    if any(character in fixed or character in moving for character in "\t\r\n"):
        parser.error("The native protocol requires paths without tabs or line breaks.")
    extension = args.fixed.suffix.lower()
    if extension != args.moving.suffix.lower() or extension not in {".bin", ".pcd"}:
        parser.error("Provide two KITTI BIN files or two PCD files.")

    if paper and extension[1:] != paper["format"]:
        parser.error(f"{args.paper_dataset} uses .{paper['format']} inputs.")
    target = f"fpcvo_paper_{paper['engine']}" if paper else f"fpcvo_{mode}_{extension[1:]}"
    binary = (args.build_dir / "bin" / target).resolve()
    if not binary.is_file():
        parser.error(f"Build the native target first: {binary}")
    try:
        initial = " ".join(parse_pose(args.initial.read_text(encoding="utf-8"), 12)) if args.initial else IDENTITY
    except (OSError, ValueError) as error:
        parser.error(f"Could not read the initial transform: {error}")

    env = runtime_environment(threads)
    if paper:
        env.update(paper["environment"], OPENBLAS_NUM_THREADS="1")
        if args.paper_dataset in {"kitti", "eth3d"}:
            env["MKL_NUM_THREADS"] = "1"
    else:
        env["FPCVO_ABLATION_VARIANT"] = "Full"
        if mode == "single":
            config = presets[args.preset or "kitti"]
            env.update({f"FP_SINGLE_{key.upper()}": str(value) for key, value in config.items()})
    request = f"pair\t{fixed}\t{moving}\t{initial}\n"
    try:
        result = subprocess.run([binary], input=request, capture_output=True, text=True, env=env)
    except OSError as error:
        parser.exit(1, f"Unable to start FP-CVO: {error}\n")
    if result.stderr:
        sys.stderr.write(result.stderr)
    lines = result.stdout.splitlines()
    poses = [line[len(POSE_PREFIX):] for line in lines if line.startswith(POSE_PREFIX)]
    if result.returncode or "RESIDENT_END pair 0" not in lines or len(poses) != 1:
        if result.stdout:
            sys.stderr.write(result.stdout)
        if mode == "multi" and "Unsupported unified ablation score configuration" in result.stderr:
            parser.exit(1, "The frozen multiresolution schedule rejected this input. Try --mode single.\n")
        parser.exit(1, "FP-CVO did not return a successful pose.\n")
    try:
        pose = parse_pose(poses[0], 16)
    except ValueError as error:
        parser.exit(1, f"Invalid output pose: {error}\n")
    if args.raw:
        sys.stdout.write(result.stdout)
    else:
        for start in range(0, 16, 4):
            print(" ".join(pose[start:start + 4]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
