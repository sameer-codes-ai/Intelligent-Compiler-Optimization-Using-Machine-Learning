#!/usr/bin/env python3
"""Compile, verify, and time explicit LLVM pipelines on PolyBench/C 3.2 programs."""
import argparse
import csv
import hashlib
import json
import math
import platform
import random
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
POLYBENCH = ROOT / "benchmarks" / "polybench"
CONFIG = Path(__file__).with_name("v2_pipelines.json")
PILOT_SOURCES = (
    POLYBENCH / "linear-algebra/kernels/gemm/gemm.c",
    POLYBENCH / "stencils/jacobi-2d-imper/jacobi-2d-imper.c",
    POLYBENCH / "medley/floyd-warshall/floyd-warshall.c",
)
CONTROL = "opt-O2"
STOCK_LEVELS = {"clang-O2": "-O2", "clang-O3": "-O3"}
NON_FINITE = re.compile(rb"(?:^|\s)[+-]?(?:nan|inf(?:inity)?)(?:\s|$)", re.IGNORECASE)
sys.path.insert(0, str(ROOT))

from feature_extraction.feature_definitions import FEATURE_NAMES
from feature_extraction.feature_extractor import FeatureExtractor


def run_command(command, timeout):
    start = perf_counter()
    try:
        completed = subprocess.run(
            command, capture_output=True, check=True, timeout=timeout,
        )
    except subprocess.CalledProcessError as error:
        diagnostic = error.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"{command[0]} exited {error.returncode}: {diagnostic}") from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"{command[0]} exceeded {timeout:g} s") from error
    return completed, perf_counter() - start


def load_candidates(path):
    candidates = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(candidates, dict) or candidates.get(CONTROL) != "default<O2>":
        raise ValueError(f"Pipeline manifest must define {CONTROL} as default<O2>.")
    for name, pipeline in candidates.items():
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) or name in STOCK_LEVELS:
            raise ValueError(f"Invalid or reserved candidate name: {name}")
        if not isinstance(pipeline, str) or not pipeline.strip():
            raise ValueError(f"Empty or invalid pipeline for {name}.")
    return {CONTROL: candidates[CONTROL], **candidates, **dict.fromkeys(STOCK_LEVELS)}


def toolchain_versions(args):
    versions = {}
    numbers = set()
    for driver in (args.clang, args.opt, args.llc):
        result, _ = run_command([driver, "--version"], args.timeout)
        version = result.stdout.decode()
        match = re.search(r"\bversion\s+(\d+\.\d+\.\d+)", version)
        if not match:
            raise ValueError(f"Could not identify LLVM version for {driver}.")
        versions[driver] = version.strip()
        numbers.add(match.group(1))
    if len(numbers) != 1:
        raise ValueError("clang, opt, and llc must come from the same LLVM release.")
    return versions


def output_digest(binary, timeout):
    # PolyBench 3.2 prints arrays to stderr when argc > 42 and argv[0] is empty.
    result, _ = run_command(
        ["bash", "-c", 'binary=$1; shift; exec -a "" "$binary" "$@"', "_", binary, *(["dump"] * 43)],
        timeout,
    )
    if not result.stderr.strip() or NON_FINITE.search(result.stderr):
        raise ValueError("Expected finite PolyBench result arrays on stderr.")
    return hashlib.sha256(result.stderr).hexdigest()


def kernel_time(binary, timeout):
    result, _ = run_command([binary], timeout)
    output = result.stdout.strip()
    elapsed = float(output) if re.fullmatch(rb"[0-9]+\.[0-9]+", output) else 0
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError(f"Expected one positive PolyBench kernel time, got {output!r}.")
    return elapsed


def build_candidate(args, source, work, flags, support, pristine, frontend_s, name, pipeline):
    binary, obj = work / name, work / f"{name}.o"
    stages = {"frontend_s": frontend_s, "opt_s": None, "codegen_s": None, "link_s": None}
    ir_sha = None
    if pipeline is None:
        _, stages["codegen_s"] = run_command(
            [args.clang, STOCK_LEVELS[name], *flags, "-c", source, "-o", obj], args.timeout,
        )
        stages["frontend_s"] = None
    else:
        optimized = work / f"{name}.bc"
        opt_command = [args.opt, f"-passes={pipeline}", pristine]
        run_command([*opt_command, "-verify-each", "-disable-output"], args.timeout)
        _, stages["opt_s"] = run_command([*opt_command, "-o", optimized], args.timeout)
        ir_sha = hashlib.sha256(optimized.read_bytes()).hexdigest()
        _, stages["codegen_s"] = run_command(
            [args.llc, "-O2", "-filetype=obj", "-relocation-model=pic", optimized, "-o", obj], args.timeout,
        )
    _, stages["link_s"] = run_command([args.clang, obj, support, "-lm", "-o", binary], args.timeout)
    return binary, {
        **stages,
        "compile_s": sum(value for value in stages.values() if value is not None),
        "executable_bytes": binary.stat().st_size,
        "ir_sha256": ir_sha,
        "object_sha256": hashlib.sha256(obj.read_bytes()).hexdigest(),
    }


def measure(args, program, binaries, summaries):
    active = []
    samples = {name: [] for name in binaries}
    order = list(binaries)
    random.Random(args.seed).shuffle(order)
    for name in order:
        try:
            kernel_time(binaries[name], args.timeout)
            active.append(name)
        except (OSError, RuntimeError, ValueError) as error:
            summaries[name].update(status="timing_failed", diagnostic=str(error))
    observations = []
    for run in range(args.runs):
        shift = run % len(active) if active else 0
        for position, name in enumerate(active[shift:] + active[:shift], start=1):
            if summaries[name]["status"] != "pass":
                continue
            try:
                elapsed = kernel_time(binaries[name], args.timeout)
            except (OSError, RuntimeError, ValueError) as error:
                summaries[name].update(status="timing_failed", diagnostic=str(error))
                continue
            samples[name].append(elapsed)
            observations.append((program, args.preset, name, run + 1, position, elapsed))

    control = samples.get(CONTROL, [])
    for row in summaries.values():
        if row["status"] != "pass":
            continue
        times = samples[row["timed_as"]]
        if len(times) != args.runs:
            row.update(status="timing_failed", diagnostic="Representative timing did not complete.")
            continue
        median = statistics.median(times)
        q1, _, q3 = statistics.quantiles(times, n=4, method="inclusive")
        row.update(
            median_runtime_s=median, iqr_runtime_s=q3 - q1,
            speedup_vs_opt_O2=statistics.median(control) / median if len(control) == args.runs else None,
        )
    return observations


def run_program(args, source, candidates, extractor):
    work = args.outdir / source.stem
    work.mkdir()
    utilities = POLYBENCH / "utilities"
    flags = [f"-I{utilities}", f"-I{source.parent}", "-DPOLYBENCH_TIME", f"-D{args.preset}="]
    support = work / "polybench.o"
    run_command([args.clang, "-O2", *flags, "-c", utilities / "polybench.c", "-o", support], args.timeout)
    reference = work / "reference-O0"
    run_command([args.clang, "-O0", *flags, source, support, "-lm", "-o", reference], args.timeout)
    reference_sha = output_digest(reference, args.timeout)
    pristine = work / "input.ll"
    _, frontend_s = run_command(
        [args.clang, "-O2", *flags, "-Xclang", "-disable-llvm-passes", "-S", "-emit-llvm",
         source, "-o", pristine],
        args.timeout,
    )
    features = extractor.extract_from_file(pristine)

    summaries, unique_objects, binaries = {}, {}, {}
    for name, pipeline in candidates.items():
        row = {"program": source.stem, "preset": args.preset, "candidate": name,
               "pipeline": pipeline or STOCK_LEVELS[name], "reference_sha256": reference_sha}
        summaries[name] = row
        try:
            binary, metrics = build_candidate(args, source, work, flags, support, pristine, frontend_s, name, pipeline)
        except (OSError, RuntimeError, ValueError) as error:
            row.update(status="build_failed", diagnostic=str(error))
            continue
        row.update(metrics)
        try:
            digest = output_digest(binary, args.timeout)
            row["output_sha256"] = digest
            if digest != reference_sha:
                raise ValueError("Printed result arrays differ from the -O0 reference.")
        except (OSError, RuntimeError, ValueError) as error:
            row.update(status="output_failed", diagnostic=str(error))
            continue
        representative = unique_objects.setdefault(row["object_sha256"], name) if pipeline else name
        row.update(status="pass", timed_as=representative)
        if name == representative:
            binaries[name] = binary

    observations = measure(args, source.stem, binaries, summaries)
    return list(summaries.values()), observations, (source.stem, args.preset, *(features[c] for c in FEATURE_NAMES))


SUMMARY_COLUMNS = (
    "program", "preset", "candidate", "pipeline", "status", "diagnostic", "timed_as",
    "frontend_s", "opt_s", "codegen_s", "link_s", "compile_s", "executable_bytes",
    "ir_sha256", "object_sha256", "reference_sha256", "output_sha256", "median_runtime_s",
    "iqr_runtime_s", "speedup_vs_opt_O2",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", metavar="POLYBENCH_C_FILE", nargs="*", type=Path)
    parser.add_argument("--pipelines", type=Path, default=CONFIG)
    parser.add_argument("--outdir", type=Path, default=ROOT / "build/pass-pilot")
    parser.add_argument("--preset", choices=("SMALL_DATASET", "STANDARD_DATASET"), default="SMALL_DATASET")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=120)
    for driver in ("clang", "opt", "llc"):
        parser.add_argument(f"--{driver}", default=driver)
    args = parser.parse_args()
    if args.runs < 2 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Use at least two measured runs and a positive timeout.")
    try:
        sources = [path.resolve(strict=True) for path in (args.sources or PILOT_SOURCES)]
        if any(not path.is_file() or path.suffix != ".c" for path in sources):
            raise ValueError("Each source must be a PolyBench/C file.")
        if len({path.stem for path in sources}) != len(sources):
            raise ValueError("Source files must have distinct basenames.")
        candidates = load_candidates(args.pipelines)
        versions = toolchain_versions(args)
        args.outdir = args.outdir.resolve()
        args.outdir.mkdir(parents=True)
        extractor = FeatureExtractor()
        metadata = {
            "started_utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
            "sources": [str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path) for path in sources],
            "toolchain": versions, "preset": args.preset, "pipelines": candidates,
            "warmups": 1, "runs": args.runs, "seed": args.seed, "timeout_s": args.timeout,
        }
        (args.outdir / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        failed = False
        with (
            (args.outdir / "summary.csv").open("w", newline="", encoding="utf-8") as summary_stream,
            (args.outdir / "runtime_results.csv").open("w", newline="", encoding="utf-8") as runtime_stream,
            (args.outdir / "features.csv").open("w", newline="", encoding="utf-8") as feature_stream,
        ):
            summaries = csv.DictWriter(summary_stream, SUMMARY_COLUMNS)
            timings, features = csv.writer(runtime_stream), csv.writer(feature_stream)
            summaries.writeheader()
            timings.writerow(("program", "preset", "candidate", "run", "position", "runtime_s"))
            features.writerow(("program", "preset", *FEATURE_NAMES))
            for source in sources:
                print(f"Running {source.stem} ({args.preset})", flush=True)
                try:
                    rows, observations, feature_row = run_program(args, source, candidates, extractor)
                except (OSError, RuntimeError, ValueError) as error:
                    summaries.writerow({"program": source.stem, "preset": args.preset, "status": "setup_failed",
                                        "diagnostic": str(error)})
                    print(f"{source.stem}: {error}", file=sys.stderr)
                    failed = True
                else:
                    summaries.writerows(rows)
                    timings.writerows(observations)
                    features.writerow(feature_row)
                    failed |= any(row["status"] != "pass" for row in rows)
                for stream in (summary_stream, runtime_stream, feature_stream):
                    stream.flush()
        print(f"Pilot reports saved to {args.outdir}")
    except (OSError, RuntimeError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
