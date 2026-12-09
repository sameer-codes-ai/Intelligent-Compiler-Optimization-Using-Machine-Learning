#!/usr/bin/env python3
"""Export held-out benchmark predictions or compile and time a new source file."""
import argparse
import csv
import logging
import math
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.predictions import OPT_LEVELS, measured_predictions
from feature_extraction.feature_definitions import FEATURE_NAMES
from feature_extraction.feature_extractor import FeatureExtractor
from models.model_utils import load_model


def compile_source(args):
    source = args.source.resolve(strict=True)
    binary = (args.binary or Path('build') / source.stem).resolve()
    report = (args.output or binary.with_suffix('.csv')).resolve()
    existing_inputs = [source, Path(args.model).resolve(), *(path.resolve() for path in args.extra_source)]
    if report == binary or binary in existing_inputs or report in existing_inputs:
        raise ValueError("Binary and report paths must be distinct from the source and model paths.")
    if binary.exists() or report.exists():
        raise FileExistsError("Binary or report already exists. Choose fresh output paths.")
    driver = args.clang or ('clang++' if source.suffix in {'.C', '.cc', '.cpp', '.cxx', '.c++'} else 'clang')
    binary.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=binary.parent) as scratch:
        ir = Path(scratch) / 'source.ll'
        executable = Path(scratch) / binary.name
        start = perf_counter()
        subprocess.run([driver, *args.compile_arg, '-O0', '-S', '-emit-llvm', str(source), '-o', str(ir)],
                       check=True, timeout=args.timeout)
        ir_time = perf_counter() - start
        start = perf_counter()
        features = FeatureExtractor().extract_from_file(ir)
        feature_time = perf_counter() - start

        start = perf_counter()
        model = load_model(args.model)
        load_time = perf_counter() - start
        names = getattr(model, 'feature_names_', None)
        if not names or set(names) != set(FEATURE_NAMES):
            raise ValueError("Checkpoint is missing the current feature schema. Retrain with stage 06.")
        start = perf_counter()
        level = model.predict([[features[name] for name in names]])[0]
        inference_time = perf_counter() - start
        if level not in OPT_LEVELS:
            raise ValueError(f"Model predicted an unsupported optimization level: {level}")

        timing_flags = ['-DPOLYBENCH_TIME'] if args.polybench_time else []
        start = perf_counter()
        subprocess.run(
            [driver, *args.compile_arg, f'-{level}', *timing_flags, str(source),
             *(str(path.resolve()) for path in args.extra_source), *args.link_arg, '-o', str(executable)],
            check=True, timeout=args.timeout,
        )
        compile_time = perf_counter() - start
        runtimes = []
        for run in range(args.runs + 1):
            start = perf_counter()
            process = subprocess.run([str(executable), *args.program_arg], check=True,
                                     timeout=args.timeout, capture_output=args.polybench_time, text=True)
            elapsed = perf_counter() - start
            if args.polybench_time:
                lines = (process.stdout + '\n' + process.stderr).splitlines()
                timings = [float(line.strip()) for line in lines if line.strip().replace('.', '', 1).isdigit()]
                if len(timings) != 1 or not math.isfinite(timings[0]) or timings[0] <= 0:
                    raise ValueError("Expected one positive PolyBench kernel time. Increase the dataset if it rounds to zero.")
                elapsed = timings[0]
            if run:
                runtimes.append(elapsed)

        result = {
            'program': source.stem, 'predicted_opt': level, 'runs': args.runs,
            'runtime_method': 'polybench_kernel' if args.polybench_time else 'process_wall_clock',
            'ml_runtime': statistics.median(runtimes), 'ml_compile_time': compile_time,
            'ml_code_size': executable.stat().st_size, 'inference_time_ms': inference_time * 1000,
            'ir_generation_time_s': ir_time, 'feature_extraction_time_s': feature_time,
            'model_load_time_s': load_time,
        }
        os.link(executable, binary)
        try:
            stream = report.open('x', newline='', encoding='utf-8')
        except OSError:
            binary.unlink()
            raise
        try:
            with stream:
                writer = csv.DictWriter(stream, fieldnames=result)
                writer.writeheader()
                writer.writerow(result)
        except OSError:
            report.unlink(missing_ok=True)
            binary.unlink(missing_ok=True)
            raise
    return binary, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='datasets/dataset.csv')
    parser.add_argument('--fold-predictions', default='results/held_out_predictions.csv')
    parser.add_argument('--evaluation-model', default='RandomForest')
    parser.add_argument('--model', default='models/saved/randomforest_model.pkl',
                        help='Locally trained model checkpoint for source mode')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--clang')
    parser.add_argument('--compile-arg', action='append', default=[], metavar='FLAG')
    parser.add_argument('--extra-source', action='append', default=[], type=Path)
    parser.add_argument('--link-arg', action='append', default=[], metavar='FLAG')
    parser.add_argument('--program-arg', action='append', default=[], metavar='ARG')
    parser.add_argument('--polybench-time', action='store_true')
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--timeout', type=float, default=60)
    args = parser.parse_args()
    if args.runs <= 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--runs and --timeout must be positive.")

    try:
        if args.source:
            binary, report = compile_source(args)
            print(f"Compiled {binary}. Measurements saved to {report}.")
        else:
            dataset = pd.read_csv(args.dataset)
            predictions = pd.read_csv(args.fold_predictions)
            predictions = measured_predictions(dataset, predictions.loc[predictions['model'] == args.evaluation_model])
            output = args.output or Path('results/ml_predictions.csv')
            output.parent.mkdir(parents=True, exist_ok=True)
            predictions.to_csv(output, index=False)
            print(f"{args.evaluation_model} held-out accuracy: {predictions['correct'].mean():.4f}. Saved to {output}.")
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
