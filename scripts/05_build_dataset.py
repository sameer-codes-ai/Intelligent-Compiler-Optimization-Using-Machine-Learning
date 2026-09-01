#!/usr/bin/env python3
"""Build the final dataset by joining features, compile times, and runtime results."""
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)

def main():
    parser = argparse.ArgumentParser(description="Build dataset for ML training.")
    parser.add_argument("--features", default="datasets/features.csv")
    parser.add_argument("--runtime", default="datasets/raw/runtime_results.csv")
    parser.add_argument("--compile", default="datasets/raw/compile_results.csv")
    parser.add_argument("--output", default="datasets/dataset.csv")
    args = parser.parse_args()

    # Stub data logic if files don't exist
    try:
        features_df = pd.read_csv(args.features)
        runtime_df = pd.read_csv(args.runtime)
        compile_df = pd.read_csv(args.compile)
    except FileNotFoundError:
        logging.warning("Missing input files. Please ensure features, runtime, and compile CSVs exist.")
        return

    # Compute median runtime per program and opt_level
    median_runtime = runtime_df.groupby(['program', 'opt_level'])['runtime'].median().unstack(fill_value=np.nan)
    median_runtime.columns = [f"{c}_median_time" for c in median_runtime.columns]

    # Compute best opt level
    best_opt = median_runtime.idxmin(axis=1).apply(lambda x: x.split('_')[0])
    best_opt.name = 'best_opt'

    # Process compile results
    compile_pivot = compile_df.pivot(index='program', columns='opt_level', values='code_size')
    compile_pivot.columns = [f"{c}_code_size" for c in compile_pivot.columns]

    # Join everything
    dataset = features_df.set_index('program').join([best_opt, median_runtime, compile_pivot]).reset_index()
    
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(args.output, index=False)
    
    logging.info(f"Dataset built and saved to {args.output}")
    
    # Label distribution
    counts = dataset['best_opt'].value_counts()
    logging.info(f"Label distribution:\n{counts}")
    
    for cls, count in counts.items():
        if count < 3:
            logging.warning(f"Class imbalance: {cls} has only {count} samples.")

if __name__ == "__main__":
    main()
