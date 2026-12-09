#!/usr/bin/env python3
"""Build the final dataset by joining features, compile times, and runtime results."""
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Build dataset for ML training.")
    parser.add_argument("--features", default="datasets/features.csv")
    parser.add_argument("--runtime", default="datasets/raw/runtime_results.csv")
    parser.add_argument("--compile", default="datasets/raw/compile_results.csv")
    parser.add_argument("--output", default="datasets/dataset.csv")
    args = parser.parse_args()

    try:
        features_df = pd.read_csv(args.features)
        runtime_df = pd.read_csv(args.runtime)
        compile_df = pd.read_csv(args.compile)
    except FileNotFoundError as e:
        logger.error(f"Missing input file: {e}")
        sys.exit(1)

    # Ensure 'program' column exists in features_df
    if 'program' not in features_df.columns:
        if 'filename' in features_df.columns:
            features_df['program'] = features_df['filename'].astype(str).str.replace(r'\.ll$', '', regex=True)
        else:
            logger.error("Could not determine 'program' column in features CSV.")
            sys.exit(1)

    # Normalize opt_level (strip leading '-')
    runtime_df['opt_level'] = runtime_df['opt_level'].astype(str).str.lstrip('-')
    compile_df['opt_level'] = compile_df['opt_level'].astype(str).str.lstrip('-')

    # Detect runtime column name
    runtime_col = 'runtime_s' if 'runtime_s' in runtime_df.columns else ('runtime' if 'runtime' in runtime_df.columns else None)
    if not runtime_col:
        logger.error("Could not find runtime column in runtime CSV.")
        sys.exit(1)
        
    runtime_df[runtime_col] = pd.to_numeric(runtime_df[runtime_col], errors='coerce')
    if not np.isfinite(runtime_df[runtime_col]).all() or runtime_df[runtime_col].le(0).any():
        parser.error("Runtime measurements must be finite and positive.")
    if 'run' in runtime_df and runtime_df.duplicated(['program', 'opt_level', 'run']).any():
        parser.error("Duplicate program, optimization level, and run in timing measurements.")

    # Compute median runtime per program and opt_level
    median_runtime = runtime_df.groupby(['program', 'opt_level'])[runtime_col].median().unstack()
    if set(median_runtime.columns) != {'O0', 'O1', 'O2', 'O3'} or median_runtime.isna().any().any():
        parser.error("Each benchmark needs runtime measurements at all four levels.")
    median_runtime.columns = [f"{c}_median_time" for c in median_runtime.columns]

    # Compute best opt level (minimum median execution time)
    best_opt = median_runtime.idxmin(axis=1).apply(lambda x: x.split('_')[0])
    best_opt.name = 'best_opt'

    dfs_to_join = [best_opt, median_runtime]

    # Process compile metrics with duplicate handling
    size_col = 'code_size_bytes' if 'code_size_bytes' in compile_df.columns else ('code_size' if 'code_size' in compile_df.columns else None)
    time_col = 'compile_time_s' if 'compile_time_s' in compile_df.columns else ('compile_time' if 'compile_time' in compile_df.columns else None)

    if size_col:
        compile_df[size_col] = pd.to_numeric(compile_df[size_col], errors='coerce')
        valid_size_df = compile_df.dropna(subset=[size_col])
        size_pivot = valid_size_df.pivot_table(index='program', columns='opt_level', values=size_col, aggfunc='last')
        size_pivot.columns = [f"{c}_code_size" for c in size_pivot.columns]
        dfs_to_join.append(size_pivot)

    if time_col:
        compile_df[time_col] = pd.to_numeric(compile_df[time_col], errors='coerce')
        valid_time_df = compile_df.dropna(subset=[time_col])
        time_pivot = valid_time_df.pivot_table(index='program', columns='opt_level', values=time_col, aggfunc='last')
        time_pivot.columns = [f"{c}_compile_time" for c in time_pivot.columns]
        dfs_to_join.append(time_pivot)

    # Join everything with features
    features_clean = features_df.drop(columns=['filename', 'filepath'], errors='ignore')
    dataset = features_clean.set_index('program').join(dfs_to_join, how='inner').reset_index()
    
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(args.output, index=False)
    
    logger.info(f"Dataset built and saved to {args.output}")
    logger.info(f"Dataset shape: {dataset.shape}")
    
    # Label distribution
    counts = dataset['best_opt'].value_counts()
    logger.info(f"Label distribution:\n{counts.to_string()}")
    
    for cls, count in counts.items():
        if count < 3:
            logger.warning(f"Class imbalance: {cls} has only {count} samples.")

if __name__ == "__main__":
    main()
