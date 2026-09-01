#!/usr/bin/env python3
"""Comprehensive evaluation: compare ML-selected optimization vs baselines.

Computes classification accuracy, runtime comparison (O0/O1/O2/O3/ML/Oracle),
statistical tests, and generates the final performance comparison table.

Usage:
    python scripts/08_evaluate.py --dataset datasets/dataset.csv --predictions results/ml_predictions.csv
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from evaluation.metrics import (
    compute_speedup, compute_improvement_pct, compute_code_size_reduction,
    compute_geomean_speedup
)
from evaluation.statistical_tests import wilcoxon_test, bootstrap_ci, cohens_d
from evaluation.ablation import run_ablation


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate ML optimization selection")
    parser.add_argument("--dataset", default="datasets/dataset.csv")
    parser.add_argument("--predictions", default="results/ml_predictions.csv")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Load data
    try:
        df = pd.read_csv(args.dataset)
    except FileNotFoundError:
        logger.error(f"Dataset not found: {args.dataset}")
        sys.exit(1)

    # Check for required time columns
    time_cols = {}
    for opt in ['O0', 'O1', 'O2', 'O3']:
        candidates = [f'{opt}_median_time', f'{opt}_time']
        for c in candidates:
            if c in df.columns:
                time_cols[opt] = c
                break

    if len(time_cols) < 4:
        logger.warning(f"Only found time columns for: {list(time_cols.keys())}")

    # =============================================================
    # 1. Baseline Performance Analysis
    # =============================================================
    logger.info("\n" + "=" * 60)
    logger.info("BASELINE PERFORMANCE ANALYSIS")
    logger.info("=" * 60)

    comparison_rows = []
    for opt, col in time_cols.items():
        times = df[col].values
        row = {
            'Approach': opt,
            'Mean_Runtime_s': round(np.mean(times), 6),
            'Median_Runtime_s': round(np.median(times), 6),
            'Std_Runtime_s': round(np.std(times), 6),
        }
        comparison_rows.append(row)
        logger.info(f"  {opt}: mean={row['Mean_Runtime_s']:.6f}s, "
                     f"median={row['Median_Runtime_s']:.6f}s, "
                     f"std={row['Std_Runtime_s']:.6f}s")

    # =============================================================
    # 2. ML Prediction Performance (if available)
    # =============================================================
    try:
        pred_df = pd.read_csv(args.predictions)
        has_predictions = True
    except FileNotFoundError:
        logger.warning(f"Predictions file not found: {args.predictions}")
        has_predictions = False

    if has_predictions:
        logger.info("\n" + "=" * 60)
        logger.info("ML PREDICTION PERFORMANCE")
        logger.info("=" * 60)

        # Classification accuracy
        if 'correct' in pred_df.columns:
            accuracy = pred_df['correct'].mean()
            logger.info(f"  Classification Accuracy: {accuracy:.4f}")

        # ML runtime
        if 'ml_selected_time' in pred_df.columns:
            ml_times = pred_df['ml_selected_time'].values
            ml_row = {
                'Approach': 'ML-Selected',
                'Mean_Runtime_s': round(np.mean(ml_times), 6),
                'Median_Runtime_s': round(np.median(ml_times), 6),
                'Std_Runtime_s': round(np.std(ml_times), 6),
            }
            comparison_rows.append(ml_row)
            logger.info(f"  ML: mean={ml_row['Mean_Runtime_s']:.6f}s, "
                         f"median={ml_row['Median_Runtime_s']:.6f}s")

        # Oracle (always picks truly best)
        if 'oracle_time' in pred_df.columns:
            oracle_times = pred_df['oracle_time'].values
            oracle_row = {
                'Approach': 'Oracle',
                'Mean_Runtime_s': round(np.mean(oracle_times), 6),
                'Median_Runtime_s': round(np.median(oracle_times), 6),
                'Std_Runtime_s': round(np.std(oracle_times), 6),
            }
            comparison_rows.append(oracle_row)

        # =============================================================
        # 3. Speedup Analysis
        # =============================================================
        logger.info("\n" + "=" * 60)
        logger.info("SPEEDUP ANALYSIS (ML vs Baselines)")
        logger.info("=" * 60)

        if 'ml_selected_time' in pred_df.columns:
            for opt in ['O0', 'O1', 'O2', 'O3']:
                opt_col = f'{opt}_median_time'
                if opt_col in pred_df.columns:
                    baseline_times = pred_df[opt_col].values
                    speedups = [compute_speedup(b, m) for b, m in zip(baseline_times, ml_times)]
                    improvements = [compute_improvement_pct(b, m) for b, m in zip(baseline_times, ml_times)]
                    geomean = compute_geomean_speedup(speedups)

                    logger.info(f"\n  ML vs {opt}:")
                    logger.info(f"    Geometric mean speedup: {geomean:.4f}x")
                    logger.info(f"    Mean improvement: {np.mean(improvements):.2f}%")
                    logger.info(f"    Programs improved: {sum(1 for i in improvements if i > 0)}/{len(improvements)}")
                    logger.info(f"    Programs degraded: {sum(1 for i in improvements if i < 0)}/{len(improvements)}")

        # =============================================================
        # 4. Statistical Tests
        # =============================================================
        logger.info("\n" + "=" * 60)
        logger.info("STATISTICAL ANALYSIS")
        logger.info("=" * 60)

        if 'ml_selected_time' in pred_df.columns:
            for opt in ['O2', 'O3']:
                opt_col = f'{opt}_median_time'
                if opt_col in pred_df.columns:
                    baseline = pred_df[opt_col].values
                    
                    try:
                        stat, pval = wilcoxon_test(baseline, ml_times)
                        logger.info(f"\n  Wilcoxon signed-rank test (ML vs {opt}):")
                        logger.info(f"    Statistic: {stat:.4f}")
                        logger.info(f"    p-value: {pval:.6f}")
                        logger.info(f"    Significant at α=0.05: {'Yes' if pval < 0.05 else 'No'}")
                    except Exception as e:
                        logger.warning(f"  Wilcoxon test failed for {opt}: {e}")

                    try:
                        d = cohens_d(baseline, ml_times)
                        logger.info(f"    Cohen's d: {d:.4f}")
                    except Exception as e:
                        logger.warning(f"  Cohen's d failed: {e}")

                    try:
                        ci_low, ci_high = bootstrap_ci(ml_times - baseline)
                        logger.info(f"    95% Bootstrap CI for difference: [{ci_low:.6f}, {ci_high:.6f}]")
                    except Exception as e:
                        logger.warning(f"  Bootstrap CI failed: {e}")

        # =============================================================
        # 5. Error Analysis
        # =============================================================
        logger.info("\n" + "=" * 60)
        logger.info("ERROR ANALYSIS")
        logger.info("=" * 60)

        if 'correct' in pred_df.columns and 'predicted_opt' in pred_df.columns:
            wrong = pred_df[pred_df['correct'] == False]
            if len(wrong) > 0:
                logger.info(f"\n  Incorrectly predicted programs: {len(wrong)}")
                for _, row in wrong.iterrows():
                    prog = row.get('program', 'unknown')
                    pred = row.get('predicted_opt', '?')
                    actual = row.get('actual_best_opt', '?')
                    ml_t = row.get('ml_selected_time', 0)
                    oracle_t = row.get('oracle_time', 0)
                    perf_gap = ((ml_t - oracle_t) / oracle_t * 100) if oracle_t > 0 else 0
                    logger.info(f"    {prog}: predicted={pred}, actual={actual}, "
                                 f"performance gap={perf_gap:.2f}%")
            else:
                logger.info("  All predictions correct!")

    # Save comparison table
    comp_df = pd.DataFrame(comparison_rows)
    comp_path = f"{args.output_dir}/performance_comparison.csv"
    comp_df.to_csv(comp_path, index=False)
    logger.info(f"\n\nPerformance comparison saved to {comp_path}")
    logger.info(f"\n{comp_df.to_string(index=False)}")

    # =============================================================
    # 6. Feature Ablation Study
    # =============================================================
    logger.info("\n" + "=" * 60)
    logger.info("FEATURE ABLATION STUDY")
    logger.info("=" * 60)
    try:
        abl_df = run_ablation(df)
        abl_path = f"{args.output_dir}/ablation_results.csv"
        abl_df.to_csv(abl_path, index=False)
        logger.info(f"Ablation results saved to {abl_path}")
        logger.info(f"\n{abl_df.to_string(index=False)}")
    except Exception as e:
        logger.warning(f"Ablation study failed: {e}")



if __name__ == "__main__":
    main()
