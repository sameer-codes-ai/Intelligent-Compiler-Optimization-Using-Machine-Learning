#!/usr/bin/env python3
"""Compare held-out optimization choices with fixed levels and the measured oracle."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.ablation import run_ablation
from evaluation.metrics import compute_geomean_speedup
from evaluation.predictions import OPT_LEVELS, measured_predictions
from evaluation.statistical_tests import bootstrap_ci, wilcoxon_test


def performance_summary(selected: pd.DataFrame) -> pd.DataFrame:
    approaches = {level: (f'{level}_median_time', f'{level}_compile_time', f'{level}_code_size')
                  for level in OPT_LEVELS}
    approaches['ML-Selected'] = ('ml_selected_time', 'ml_compile_time', 'ml_code_size')
    approaches['Oracle'] = ('oracle_time', 'oracle_compile_time', 'oracle_code_size')
    rows = []
    for name, (runtime, compile_time, size) in approaches.items():
        values = selected[runtime].to_numpy()
        rows.append({
            'Approach': name,
            'Mean_Runtime_s': round(values.mean(), 6),
            'Median_Runtime_s': round(np.median(values), 6),
            'Std_Runtime_s': round(values.std(), 6),
            'Geomean_Speedup_vs_O0': round(compute_geomean_speedup(selected['O0_median_time'] / values), 6),
            'Mean_Baseline_Compile_Time_s': round(selected[compile_time].mean(), 6) if compile_time in selected else None,
            'Mean_Baseline_Executable_Bytes': round(selected[size].mean(), 2) if size in selected else None,
        })
    return pd.DataFrame(rows)


def paired_comparisons(predictions: pd.DataFrame, seed: int) -> pd.DataFrame:
    rows = []
    for model, selected in predictions.groupby('model', sort=False):
        measured = selected['ml_selected_time'].to_numpy()
        for level in OPT_LEVELS:
            baseline = selected[f'{level}_median_time'].to_numpy()
            speedup = baseline / measured
            low, high = np.exp(bootstrap_ci(np.log(speedup), seed=seed))
            delta = measured - baseline
            _, p_value = wilcoxon_test(baseline, measured)
            rows.append({
                'Model': model, 'Fixed_Level': level,
                'Geomean_Speedup': np.exp(np.log(speedup).mean()),
                'Speedup_CI_Low_95': low, 'Speedup_CI_High_95': high,
                'Wilcoxon_p_unadjusted': p_value,
                'Faster': (delta < 0).sum(), 'Tied': (delta == 0).sum(), 'Slower': (delta > 0).sum(),
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='datasets/dataset.csv')
    parser.add_argument('--fold-predictions', default='results/held_out_predictions.csv')
    parser.add_argument('--predictions', default='results/ml_predictions.csv', help='Primary model export from stage 07')
    parser.add_argument('--output-dir', type=Path, default=Path('results'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    try:
        dataset = pd.read_csv(args.dataset)
        predictions = measured_predictions(dataset, pd.read_csv(args.fold_predictions))
        primary_export = pd.read_csv(args.predictions)
        model, = primary_export['model'].unique()
        primary = predictions[predictions['model'] == model]
        columns = ['program', 'model', 'predicted_opt', 'best_opt', 'prediction_source']
        expected = primary[columns].sort_values('program').reset_index(drop=True)
        actual = primary_export[columns].sort_values('program').reset_index(drop=True)
        if primary.empty or not expected.equals(actual):
            raise ValueError("Primary predictions differ from the held-out folds. Rerun stage 07.")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    summary = performance_summary(primary)
    comparisons = paired_comparisons(predictions, args.seed)
    for level in OPT_LEVELS:
        predictions[f'speedup_vs_{level}'] = predictions[f'{level}_median_time'] / predictions['ml_selected_time']
    predictions['runtime_over_oracle'] = predictions['ml_selected_time'] / predictions['oracle_time']
    ablation = run_ablation(dataset, seed=args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for table, filename in (
        (summary, 'performance_comparison.csv'),
        (comparisons, 'paired_comparisons.csv'),
        (predictions, 'per_program_performance.csv'),
        (ablation, 'ablation_results.csv'),
    ):
        table.to_csv(args.output_dir / filename, index=False, float_format='%.8g')
    print(f"Primary model: {model}\n{summary.to_string(index=False)}")
    print(f"Paired comparisons, per-program results and ablation saved to {args.output_dir}.")


if __name__ == '__main__':
    main()
