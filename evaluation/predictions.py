"""Map held-out optimization choices to the measured baseline data."""
import numpy as np
import pandas as pd


OPT_LEVELS = ('O0', 'O1', 'O2', 'O3')


def measured_predictions(dataset: pd.DataFrame, held_out: pd.DataFrame) -> pd.DataFrame:
    """Require exactly one held-out prediction per model and benchmark."""
    if held_out.empty or not held_out['prediction_source'].eq('LOOCV').all():
        raise ValueError("Expected held-out LOOCV predictions. Run stage 06 first.")

    dataset = dataset.rename(columns={
        f'{level}_time': f'{level}_median_time' for level in OPT_LEVELS
        if f'{level}_median_time' not in dataset
    })
    time_cols = [f'{level}_median_time' for level in OPT_LEVELS]
    runtimes = dataset[time_cols].to_numpy(dtype=float)
    if not np.isfinite(runtimes).all() or (runtimes <= 0).any():
        raise ValueError("All baseline runtimes must be finite and positive.")

    dataset_cols = ['program', 'best_opt', *time_cols]
    for metric in ('compile_time', 'code_size'):
        dataset_cols.extend(f'{level}_{metric}' for level in OPT_LEVELS if f'{level}_{metric}' in dataset)

    programs = set(dataset['program'])
    for model, rows in held_out.groupby('model', dropna=False):
        if pd.isna(model) or len(rows) != len(dataset) or set(rows['program']) != programs:
            raise ValueError(f"Expected one prediction per program for {model}.")
    selected = held_out.merge(
        dataset[dataset_cols].rename(columns={'best_opt': 'dataset_best_opt'}),
        on='program', validate='many_to_one',
    )
    if not selected['best_opt'].eq(selected.pop('dataset_best_opt')).all():
        raise ValueError("Predictions and dataset have different benchmark labels. Rerun stage 06.")

    levels = pd.Index(OPT_LEVELS)
    choices = levels.get_indexer(selected['predicted_opt'])
    oracle = levels.get_indexer(selected['best_opt'])
    if (choices < 0).any() or (oracle < 0).any():
        raise ValueError("Optimization levels must be O0, O1, O2, or O3.")

    rows = np.arange(len(selected))
    times = selected[time_cols].to_numpy(dtype=float)
    if not np.array_equal(times[rows, oracle], times.min(axis=1)):
        raise ValueError("Dataset labels do not select the minimum median runtime.")
    selected['correct'] = choices == oracle
    selected['ml_selected_time'] = times[rows, choices]
    selected['oracle_time'] = times[rows, oracle]
    for metric in ('compile_time', 'code_size'):
        cols = [f'{level}_{metric}' for level in OPT_LEVELS]
        if all(col in selected for col in cols):
            values = selected[cols].to_numpy(dtype=float)
            selected[f'ml_{metric}'] = values[rows, choices]
            selected[f'oracle_{metric}'] = values[rows, oracle]
    return selected
