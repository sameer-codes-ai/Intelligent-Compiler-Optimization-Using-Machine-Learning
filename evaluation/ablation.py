"""Leave-one-out evaluation of LLVM IR feature subsets."""
import numpy as np
import pandas as pd

from feature_extraction.feature_definitions import ALL_FEATURES, FEATURE_NAMES, FeatureCategory
from models.model_utils import run_loocv
from models.random_forest import RandomForestWrapper


def run_ablation(df: pd.DataFrame, model_class=RandomForestWrapper, *, seed: int = 42) -> pd.DataFrame:
    y = df['best_opt'].to_numpy()
    subsets = {'ALL': FEATURE_NAMES}
    for category in FeatureCategory:
        subsets[category.name] = tuple(
            feature.name for feature in ALL_FEATURES if feature.category == category
        )

    results = []
    for name, columns in subsets.items():
        X = df[list(columns)].to_numpy(dtype=np.float64)
        _, _, accuracy = run_loocv(model_class(random_state=seed), X, y)
        results.append({'Feature_Subset': name, 'Num_Features': len(columns), 'Accuracy': round(accuracy, 4)})
    X = df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    for k in (10, 5):
        _, _, accuracy = run_loocv(model_class(random_state=seed), X, y, top_k=k)
        results.append({'Feature_Subset': f'TOP_{k}', 'Num_Features': k, 'Accuracy': round(accuracy, 4)})
    return pd.DataFrame(results)
