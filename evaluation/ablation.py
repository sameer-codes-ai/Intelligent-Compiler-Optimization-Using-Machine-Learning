"""Feature ablation study."""
import pandas as pd
import numpy as np
from typing import Any, List, Dict
from models.model_utils import run_loocv

def run_ablation(model_class: Any, X: pd.DataFrame, y: np.Series, feature_names: List[str]) -> pd.DataFrame:
    feature_subsets = {
        'ALL': feature_names,
        'STRUCTURAL': [f for f in feature_names if f.startswith('struct_')],
        'CONTROL_FLOW': [f for f in feature_names if f.startswith('cf_')],
        'INSTRUCTION_MIX': [f for f in feature_names if f.startswith('inst_')],
        'DERIVED': [f for f in feature_names if f.startswith('derived_')],
        'TOP_K': feature_names[:10]  # Simplified placeholder
    }
    
    results = []
    for subset_name, features in feature_subsets.items():
        if not features:
            continue
        X_subset = X[features].values
        model = model_class()
        y_pred, y_true, acc = run_loocv(model, X_subset, y.values)
        results.append({
            'Subset': subset_name,
            'Num_Features': len(features),
            'Accuracy': acc
        })
    
    return pd.DataFrame(results)
