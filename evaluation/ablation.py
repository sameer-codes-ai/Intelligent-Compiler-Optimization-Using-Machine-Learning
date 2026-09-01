"""Feature ablation study."""
import pandas as pd
import numpy as np
from typing import Any, List, Dict
from models.model_utils import run_loocv
from models.random_forest import RandomForestWrapper

STRUCTURAL = ['num_functions', 'num_basic_blocks', 'num_instructions', 'num_globals', 'avg_bb_size', 'max_bb_size']
CONTROL_FLOW = ['num_branches', 'num_cond_branches', 'num_uncond_branches', 'num_phi_nodes', 'num_switch_insts']
INSTRUCTION_MIX = ['num_load', 'num_store', 'num_alloca', 'num_call', 'num_int_arith', 'num_float_arith', 'num_icmp', 'num_fcmp', 'num_gep', 'num_bitcast']
DERIVED = ['branch_density', 'memory_density', 'arith_density', 'avg_args_per_func', 'inst_per_func']

def run_ablation(df: pd.DataFrame, model_class: Any = RandomForestWrapper) -> pd.DataFrame:
    """Runs LOOCV on different feature subsets to measure their impact on prediction accuracy."""
    available_cols = set(df.columns)
    
    y = df['best_opt'].values
    
    subsets = {
        'ALL': [c for c in df.columns if not c.endswith('_time') and not c.endswith('_size') and c not in ['program', 'best_opt']],
        'STRUCTURAL': [c for c in STRUCTURAL if c in available_cols],
        'CONTROL_FLOW': [c for c in CONTROL_FLOW if c in available_cols],
        'INSTRUCTION_MIX': [c for c in INSTRUCTION_MIX if c in available_cols],
        'DERIVED': [c for c in DERIVED if c in available_cols],
    }
    
    # Add top 5/10 if feature importance exists
    all_features = subsets['ALL']
    if len(all_features) >= 10:
        subsets['TOP_10'] = all_features[:10]
    if len(all_features) >= 5:
        subsets['TOP_5'] = all_features[:5]
        
    results = []
    for subset_name, features in subsets.items():
        if not features:
            continue
        X = df[features].values.astype(np.float64)
        model = model_class(random_state=42)
        y_pred, y_true, acc = run_loocv(model, X, y)
        results.append({
            'Feature_Subset': subset_name,
            'Num_Features': len(features),
            'Accuracy': round(acc, 4)
        })
        
    return pd.DataFrame(results)
