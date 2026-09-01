"""Compiler-specific performance metrics."""
import numpy as np
import pandas as pd
from typing import Dict, Any, List

def compute_speedup(baseline_time: float, optimized_time: float) -> float:
    return baseline_time / optimized_time if optimized_time > 0 else 1.0

def compute_improvement_pct(baseline_time: float, optimized_time: float) -> float:
    return ((baseline_time - optimized_time) / baseline_time * 100) if baseline_time > 0 else 0.0

def compute_code_size_reduction(baseline_size: float, optimized_size: float) -> float:
    return ((baseline_size - optimized_size) / baseline_size * 100) if baseline_size > 0 else 0.0

def compute_geomean_speedup(speedups: np.ndarray) -> float:
    speedups = np.array(speedups)
    speedups = speedups[speedups > 0]
    if len(speedups) == 0:
        return 1.0
    return np.exp(np.mean(np.log(speedups)))

def compute_overhead(ml_compile_time: float, baseline_compile_time: float, inference_time: float) -> float:
    return ml_compile_time + inference_time - baseline_compile_time

def generate_comparison_table(results_dict: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    df = pd.DataFrame(results_dict).T
    return df
