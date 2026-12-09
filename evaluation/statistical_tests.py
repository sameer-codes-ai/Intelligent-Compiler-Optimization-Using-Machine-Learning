"""Statistical analysis for performance evaluation."""
import numpy as np
from scipy import stats
from typing import Tuple, Dict

def wilcoxon_test(baseline_times: np.ndarray, ml_times: np.ndarray) -> Tuple[float, float]:
    differences = np.array(baseline_times) - np.array(ml_times)
    if np.all(differences == 0):
        return 0.0, 1.0
    return stats.wilcoxon(baseline_times, ml_times)

def paired_ttest(baseline_times: np.ndarray, ml_times: np.ndarray) -> Tuple[float, float]:
    return stats.ttest_rel(baseline_times, ml_times)

def bootstrap_ci(data: np.ndarray, n_bootstrap: int = 10000, ci: float = 0.95, *, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    bootstrapped_means = rng.choice(data, size=(n_bootstrap, len(data)), replace=True).mean(axis=1)
    lower_bound = np.percentile(bootstrapped_means, (1 - ci) / 2 * 100)
    upper_bound = np.percentile(bootstrapped_means, (1 + ci) / 2 * 100)
    return lower_bound, upper_bound

def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    diff = np.mean(group1) - np.mean(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    n1, n2 = len(group1), len(group2)
    pooled_sd = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    return diff / pooled_sd if pooled_sd > 0 else 0.0

def report_statistical_summary(baseline_times: np.ndarray, ml_times: np.ndarray) -> str:
    wilcox_stat, wilcox_p = wilcoxon_test(baseline_times, ml_times)
    t_stat, t_p = paired_ttest(baseline_times, ml_times)
    d = cohens_d(baseline_times, ml_times)
    
    report = f"Statistical Summary:\n"
    report += f"Wilcoxon signed-rank test: W={wilcox_stat:.4f}, p={wilcox_p:.4e}\n"
    report += f"Paired t-test: t={t_stat:.4f}, p={t_p:.4e}\n"
    report += f"Cohen's d: {d:.4f}\n"
    return report
