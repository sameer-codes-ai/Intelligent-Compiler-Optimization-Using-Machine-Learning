#!/usr/bin/env python3
"""Generate publication-quality visualization plots for the research paper.

Produces 7 figures:
1. Feature importance bar chart (top 15)
2. Confusion matrix heatmap (best model)
3. Performance comparison bar chart (O0/O1/O2/O3/ML)
4. Per-program runtime heatmap
5. Ablation study bar chart
6. Runtime distribution box plot
7. Label distribution pie chart

Usage:
    python scripts/09_generate_plots.py --dataset datasets/dataset.csv
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
import json

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Consistent color scheme
COLORS = {
    'O0': '#9e9e9e',    # gray
    '-O0': '#9e9e9e',
    'O1': '#2196f3',    # blue
    '-O1': '#2196f3',
    'O2': '#4caf50',    # green
    '-O2': '#4caf50',
    'O3': '#ff9800',    # orange
    '-O3': '#ff9800',
    'ML': '#f44336',    # red
    'ML-Selected': '#f44336',
    'Oracle': '#9c27b0', # purple
}

# Academic plot style
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
})


def plot_feature_importance(importance_path: str, outdir: str) -> None:
    """Figure 1: Top 15 feature importances (horizontal bar chart)."""
    try:
        fi = pd.read_csv(importance_path)
        top = fi.head(15).sort_values('importance', ascending=True)

        fig, ax = plt.subplots(figsize=(10, 7))
        bars = ax.barh(top['feature'], top['importance'], color='steelblue', edgecolor='white')
        ax.set_xlabel('Feature Importance')
        ax.set_title('Top 15 Most Important Features (Random Forest)')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Add value labels
        for bar, val in zip(bars, top['importance']):
            ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                    f'{val:.3f}', va='center', fontsize=9)

        plt.tight_layout()
        plt.savefig(f"{outdir}/fig1_feature_importance.png")
        plt.close()
        logger.info("  Generated: fig1_feature_importance.png")
    except FileNotFoundError:
        logger.warning("  Skipped: feature importance file not found")


def plot_confusion_matrix(model_name: str, outdir: str) -> None:
    """Figure 2: Confusion matrix heatmap for best model."""
    # This is generated during training (06_train_models.py)
    # Check if it already exists
    path = Path(outdir) / f"confusion_matrix_{model_name.lower()}.png"
    if Path(path).exists():
        logger.info(f"  Confusion matrix already exists: {path}")
    else:
        logger.warning(f"  Confusion matrix not found: {path} (run 06_train_models.py first)")


def plot_performance_comparison(predictions_path: str, outdir: str) -> None:
    """Figure 3: Mean runtime comparison across approaches."""
    try:
        df = pd.read_csv(predictions_path)
    except FileNotFoundError:
        logger.warning("  Skipped: predictions file not found")
        return

    means = []
    labels = []
    colors = []

    for opt in ['O0', 'O1', 'O2', 'O3']:
        col = f"{opt}_median_time"
        if col in df.columns:
            means.append(df[col].mean())
            labels.append(opt)
            colors.append(COLORS.get(opt, 'gray'))

    if 'ml_selected_time' in df.columns:
        means.append(df['ml_selected_time'].mean())
        labels.append('ML')
        colors.append(COLORS['ML'])

    if 'oracle_time' in df.columns:
        means.append(df['oracle_time'].mean())
        labels.append('Oracle')
        colors.append(COLORS['Oracle'])

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, means, color=colors, edgecolor='white', width=0.6)
    ax.set_ylabel('Mean Runtime (seconds)')
    ax.set_title('Performance Comparison: Fixed Optimization vs ML-Selected')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Value labels on bars
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f'{val:.4f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{outdir}/fig3_performance_comparison.png")
    plt.close()
    logger.info("  Generated: fig3_performance_comparison.png")


def plot_per_program_heatmap(predictions_path: str, outdir: str) -> None:
    """Figure 4: Per-program runtime heatmap showing all opt levels + ML choice."""
    try:
        df = pd.read_csv(predictions_path)
    except FileNotFoundError:
        logger.warning("  Skipped: predictions file not found")
        return

    time_cols = []
    col_labels = []
    for opt in ['O0', 'O1', 'O2', 'O3']:
        col = f"{opt}_median_time"
        if col in df.columns:
            time_cols.append(col)
            col_labels.append(opt)

    if 'ml_selected_time' in df.columns:
        time_cols.append('ml_selected_time')
        col_labels.append('ML (held out)')
    if not time_cols or 'program' not in df.columns:
        logger.warning("  Skipped: required columns not found")
        return

    # Normalize runtimes per program (relative to O0)
    data = df[['program'] + time_cols].set_index('program')
    data.columns = col_labels

    # Normalize: divide each row by its O0 value
    if 'O0' in data.columns:
        normalized = data.div(data['O0'], axis=0)
    else:
        normalized = data

    fig, ax = plt.subplots(figsize=(8, max(6, len(data) * 0.35)))
    sns.heatmap(normalized, annot=True, fmt='.2f', cmap='RdYlGn_r',
                linewidths=0.5, ax=ax, cbar_kws={'label': 'Normalized Runtime'})
    ax.set_title('Per-Program Normalized Runtime (1.0 = O0)')
    ax.set_ylabel('Benchmark Program')
    ax.set_xlabel('Optimization Level')

    plt.tight_layout()
    plt.savefig(f"{outdir}/fig4_per_program_heatmap.png")
    plt.close()
    logger.info("  Generated: fig4_per_program_heatmap.png")


def plot_ablation(ablation_path: str, outdir: str) -> None:
    """Figure 5: Ablation study grouped bar chart."""
    try:
        abl = pd.read_csv(ablation_path)
    except FileNotFoundError:
        logger.warning("  Skipped: ablation results not found")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(abl))
    bars = ax.bar(x, abl['Accuracy'], color='steelblue', edgecolor='white', width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(abl['Feature_Subset'], rotation=45, ha='right')
    ax.set_ylabel('LOOCV Accuracy')
    ax.set_title('Ablation Study: Feature Subset Impact on Model Accuracy')
    ax.set_ylim(0, 1.0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for bar, val in zip(bars, abl['Accuracy']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{outdir}/fig5_ablation_study.png")
    plt.close()
    logger.info("  Generated: fig5_ablation_study.png")


def plot_runtime_boxplot(predictions_path: str, outdir: str) -> None:
    """Figure 6: Box plot of runtime distributions per approach."""
    try:
        df = pd.read_csv(predictions_path)
    except FileNotFoundError:
        logger.warning("  Skipped: predictions file not found")
        return

    plot_data = []
    for opt in ['O0', 'O1', 'O2', 'O3']:
        col = f"{opt}_median_time"
        if col in df.columns:
            temp = pd.DataFrame({'Runtime (s)': df[col], 'Method': opt})
            plot_data.append(temp)

    if 'ml_selected_time' in df.columns:
        temp = pd.DataFrame({'Runtime (s)': df['ml_selected_time'], 'Method': 'ML'})
        plot_data.append(temp)

    if not plot_data:
        return

    combined = pd.concat(plot_data, ignore_index=True)
    palette = {k: COLORS.get(k, 'gray') for k in combined['Method'].unique()}

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=combined, x='Method', y='Runtime (s)', hue='Method',
                palette=palette, legend=False, ax=ax)
    ax.set_title('Runtime Distribution by Optimization Approach')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(f"{outdir}/fig6_runtime_boxplot.png")
    plt.close()
    logger.info("  Generated: fig6_runtime_boxplot.png")


def plot_label_distribution(dataset_path: str, outdir: str) -> None:
    """Figure 7: Pie chart of best optimization level distribution."""
    try:
        df = pd.read_csv(dataset_path)
    except FileNotFoundError:
        logger.warning("  Skipped: dataset not found")
        return

    if 'best_opt' not in df.columns:
        return

    counts = df['best_opt'].value_counts()
    colors = [COLORS.get(label.replace('-', ''), 'gray') for label in counts.index]

    fig, ax = plt.subplots(figsize=(8, 8))
    wedges, texts, autotexts = ax.pie(
        counts, labels=counts.index, autopct='%1.1f%%',
        colors=colors, startangle=90, textprops={'fontsize': 12}
    )
    for autotext in autotexts:
        autotext.set_fontsize(11)
    ax.set_title('Distribution of Best Optimization Levels Across Benchmarks')

    plt.tight_layout()
    plt.savefig(f"{outdir}/fig7_label_distribution.png")
    plt.close()
    logger.info("  Generated: fig7_label_distribution.png")


def main():
    parser = argparse.ArgumentParser(description="Generate research paper plots")
    parser.add_argument("--dataset", default="datasets/dataset.csv")
    parser.add_argument("--predictions", default="results/ml_predictions.csv")
    parser.add_argument("--importance", default="results/randomforest_feature_importance.csv")
    parser.add_argument("--ablation", default="results/ablation_results.csv")
    parser.add_argument("--outdir", default="plots")
    args = parser.parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    logger.info("Generating publication-quality plots...")
    logger.info(f"Output directory: {args.outdir}/")

    plot_feature_importance(args.importance, args.outdir)
    plot_confusion_matrix("randomforest", args.outdir)
    plot_performance_comparison(args.predictions, args.outdir)
    plot_per_program_heatmap(args.predictions, args.outdir)
    plot_ablation(args.ablation, args.outdir)
    plot_runtime_boxplot(args.predictions, args.outdir)
    plot_label_distribution(args.dataset, args.outdir)

    logger.info("\nAll plots generated successfully!")


if __name__ == "__main__":
    main()
