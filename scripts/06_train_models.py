#!/usr/bin/env python3
"""Train machine learning models for compiler optimization pass selection.

This script trains four models (Majority Baseline, Decision Tree, Random Forest,
XGBoost) using Leave-One-Out Cross-Validation on the generated dataset, then
saves trained models and comparison metrics.

Usage:
    python scripts/06_train_models.py --dataset datasets/dataset.csv --seed 42
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.baseline_model import MajorityBaselineClassifier
from models.decision_tree import DecisionTreeWrapper
from models.random_forest import RandomForestWrapper
from models.xgboost_model import XGBoostWrapper
from feature_extraction.feature_definitions import FEATURE_NAMES
from models.model_utils import (
    run_loocv, compute_classification_metrics, generate_confusion_matrix,
    get_feature_importance, save_model
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Train ML models for optimization pass selection"
    )
    parser.add_argument("--dataset", default="datasets/dataset.csv",
                        help="Path to the combined dataset CSV")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--output-dir", default="results",
                        help="Directory for output files")
    parser.add_argument("--model-dir", default="models/saved",
                        help="Directory to save trained models")
    parser.add_argument("--plots-dir", default="plots")
    args = parser.parse_args()

    # Load dataset
    try:
        df = pd.read_csv(args.dataset)
        logger.info(f"Loaded dataset: {len(df)} programs, {len(df.columns)} columns")
    except FileNotFoundError:
        logger.error(f"Dataset not found: {args.dataset}")
        sys.exit(1)

    required = {'program', 'best_opt', *FEATURE_NAMES}
    missing = required.difference(df.columns)
    if missing:
        parser.error(f"Dataset is missing columns: {', '.join(sorted(missing))}")
    if len(df) < 2 or df['program'].isna().any() or df['program'].duplicated().any():
        parser.error("Expected one row per program and at least two programs.")
    feature_cols = list(FEATURE_NAMES)
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df['best_opt'].values
    labels = sorted(list(set(y)))

    logger.info(f"Features: {len(feature_cols)}")
    logger.info(f"Feature names: {feature_cols}")
    logger.info(f"Labels: {labels}")
    logger.info(f"Label distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

    # Define models
    models = {
        'Majority': MajorityBaselineClassifier(),
        'DecisionTree': DecisionTreeWrapper(random_state=args.seed),
        'RandomForest': RandomForestWrapper(random_state=args.seed),
        'XGBoost': XGBoostWrapper(random_state=args.seed),
    }

    # Setup output directories
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    results = []
    held_out = []

    for name, model in models.items():
        logger.info(f"\n{'='*50}")
        logger.info(f"Training {name}...")
        logger.info(f"{'='*50}")

        # Run Leave-One-Out Cross-Validation
        y_pred, y_true, acc = run_loocv(model, X, y)
        held_out.append(pd.DataFrame({
            'program': df['program'], 'model': name, 'best_opt': y_true,
            'predicted_opt': y_pred, 'prediction_source': 'LOOCV',
        }))

        # Compute full classification metrics
        metrics = compute_classification_metrics(y_true, y_pred, labels)
        
        # Extract per-model results
        result_row = {
            'Model': name,
            'Backend': type(getattr(model, 'model', model)).__name__,
            'Accuracy': round(acc, 4),
            'Macro_Precision': round(metrics.get('macro avg', {}).get('precision', 0), 4),
            'Macro_Recall': round(metrics.get('macro avg', {}).get('recall', 0), 4),
            'Macro_F1': round(metrics.get('macro avg', {}).get('f1-score', 0), 4),
            'Weighted_F1': round(metrics.get('weighted avg', {}).get('f1-score', 0), 4),
        }
        results.append(result_row)

        # Print classification report
        logger.info(f"\n{name} Results:")
        logger.info(f"  Accuracy:         {acc:.4f}")
        logger.info(f"  Macro Precision:  {result_row['Macro_Precision']:.4f}")
        logger.info(f"  Macro Recall:     {result_row['Macro_Recall']:.4f}")
        logger.info(f"  Macro F1:         {result_row['Macro_F1']:.4f}")
        logger.info(f"  Weighted F1:      {result_row['Weighted_F1']:.4f}")

        # Per-class breakdown
        for label in labels:
            if label in metrics:
                lm = metrics[label]
                logger.info(f"  {label}: P={lm['precision']:.3f} R={lm['recall']:.3f} F1={lm['f1-score']:.3f} Support={lm['support']}")

        # Generate and save confusion matrix
        cm, fig = generate_confusion_matrix(y_true, y_pred, labels)
        if fig is not None:
            try:
                import matplotlib.pyplot as plt
                fig.savefig(plots_dir / f"confusion_matrix_{name.lower()}.png", dpi=300,
                            bbox_inches='tight', facecolor='white')
                plt.close(fig)
                logger.info(f"  Confusion matrix saved to plots/confusion_matrix_{name.lower()}.png")
            except Exception as e:
                logger.warning(f"  Could not save confusion matrix plot: {e}")


        # Train on full dataset and save model
        model.fit(X, y)
        model.feature_names_ = tuple(feature_cols)
        model_path = f"{args.model_dir}/{name.lower()}_model.pkl"
        save_model(model, model_path)
        logger.info(f"  Model saved to {model_path}")

        # Feature importance (for tree-based models)
        if hasattr(model, 'get_feature_importances'):
            importances = get_feature_importance(model, feature_cols)
            imp_path = f"{args.output_dir}/{name.lower()}_feature_importance.csv"
            importances.to_csv(imp_path, index=False)
            
            # Print top 10 features
            top_features = importances.head(10)
            logger.info(f"\n  Top 10 features ({name}):")
            for _, row in top_features.iterrows():
                logger.info(f"    {row['feature']}: {row['importance']:.4f}")

        # Save detailed metrics
        metrics_path = f"{args.output_dir}/{name.lower()}_metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)

    # Save comparison table
    res_df = pd.DataFrame(results)
    res_df.to_csv(f"{args.output_dir}/model_comparison.csv", index=False)
    pd.concat(held_out, ignore_index=True).to_csv(
        Path(args.output_dir) / 'held_out_predictions.csv', index=False
    )

    logger.info(f"\n{'='*60}")
    logger.info("MODEL COMPARISON SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"\n{res_df.to_string(index=False)}")
    logger.info(f"\nResults saved to {args.output_dir}/model_comparison.csv")
    logger.info("Training complete!")


if __name__ == "__main__":
    main()
