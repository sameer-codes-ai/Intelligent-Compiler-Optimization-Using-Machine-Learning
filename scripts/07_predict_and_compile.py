#!/usr/bin/env python3
"""Prediction pipeline."""
import argparse
import pandas as pd
from pathlib import Path
import logging
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.model_utils import load_model

logging.basicConfig(level=logging.INFO)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="datasets/dataset.csv")
    parser.add_argument("--model", default="models/saved/randomforest_model.pkl")
    parser.add_argument("--output", default="results/ml_predictions.csv")
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.dataset)
        model = load_model(args.model)
    except FileNotFoundError as e:
        logging.error(e)
        return

    feature_cols = [c for c in df.columns if not c.endswith('_time') and not c.endswith('_size') and c not in ['program', 'best_opt']]
    X = df[feature_cols].values
    
    predictions = model.predict(X)
    df['predicted_opt'] = predictions
    df['correct'] = df['predicted_opt'] == df['best_opt']
    
    # Calculate times
    def get_time(row, opt):
        col = f"{opt}_median_time"
        return row[col] if col in row else None
        
    df['ml_selected_time'] = df.apply(lambda r: get_time(r, r['predicted_opt']), axis=1)
    df['oracle_time'] = df.apply(lambda r: get_time(r, r['best_opt']), axis=1)

    out_cols = ['program', 'predicted_opt', 'best_opt', 'correct', 
                'O0_median_time', 'O1_median_time', 'O2_median_time', 'O3_median_time', 
                'ml_selected_time', 'oracle_time']
    # Select available columns
    out_cols = [c for c in out_cols if c in df.columns]
    
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df[out_cols].to_csv(args.output, index=False)
    
    accuracy = df['correct'].mean()
    logging.info(f"Predictions saved. Model accuracy on full set: {accuracy:.4f}")

if __name__ == "__main__":
    main()
