#!/usr/bin/env python3
"""Extract ML features from LLVM IR files."""
import os
import sys
import argparse
import logging
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from feature_extraction.feature_extractor import FeatureExtractor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Extract ML features from LLVM IR files.")
    parser.add_argument("--ir-dir", type=str, default="datasets/raw/ir", help="Directory containing .ll files")
    parser.add_argument("--output", type=str, default="datasets/features.csv", help="Output CSV file path")
    args = parser.parse_args()

    ir_dir = Path(args.ir_dir)
    output_path = Path(args.output)
    
    if not ir_dir.exists() or not ir_dir.is_dir():
        logger.error(f"Input directory does not exist or is not a directory: {ir_dir}")
        sys.exit(1)
        
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    extractor = FeatureExtractor()
    logger.info(f"Starting feature extraction from {ir_dir}")
    df = extractor.extract_from_directory(str(ir_dir))
    
    if df.empty:
        logger.error("No features extracted. Exiting.")
        sys.exit(1)
        
    df.to_csv(output_path, index=False)
    logger.info(f"Successfully extracted features for {len(df)} files.")
    logger.info(f"Features saved to {output_path}")
    
    # Print summary stats
    print("\nFeature Summary Statistics:")
    numeric_cols = df.select_dtypes(include=['number']).columns
    print(df[numeric_cols].describe().T[['mean', 'min', 'max', 'std']])

if __name__ == "__main__":
    main()
