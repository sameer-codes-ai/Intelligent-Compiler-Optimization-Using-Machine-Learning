import os
import glob
import logging
import pandas as pd
from typing import List, Dict, Union
from .ir_parser import IRParser

logger = logging.getLogger(__name__)

class FeatureExtractor:
    def __init__(self):
        self.parser = IRParser()
        
    def _compute_derived_features(self, raw_counts: Dict[str, float]) -> Dict[str, float]:
        features = dict(raw_counts)
        num_inst = max(features["num_instructions"], 1)
        num_func = max(features["num_functions"], 1)
        num_bb = max(features["num_basic_blocks"], 1)
        
        features["avg_bb_size"] = features["num_instructions"] / num_bb
        features["branch_density"] = features["num_branches"] / num_inst
        features["memory_density"] = (features["num_load"] + features["num_store"]) / num_inst
        features["arith_density"] = (features["num_int_arith"] + features["num_float_arith"]) / num_inst
        features["avg_args_per_func"] = features["total_args"] / num_func
        features["inst_per_func"] = features["num_instructions"] / num_func
        
        del features["total_args"]
        return features
        
    def extract_from_file(self, filepath: str) -> Dict[str, float]:
        raw_counts = self.parser.parse_file(filepath)
        features = self._compute_derived_features(raw_counts)
        return features

    def extract_from_directory(self, dirpath: str) -> pd.DataFrame:
        logger.info(f"Extracting features from directory: {dirpath}")
        ll_files = glob.glob(os.path.join(dirpath, "**/*.ll"), recursive=True)
        
        if not ll_files:
            logger.warning(f"No .ll files found in {dirpath}")
            return pd.DataFrame()
            
        data = []
        for f in ll_files:
            try:
                features = self.extract_from_file(f)
                features["filename"] = os.path.basename(f)
                features["filepath"] = f
                data.append(features)
            except Exception as e:
                logger.error(f"Failed to extract features from {f}: {e}")
                
        df = pd.DataFrame(data)
        return df
