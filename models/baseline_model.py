"""Majority-class baseline classifier."""
import numpy as np
from typing import Any

class MajorityBaselineClassifier:
    """Always predicts the most frequent class in the training data."""
    def __init__(self):
        self.majority_class_ = None
        self.classes_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MajorityBaselineClassifier":
        classes, counts = np.unique(y, return_counts=True)
        self.majority_class_ = classes[np.argmax(counts)]
        self.classes_ = classes
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.majority_class_ is None:
            raise ValueError("Model not fitted yet.")
        return np.full(X.shape[0], self.majority_class_)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.majority_class_ is None:
            raise ValueError("Model not fitted yet.")
        n_samples = X.shape[0]
        probas = np.zeros((n_samples, len(self.classes_)))
        majority_idx = np.where(self.classes_ == self.majority_class_)[0][0]
        probas[:, majority_idx] = 1.0
        return probas
