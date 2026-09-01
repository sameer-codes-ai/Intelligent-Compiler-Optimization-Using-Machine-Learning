"""Decision Tree model wrapper."""
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from typing import List, Tuple, Any

class DecisionTreeWrapper:
    def __init__(self, max_depth: int = 5, min_samples_split: int = 2, random_state: int = 42):
        self.model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def get_feature_importances(self, feature_names: List[str]) -> pd.DataFrame:
        importances = self.model.feature_importances_
        return pd.DataFrame({'feature': feature_names, 'importance': importances}).sort_values(by='importance', ascending=False)

    def export_tree(self, feature_names: List[str]) -> str:
        return export_text(self.model, feature_names=list(feature_names))
