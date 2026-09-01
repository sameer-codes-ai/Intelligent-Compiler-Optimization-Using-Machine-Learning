"""Random Forest model wrapper."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from typing import List, Any

class RandomForestWrapper:
    def __init__(self, n_estimators: int = 100, max_depth: int = 10, random_state: int = 42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            oob_score=True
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

    def get_oob_score(self) -> float:
        return self.model.oob_score_
