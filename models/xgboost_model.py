"""XGBoost model wrapper."""
import pandas as pd
from xgboost import XGBClassifier
from typing import List, Any
from sklearn.preprocessing import LabelEncoder

class XGBoostWrapper:
    def __init__(self, n_estimators: int = 100, max_depth: int = 6, learning_rate: float = 0.1, random_state: int = 42):
        self.model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            use_label_encoder=False,
            eval_metric='mlogloss'
        )
        self.le = LabelEncoder()

    def fit(self, X, y):
        y_encoded = self.le.fit_transform(y)
        self.model.fit(X, y_encoded)
        return self

    def predict(self, X):
        y_pred = self.model.predict(X)
        return self.le.inverse_transform(y_pred)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def get_feature_importances(self, feature_names: List[str]) -> pd.DataFrame:
        importances = self.model.feature_importances_
        return pd.DataFrame({'feature': feature_names, 'importance': importances}).sort_values(by='importance', ascending=False)
