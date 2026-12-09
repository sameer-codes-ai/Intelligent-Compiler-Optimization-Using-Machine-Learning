"""Shared ML utilities."""
import numpy as np
import pandas as pd
import pickle
from typing import Tuple, Dict, Any, List, Optional
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

def run_loocv(model: Any, X: np.ndarray, y: np.ndarray, *, top_k: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, float]:
    loo = LeaveOneOut()
    y_true, y_pred = [], []
    for train_index, test_index in loo.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        model.fit(X_train, y_train)
        if top_k is not None:
            # Rank on the training fold so the held-out program cannot influence selection.
            ranking = get_feature_importance(model, list(range(X.shape[1])))
            selected = ranking['feature'].head(top_k).to_numpy()
            X_test = X_test[:, selected]
            model.fit(X_train[:, selected], y_train)
        pred = model.predict(X_test)
        y_true.append(y_test[0])
        y_pred.append(pred[0])
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    acc = accuracy_score(y_true, y_pred)
    return y_pred, y_true, acc

def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]) -> Dict[str, Any]:
    return classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)

def generate_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]) -> Tuple[np.ndarray, Optional[Any]]:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title('Confusion Matrix')
        return cm, fig
    except ImportError:
        return cm, None

def get_feature_importance(model: Any, feature_names: List[str]) -> pd.DataFrame:
    if hasattr(model, 'get_feature_importances'):
        return model.get_feature_importances(feature_names)
    elif hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        return pd.DataFrame({'feature': feature_names, 'importance': importances}).sort_values(by='importance', ascending=False)
    elif hasattr(model, 'model') and hasattr(model.model, 'feature_importances_'):
        importances = model.model.feature_importances_
        return pd.DataFrame({'feature': feature_names, 'importance': importances}).sort_values(by='importance', ascending=False)
    else:
        return pd.DataFrame({'feature': feature_names, 'importance': [0.0]*len(feature_names)})

def scale_features(X_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler

def save_model(model: Any, path: str) -> None:
    with open(path, 'wb') as f:
        pickle.dump(model, f)

def load_model(path: str) -> Any:
    with open(path, 'rb') as f:
        return pickle.load(f)
