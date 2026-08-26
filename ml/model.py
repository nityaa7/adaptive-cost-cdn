import os
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from ml.dataset import FEATURE_NAMES

class DemandPredictorModel:
    """High-Efficiency Gradient Boosting Demand Predictor for CDN prefetching."""
    def __init__(self, max_iter: int = 100):
        self.model = HistGradientBoostingRegressor(max_iter=max_iter, random_state=42)
        self.rf_fallback = RandomForestRegressor(n_estimators=30, max_depth=6, random_state=42)
        self.is_trained = False
        self.feature_names = FEATURE_NAMES
        self.feature_importances_: dict = {name: 0.11 for name in FEATURE_NAMES}
        self.training_r2_score: float = 0.0
        self.training_mae: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> dict:
        if len(X) < 5:
            return {"status": "error", "message": "Not enough training records. Generate more traffic requests."}

        if not hasattr(self, 'rf_fallback'):
            self.rf_fallback = RandomForestRegressor(n_estimators=30, max_depth=6, random_state=42)

        self.model.fit(X, y)
        self.rf_fallback.fit(X, y)
        self.is_trained = True
        
        preds = self.model.predict(X)
        self.training_mae = round(float(np.mean(np.abs(preds - y))), 4)
        self.training_r2_score = round(float(self.model.score(X, y)), 4)

        # Extract feature importances via Random Forest auxiliary estimator
        importances = self.rf_fallback.feature_importances_
        self.feature_importances_ = {
            name: round(float(imp), 4)
            for name, imp in zip(self.feature_names, importances)
        }

        return {
            "status": "success",
            "samples_trained": len(X),
            "mae": self.training_mae,
            "r2_score": self.training_r2_score,
            "feature_importances": self.feature_importances_
        }

    def predict(self, feature_vector: list) -> float:
        if not self.is_trained:
            return feature_vector[-1] * 0.5 + feature_vector[-2] * 0.5
        X = np.array([feature_vector])
        return float(self.model.predict(X)[0])

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str) -> "DemandPredictorModel":
        if os.path.exists(filepath):
            try:
                return joblib.load(filepath)
            except Exception:
                pass
        return cls()
