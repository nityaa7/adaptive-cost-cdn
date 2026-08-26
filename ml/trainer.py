import os
import random
import time
import numpy as np
from ml.dataset import DatasetCollector, FEATURE_NAMES, REGION_MAP, CATEGORY_MAP
from ml.model import DemandPredictorModel

MODEL_PATH = os.path.join(os.path.dirname(__file__), "trained_model.pkl")

class MLTrainer:
    def __init__(self):
        self.collector = DatasetCollector()
        self.model = DemandPredictorModel.load(MODEL_PATH)

    def train_model(self) -> dict:
        """Trains the ML model on collected telemetry (or generates synthetic training base if initial)."""
        if len(self.collector.records) < 10:
            self._generate_bootstrap_telemetry(num_samples=100)

        X, y = self.collector.get_training_matrices()
        metrics = self.model.fit(X, y)
        if metrics.get("status") == "success":
            self.model.save(MODEL_PATH)
        return metrics

    def _generate_bootstrap_telemetry(self, num_samples: int = 100):
        """Generates realistic synthetic request patterns to bootstrap ML model training."""
        regions = list(REGION_MAP.keys())
        categories = list(CATEGORY_MAP.keys())

        for i in range(num_samples):
            reg = random.choice(regions)
            cat = random.choice(categories)
            cid = f"content_{random.randint(1, 6)}"
            size_mb = random.choice([4.5, 18.0, 65.0, 85.0, 120.0])
            
            recent_reg = random.uniform(1.0, 20.0)
            recent_global = random.uniform(1.0, 50.0)
            
            # True ground demand score with non-linear relationships
            target_score = (recent_global * 0.4) + (recent_reg * 0.3) + (100.0 / size_mb * 0.1) + random.gauss(0, 0.5)
            target_score = max(0.0, target_score)

            self.collector.add_event(
                region=reg,
                content_id=cid,
                content_size_mb=size_mb,
                category=cat,
                recent_region_demand=recent_reg,
                recent_content_demand=recent_global,
                target_score=target_score
            )
