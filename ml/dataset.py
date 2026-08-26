import time
import math
import numpy as np
from typing import List, Dict, Tuple
from pydantic import BaseModel

REGION_MAP = {"mumbai": 0, "delhi": 1, "bangalore": 2, "chennai": 3, "kolkata": 4}
CATEGORY_MAP = {"video": 0, "image": 1, "static": 2, "binary": 3}

FEATURE_NAMES = [
    "region_idx",
    "sin_hour",
    "cos_hour",
    "sin_day",
    "cos_day",
    "content_size_mb",
    "category_idx",
    "recent_region_demand",
    "recent_content_demand"
]

class MLFeatureRecord(BaseModel):
    region: str
    content_id: str
    content_size_mb: float
    category: str
    timestamp: float
    recent_region_demand: float
    recent_content_demand: float
    target_demand_score: float

class DatasetCollector:
    """Collects traffic telemetry and transforms logs into ML training matrices (X, y) with Cyclical Features."""
    def __init__(self):
        self.records: List[MLFeatureRecord] = []

    def add_event(
        self,
        region: str,
        content_id: str,
        content_size_mb: float,
        category: str,
        recent_region_demand: float,
        recent_content_demand: float,
        target_score: float = 1.0
    ):
        record = MLFeatureRecord(
            region=region,
            content_id=content_id,
            content_size_mb=content_size_mb,
            category=category,
            timestamp=time.time(),
            recent_region_demand=recent_region_demand,
            recent_content_demand=recent_content_demand,
            target_demand_score=target_score
        )
        self.records.append(record)

    def extract_feature_vector(self, record: MLFeatureRecord) -> List[float]:
        struct_time = time.localtime(record.timestamp)
        hr = struct_time.tm_hour
        wday = struct_time.tm_wday

        # Cyclical trigonometric features for time of day & day of week
        sin_hr = math.sin(2.0 * math.pi * hr / 24.0)
        cos_hr = math.cos(2.0 * math.pi * hr / 24.0)
        sin_day = math.sin(2.0 * math.pi * wday / 7.0)
        cos_day = math.cos(2.0 * math.pi * wday / 7.0)

        return [
            float(REGION_MAP.get(record.region, 0)),
            round(sin_hr, 4),
            round(cos_hr, 4),
            round(sin_day, 4),
            round(cos_day, 4),
            float(record.content_size_mb),
            float(CATEGORY_MAP.get(record.category, 0)),
            float(record.recent_region_demand),
            float(record.recent_content_demand)
        ]

    def get_training_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.records:
            return np.empty((0, len(FEATURE_NAMES))), np.empty((0,))
        
        X = np.array([self.extract_feature_vector(r) for r in self.records])
        y = np.array([r.target_demand_score for r in self.records])
        return X, y
