import time
from typing import Dict, List, Tuple, Optional
from pydantic import BaseModel
from cdn.models import Content, EdgeServer, OriginServer, ClientRequest

class PrefetchLog(BaseModel):
    timestamp: float
    content_id: str
    content_name: str
    target_edge_id: str
    target_edge_name: str
    popularity_score: float
    reason: str
    cost_usd: float

class SelfLearningEngine:
    """
    Self-Learning CDN Engine:
    - Tracks content popularity using Exponential Moving Average (EMA).
    - Learns regional request trends.
    - Proactively prefetches trending/popular content to strategic Edge servers before cache misses occur.
    """
    def __init__(self, origin: OriginServer, edges: Dict[str, EdgeServer], alpha: float = 0.2, prefetch_threshold: float = 0.4):
        self.origin = origin
        self.edges = edges
        self.alpha = alpha  # EMA smoothing factor
        self.prefetch_threshold = prefetch_threshold
        
        # Content popularity scores: content_id -> EMA popularity score
        self.popularity_scores: Dict[str, float] = {}
        # Regional demand counts: (content_id, region_id) -> request_count
        self.regional_demand: Dict[Tuple[str, str], int] = {}
        # Log of prefetch actions
        self.prefetch_history: List[PrefetchLog] = []

    def record_request(self, request: ClientRequest) -> None:
        """Updates popularity score via EMA and updates regional demand map."""
        cid = request.content_id
        region = request.user_region
        
        # Update EMA popularity score
        old_score = self.popularity_scores.get(cid, 0.0)
        new_score = (self.alpha * 1.0) + ((1.0 - self.alpha) * old_score)
        self.popularity_scores[cid] = round(new_score, 4)

        # Decay other contents slightly to simulate aging popularity
        for other_cid in list(self.popularity_scores.keys()):
            if other_cid != cid:
                self.popularity_scores[other_cid] = round((1.0 - (self.alpha * 0.1)) * self.popularity_scores[other_cid], 4)

        # Update regional demand
        key = (cid, region)
        self.regional_demand[key] = self.regional_demand.get(key, 0) + 1

    def run_prefetch_pass(self) -> List[PrefetchLog]:
        """
        Scans popularity scores and regional demand.
        Prefetches popular content to edges where it is missing and demand is high.
        """
        logs = []
        now = time.time()

        for cid, pop_score in self.popularity_scores.items():
            if pop_score < self.prefetch_threshold:
                continue

            content = self.origin.storage.get(cid)
            if not content:
                continue

            # Find regions with high demand for this content
            target_regions = [
                reg for (item_id, reg), count in self.regional_demand.items()
                if item_id == cid and count >= 2
            ]

            # Find edges covering these regions that lack the content
            for edge in self.edges.values():
                # Check if this edge serves any target high-demand region
                serves_region = any(edge.latencies.get(reg, 999.0) < 60.0 for reg in target_regions) or not target_regions
                
                if serves_region and not edge.has_content(cid):
                    # Space check / Prefetch execution
                    evicted = edge.store_cache(content)
                    
                    # Calculate cost of prefetching from origin to edge
                    prefetch_cost = (content.size_mb / 1024.0) * self.origin.egress_cost_per_gb
                    
                    reason_msg = f"Popularity score ({pop_score:.2f}) > threshold ({self.prefetch_threshold:.2f})."
                    if evicted:
                        reason_msg += f" Evicted {len(evicted)} older items."

                    log_entry = PrefetchLog(
                        timestamp=now,
                        content_id=cid,
                        content_name=content.name,
                        target_edge_id=edge.id,
                        target_edge_name=edge.name,
                        popularity_score=pop_score,
                        reason=reason_msg,
                        cost_usd=round(prefetch_cost, 6)
                    )
                    self.prefetch_history.append(log_entry)
                    logs.append(log_entry)

        return logs

    def get_popular_content(self, limit: int = 5) -> List[Dict]:
        """Returns top N popular contents with scores."""
        sorted_items = sorted(self.popularity_scores.items(), key=lambda x: x[1], reverse=True)[:limit]
        result = []
        for cid, score in sorted_items:
            content = self.origin.storage.get(cid)
            name = content.name if content else cid
            result.append({"content_id": cid, "name": name, "popularity_score": score})
        return result
