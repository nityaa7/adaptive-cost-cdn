import time
from typing import Dict, List, Optional
from pydantic import BaseModel, Field

class Content(BaseModel):
    id: str
    name: str
    size_mb: float
    category: str = "video"  # "video", "image", "document", "api"
    popularity_score: float = 0.0

class UserRegion(BaseModel):
    id: str
    name: str
    lat: float
    lng: float

class CacheEntry(BaseModel):
    content_id: str
    cached_at: float
    last_accessed: float
    access_count: int = 1
    size_mb: float

class EdgeServer(BaseModel):
    id: str
    name: str
    location: str  # Region ID
    lat: float
    lng: float
    capacity_mb: float = 1000.0  # Max Cache Storage in MB
    bandwidth_cost_per_gb: float  # USD per GB transferred to user
    current_load: float = 0.0  # 0.0 to 1.0 load factor
    max_bandwidth_mbps: float = 1000.0
    active_connections: int = 0
    # Map of user_region_id -> base round-trip latency in ms
    latencies: Dict[str, float] = Field(default_factory=dict)
    # Cached items: content_id -> CacheEntry
    cache: Dict[str, CacheEntry] = Field(default_factory=dict)
    
    @property
    def used_capacity_mb(self) -> float:
        return sum(entry.size_mb for entry in self.cache.values())

    @property
    def free_capacity_mb(self) -> float:
        return max(0.0, self.capacity_mb - self.used_capacity_mb)

    def has_content(self, content_id: str) -> bool:
        return content_id in self.cache

    def touch_cache(self, content_id: str) -> None:
        if content_id in self.cache:
            entry = self.cache[content_id]
            entry.last_accessed = time.time()
            entry.access_count += 1

    def store_cache(self, content: Content) -> List[str]:
        """Store content in cache. Evicts LRU/Low-popularity items if necessary."""
        evicted = []
        now = time.time()
        
        # If item already exists, just update timestamp
        if content.id in self.cache:
            self.touch_cache(content.id)
            return evicted

        # Evict until space is available
        while self.free_capacity_mb < content.size_mb and self.cache:
            # Score cache entries for eviction: lowest access_count & oldest last_accessed
            lru_id = min(
                self.cache.keys(),
                key=lambda cid: (self.cache[cid].access_count, self.cache[cid].last_accessed)
            )
            del self.cache[lru_id]
            evicted.append(lru_id)

        # Store entry if space permits
        if self.free_capacity_mb >= content.size_mb:
            self.cache[content.id] = CacheEntry(
                content_id=content.id,
                cached_at=now,
                last_accessed=now,
                access_count=1,
                size_mb=content.size_mb
            )
        return evicted

class OriginServer(BaseModel):
    id: str = "origin_mumbai"
    name: str = "Central Origin Server (Mumbai Hub)"
    location: str = "mumbai"
    egress_cost_per_gb: float = 0.08  # USD per GB origin egress to edge
    origin_fetch_latency_ms: Dict[str, float] = Field(default_factory=dict)
    storage: Dict[str, Content] = Field(default_factory=dict)

class ClientRequest(BaseModel):
    request_id: str
    user_region: str
    content_id: str
    timestamp: float = Field(default_factory=time.time)
    cost_sensitivity: float = 0.5  # 0.0 = pure speed preference, 1.0 = pure cost preference

class ScoreBreakdown(BaseModel):
    latency_score: float
    load_score: float
    cost_score: float
    cache_score: float
    final_score: float

class RoutingDecision(BaseModel):
    request_id: str
    selected_edge_id: str
    selected_edge_name: str
    cache_hit: bool
    total_latency_ms: float
    transfer_cost_usd: float
    origin_cost_usd: float
    total_cost_usd: float
    score_breakdown: ScoreBreakdown
    strategy_used: str  # "adaptive", "nearest", "cheapest"
