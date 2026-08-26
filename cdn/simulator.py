import random
import time
from typing import Dict, List, Tuple
from cdn.models import (
    OriginServer, EdgeServer, UserRegion, Content, ClientRequest, RoutingDecision
)
from cdn.router import AdaptiveRouter
from cdn.learning import SelfLearningEngine

def setup_default_network() -> Tuple[OriginServer, List[EdgeServer], List[UserRegion], List[Content]]:
    """Initializes standard network topology with Origin, Edges, User Regions, and Content."""
    
    # 1. User Regions
    regions = [
        UserRegion(id="mumbai", name="Mumbai (West)", lat=19.0760, lng=72.8777),
        UserRegion(id="delhi", name="Delhi NCR (North)", lat=28.7041, lng=77.1025),
        UserRegion(id="bangalore", name="Bangalore (South)", lat=12.9716, lng=77.5946),
        UserRegion(id="chennai", name="Chennai (South-East)", lat=13.0827, lng=80.2707),
        UserRegion(id="kolkata", name="Kolkata (East)", lat=22.5726, lng=88.3639),
    ]

    # 2. Content Catalog
    catalog = [
        Content(id="movie_hd", name="movie_hd.mp4", size_mb=65.0, category="video"),
        Content(id="breaking_news_4k", name="breaking_news_4k.mp4", size_mb=120.0, category="video"),
        Content(id="viral_reel", name="viral_reel.mp4", size_mb=18.0, category="video"),
        Content(id="app_update_v2", name="app_update_v2.bin", size_mb=85.0, category="binary"),
        Content(id="hero_banner", name="hero_banner.jpg", size_mb=4.5, category="image"),
        Content(id="web_bundle", name="web_bundle.js", size_mb=2.2, category="static"),
    ]

    # 3. Origin Server (Mumbai)
    origin = OriginServer(
        id="origin_mumbai",
        name="Central Origin Server (Mumbai Hub)",
        location="mumbai",
        egress_cost_per_gb=0.08,
        origin_fetch_latency_ms={
            "mumbai": 10.0,
            "delhi": 35.0,
            "bangalore": 25.0
        },
        storage={c.id: c for c in catalog}
    )

    # 4. Edge Servers
    edges = [
        EdgeServer(
            id="edge_mumbai",
            name="Mumbai Edge Node",
            location="mumbai",
            lat=19.0760,
            lng=72.8777,
            capacity_mb=300.0,  # 300 MB cache capacity
            bandwidth_cost_per_gb=0.02,  # Low cost node ($0.02/GB)
            latencies={"mumbai": 6.0, "delhi": 32.0, "bangalore": 22.0, "chennai": 28.0, "kolkata": 42.0}
        ),
        EdgeServer(
            id="edge_delhi",
            name="Delhi Edge Node",
            location="delhi",
            lat=28.7041,
            lng=77.1025,
            capacity_mb=300.0,
            bandwidth_cost_per_gb=0.05,  # Higher cost node ($0.05/GB)
            latencies={"mumbai": 32.0, "delhi": 8.0, "bangalore": 48.0, "chennai": 52.0, "kolkata": 28.0}
        ),
        EdgeServer(
            id="edge_bangalore",
            name="Bangalore Edge Node",
            location="bangalore",
            lat=12.9716,
            lng=77.5946,
            capacity_mb=300.0,
            bandwidth_cost_per_gb=0.03,  # Medium cost node ($0.03/GB)
            latencies={"mumbai": 22.0, "delhi": 48.0, "bangalore": 7.0, "chennai": 16.0, "kolkata": 58.0}
        ),
    ]

    # Pre-seed origin/edge cache state for demo (e.g. Mumbai has web_bundle and hero_banner cached)
    edges[0].store_cache(catalog[4]) # hero_banner
    edges[0].store_cache(catalog[5]) # web_bundle

    return origin, edges, regions, catalog

class CDNSimulator:
    """
    Simulation orchestrator: runs request streams and performs benchmarks
    comparing AdaptiveCost vs Nearest-Edge vs Cost-Minimizing strategies.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.origin, self.edges, self.regions, self.catalog = setup_default_network()
        self.router = AdaptiveRouter(self.origin, self.edges)
        self.learning_engine = SelfLearningEngine(self.origin, {e.id: e for e in self.edges})
        self.request_counter = 0

    def generate_random_request(self) -> ClientRequest:
        self.request_counter += 1
        # Zipfian distribution for content selection (first items get more requests)
        content_weights = [1.0 / (i + 1)**1.2 for i in range(len(self.catalog))]
        chosen_content = random.choices(self.catalog, weights=content_weights, k=1)[0]
        chosen_region = random.choice(self.regions)

        return ClientRequest(
            request_id=f"req_{self.request_counter:04d}",
            user_region=chosen_region.id,
            content_id=chosen_content.id,
            timestamp=time.time()
        )

    def process_single_request(self, request: ClientRequest, strategy: str = "adaptive") -> Tuple[RoutingDecision, List]:
        """Routes request, updates learning engine, and triggers prefetch check."""
        decision, _ = self.router.route_request(request, strategy=strategy)
        self.learning_engine.record_request(request)
        
        # Periodically trigger prefetching pass (every 3 requests in demo)
        prefetch_logs = []
        if self.request_counter % 3 == 0:
            prefetch_logs = self.learning_engine.run_prefetch_pass()
            
        return decision, prefetch_logs

    def run_benchmark(self, num_requests: int = 100) -> Dict:
        """
        Runs identical request sequence across Adaptive, Nearest-Only, and Cost-Only algorithms
        to generate empirical comparative metrics.
        """
        # Generate sequence of requests
        request_stream = [self.generate_random_request() for _ in range(num_requests)]

        results = {}
        for strat in ["adaptive", "nearest", "cheapest"]:
            # Deep reset topology for fair comparison
            orig, edges, regions, catalog = setup_default_network()
            rtr = AdaptiveRouter(orig, edges)
            lrn = SelfLearningEngine(orig, {e.id: e for e in edges})

            total_latency = 0.0
            total_cost = 0.0
            cache_hits = 0

            for req in request_stream:
                dec, _ = rtr.route_request(req, strategy=strat)
                lrn.record_request(req)
                if strat == "adaptive":
                    lrn.run_prefetch_pass()
                
                total_latency += dec.total_latency_ms
                total_cost += dec.total_cost_usd
                if dec.cache_hit:
                    cache_hits += 1

            results[strat] = {
                "avg_latency_ms": round(total_latency / num_requests, 2),
                "total_cost_usd": round(total_cost, 4),
                "cache_hit_rate_pct": round((cache_hits / num_requests) * 100, 1),
                "cache_hits": cache_hits,
                "num_requests": num_requests
            }

        return results
