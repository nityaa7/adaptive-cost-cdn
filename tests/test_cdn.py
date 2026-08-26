import unittest
from cdn.models import (
    OriginServer, EdgeServer, UserRegion, Content, ClientRequest
)
from cdn.router import AdaptiveRouter
from cdn.learning import SelfLearningEngine
from cdn.simulator import setup_default_network, CDNSimulator

class TestAdaptiveCostCDN(unittest.TestCase):
    def setUp(self):
        self.origin, self.edges, self.regions, self.catalog = setup_default_network()
        self.router = AdaptiveRouter(self.origin, self.edges)
        self.learning_engine = SelfLearningEngine(self.origin, {e.id: e for e in self.edges})

    def test_cache_miss_then_hit(self):
        # Request item not in cache
        req1 = ClientRequest(request_id="req1", user_region="delhi", content_id="movie_hd")
        dec1, content = self.router.route_request(req1, strategy="adaptive")
        
        # First request should be cache miss (or hit if seeded, but movie_hd is not seeded)
        self.assertFalse(dec1.cache_hit)
        self.assertGreater(dec1.total_latency_ms, 30.0) # Includes origin fetch delay

        # Second request for same item at same edge should now be cache HIT
        dec2, _ = self.router.route_request(req1, strategy="adaptive")
        self.assertTrue(dec2.cache_hit)
        self.assertLess(dec2.total_latency_ms, dec1.total_latency_ms)

    def test_nearest_vs_cheapest_routing(self):
        req = ClientRequest(request_id="req_delhi", user_region="delhi", content_id="movie_hd")
        
        # Nearest strategy should pick Delhi edge (lowest latency to Delhi)
        dec_near, _ = self.router.route_request(req, strategy="nearest")
        self.assertEqual(dec_near.selected_edge_id, "edge_delhi")

        # Cheapest strategy should pick Mumbai edge (lowest bandwidth cost: $0.02 vs $0.05)
        dec_cheap, _ = self.router.route_request(req, strategy="cheapest")
        self.assertEqual(dec_cheap.selected_edge_id, "edge_mumbai")

    def test_learning_and_prefetch(self):
        # Send multiple requests for breaking_news_4k to bump popularity
        req = ClientRequest(request_id="req_pop", user_region="bangalore", content_id="breaking_news_4k")
        for _ in range(5):
            self.learning_engine.record_request(req)

        # Popularity score should be high
        pop_score = self.learning_engine.popularity_scores.get("breaking_news_4k", 0.0)
        self.assertGreater(pop_score, 0.4)

        # Run prefetch pass
        prefetch_logs = self.learning_engine.run_prefetch_pass()
        self.assertGreater(len(prefetch_logs), 0)
        self.assertTrue(any(log.content_id == "breaking_news_4k" for log in prefetch_logs))

    def test_benchmark_simulation(self):
        sim = CDNSimulator()
        results = sim.run_benchmark(num_requests=30)
        self.assertIn("adaptive", results)
        self.assertIn("nearest", results)
        self.assertIn("cheapest", results)
        self.assertGreater(results["adaptive"]["num_requests"], 0)

if __name__ == "__main__":
    unittest.main()
