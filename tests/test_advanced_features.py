import unittest
import time
from cdn.security import HMACURLSigner, TokenBucketRateLimiter
from ml.bandit_router import LinUCBBanditAgent
from ml.dataset import DatasetCollector

class TestAdvancedFeatures(unittest.TestCase):
    def test_hmac_signer_validation(self):
        signer = HMACURLSigner("secret_123")
        token, expires = signer.generate_signed_token("movie_hd.mp4", "127.0.0.1", ttl_seconds=60)
        
        # Valid signature should pass
        is_valid = signer.validate_signed_token("movie_hd.mp4", "127.0.0.1", expires, token)
        self.assertTrue(is_valid)

        # Tampered content ID should fail
        is_valid_fake = signer.validate_signed_token("fake_movie.mp4", "127.0.0.1", expires, token)
        self.assertFalse(is_valid_fake)

    def test_rate_limiter(self):
        limiter = TokenBucketRateLimiter(rate_limit_per_min=60, bucket_capacity=2)
        ip = "192.168.1.100"
        
        # First 2 requests pass (bucket capacity = 2)
        self.assertTrue(limiter.is_allowed(ip))
        self.assertTrue(limiter.is_allowed(ip))
        
        # 3rd rapid request should be rate-limited
        self.assertFalse(limiter.is_allowed(ip))

    def test_linucb_bandit_agent(self):
        agent = LinUCBBanditAgent(arm_ids=["edge_mumbai", "edge_delhi", "edge_bangalore"], feature_dim=4)
        context_map = {
            "edge_mumbai": [0.9, 0.8, 1.0, 1.0],
            "edge_delhi": [0.4, 0.5, 0.2, 0.0],
            "edge_bangalore": [0.7, 0.9, 0.6, 0.0]
        }

        # Select arm
        best_arm, ucb_scores = agent.select_arm(context_map)
        self.assertIn(best_arm, ["edge_mumbai", "edge_delhi", "edge_bangalore"])

        # Update arm reward
        agent.update("edge_mumbai", context_map["edge_mumbai"], reward=0.95)
        self.assertEqual(len(agent.rewards_history), 1)
        self.assertEqual(agent.rewards_history[0], 0.95)

    def test_cyclical_feature_extraction(self):
        collector = DatasetCollector()
        collector.add_event(
            region="mumbai",
            content_id="movie_hd",
            content_size_mb=65.0,
            category="video",
            recent_region_demand=5.0,
            recent_content_demand=12.0
        )

        X, y = collector.get_training_matrices()
        self.assertEqual(X.shape[1], 9)  # 9 feature columns including sine/cosine
        self.assertEqual(len(y), 1)

if __name__ == "__main__":
    unittest.main()
