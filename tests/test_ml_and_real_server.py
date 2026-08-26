import os
import unittest
from real_server.origin import RealOriginStorage
from real_server.edge import RealEdgeNodeProxy
from ml.trainer import MLTrainer

class TestRealServerAndML(unittest.TestCase):
    def setUp(self):
        self.origin = RealOriginStorage()
        self.edge_proxy = RealEdgeNodeProxy("test_mumbai", self.origin)
        self.edge_proxy.clear_cache()

    def test_real_file_seeding_and_proxy(self):
        # File should exist on Origin disk
        origin_path = self.origin.get_file_path("movie_hd.mp4")
        self.assertTrue(os.path.exists(origin_path))

        # First read on Edge -> Cache MISS, fetches & writes to Edge disk
        file_bytes1, is_hit1, local_path1 = self.edge_proxy.serve_file_bytes("movie_hd.mp4")
        self.assertFalse(is_hit1)
        self.assertTrue(os.path.exists(local_path1))
        self.assertGreater(len(file_bytes1), 0)

        # Second read on Edge -> Cache HIT directly from Edge disk
        file_bytes2, is_hit2, local_path2 = self.edge_proxy.serve_file_bytes("movie_hd.mp4")
        self.assertTrue(is_hit2)
        self.assertEqual(file_bytes1, file_bytes2)

    def test_ml_trainer_execution(self):
        trainer = MLTrainer()
        metrics = trainer.train_model()
        self.assertEqual(metrics.get("status"), "success")
        self.assertTrue(trainer.model.is_trained)
        self.assertGreaterEqual(trainer.model.training_r2_score, -1.0)
        self.assertIn("recent_content_demand", trainer.model.feature_importances_)

if __name__ == "__main__":
    unittest.main()
