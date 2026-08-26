import numpy as np
from typing import Dict, List, Tuple

class LinUCBBanditAgent:
    """
    Contextual Multi-Armed Bandit using LinUCB (Upper Confidence Bound).
    Dynamically balances Exploration & Exploitation to learn optimal edge routing paths.
    """
    def __init__(self, arm_ids: List[str], feature_dim: int = 4, alpha: float = 0.5):
        self.arm_ids = arm_ids
        self.feature_dim = feature_dim
        self.alpha = alpha  # Exploration parameter
        
        # LinUCB parameters per arm: A_a matrix (feature_dim x feature_dim), b_a vector
        self.A: Dict[str, np.ndarray] = {
            arm: np.eye(feature_dim) for arm in arm_ids
        }
        self.b: Dict[str, np.ndarray] = {
            arm: np.zeros((feature_dim, 1)) for arm in arm_ids
        }
        self.rewards_history: List[float] = []

    def select_arm(self, context_map: Dict[str, List[float]]) -> Tuple[str, Dict[str, float]]:
        """
        Calculates LinUCB score for each edge arm given its context vector x.
        Returns selected arm_id and ucb_scores.
        """
        best_arm = self.arm_ids[0]
        max_ucb = -1e9
        ucb_scores = {}

        for arm in self.arm_ids:
            x = np.array(context_map[arm]).reshape((-1, 1))
            A_inv = np.linalg.inv(self.A[arm])
            theta = np.dot(A_inv, self.b[arm])
            
            # Expected reward estimate + Upper Confidence Bound bonus
            expected_reward = float(np.dot(theta.T, x)[0, 0])
            variance = float(np.dot(np.dot(x.T, A_inv), x)[0, 0])
            ucb_score = expected_reward + self.alpha * np.sqrt(max(0.0, variance))
            
            ucb_scores[arm] = round(ucb_score, 4)
            if ucb_score > max_ucb:
                max_ucb = ucb_score
                best_arm = arm

        return best_arm, ucb_scores

    def update(self, arm_id: str, context_vector: List[float], reward: float):
        """Updates LinUCB A_a and b_a given feedback reward."""
        if arm_id not in self.A:
            return

        x = np.array(context_vector).reshape((-1, 1))
        self.A[arm_id] += np.dot(x, x.T)
        self.b[arm_id] += reward * x
        self.rewards_history.append(round(reward, 4))
