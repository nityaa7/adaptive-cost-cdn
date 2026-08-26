import hmac
import hashlib
import time
from typing import Dict, Tuple, Optional

DEFAULT_SECRET_KEY = "adaptive_cdn_enterprise_secret_key_2026"

class HMACURLSigner:
    """Enterprise HMAC-SHA256 Signed Token URL Generator & Validator."""
    def __init__(self, secret_key: str = DEFAULT_SECRET_KEY):
        self.secret_key = secret_key.encode('utf-8')

    def generate_signed_token(self, content_id: str, client_ip: str, ttl_seconds: int = 3600) -> Tuple[str, int]:
        expires_at = int(time.time()) + ttl_seconds
        message = f"{content_id}:{client_ip}:{expires_at}".encode('utf-8')
        signature = hmac.new(self.secret_key, message, hashlib.sha256).hexdigest()
        return signature, expires_at

    def validate_signed_token(self, content_id: str, client_ip: str, expires_at: int, token: str) -> bool:
        if time.time() > expires_at:
            return False  # Expired
        expected_sig, _ = self.generate_signed_token(content_id, client_ip, expires_at - int(time.time()))
        message = f"{content_id}:{client_ip}:{expires_at}".encode('utf-8')
        expected_sig = hmac.new(self.secret_key, message, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected_sig, token)

class TokenBucketRateLimiter:
    """Token Bucket DDoS & Rate Limiter."""
    def __init__(self, rate_limit_per_min: int = 60, bucket_capacity: int = 10):
        self.rate_per_sec = rate_limit_per_min / 60.0
        self.capacity = bucket_capacity
        self.buckets: Dict[str, Tuple[float, float]] = {}  # ip -> (tokens, last_update_time)

    def is_allowed(self, client_ip: str) -> bool:
        now = time.time()
        tokens, last_update = self.buckets.get(client_ip, (self.capacity, now))
        
        # Add leaked tokens based on elapsed time
        elapsed = now - last_update
        tokens = min(self.capacity, tokens + (elapsed * self.rate_per_sec))
        
        if tokens >= 1.0:
            self.buckets[client_ip] = (tokens - 1.0, now)
            return True
        else:
            self.buckets[client_ip] = (tokens, now)
            return False
