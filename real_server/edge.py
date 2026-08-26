import os
from typing import Tuple
from real_server.origin import RealOriginStorage, BASE_STORAGE_DIR

class RealEdgeNodeProxy:
    """Manages real disk files for an Edge server node."""
    def __init__(self, edge_id: str, origin: RealOriginStorage):
        self.edge_id = edge_id
        self.origin = origin
        self.storage_dir = os.path.join(BASE_STORAGE_DIR, f"edge_{edge_id}")
        os.makedirs(self.storage_dir, exist_ok=True)

    def is_cached(self, filename: str) -> bool:
        filepath = os.path.join(self.storage_dir, filename)
        return os.path.exists(filepath)

    def serve_file_bytes(self, filename: str) -> Tuple[bytes, bool, str]:
        """
        Serves real file bytes.
        Returns: (file_bytes, cache_hit_boolean, local_filepath)
        """
        filepath = os.path.join(self.storage_dir, filename)
        
        if os.path.exists(filepath):
            # Cache HIT
            with open(filepath, "rb") as f:
                return f.read(), True, filepath

        # Cache MISS -> Fetch real bytes from Origin & store in Edge storage
        origin_bytes = self.origin.read_file_bytes(filename)
        with open(filepath, "wb") as f:
            f.write(origin_bytes)
        
        return origin_bytes, False, filepath

    def clear_cache(self):
        if os.path.exists(self.storage_dir):
            for fname in os.listdir(self.storage_dir):
                fpath = os.path.join(self.storage_dir, fname)
                if os.path.isfile(fpath):
                    os.remove(fpath)
