import os
import shutil
from typing import Dict

BASE_STORAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "storage")
ORIGIN_DIR = os.path.join(BASE_STORAGE_DIR, "origin")

def seed_origin_files():
    """Generates real sample files on disk in storage/origin."""
    os.makedirs(ORIGIN_DIR, exist_ok=True)

    files = {
        "movie_hd.mp4": b"AdaptiveCost CDN Video Content Data Header: movie_hd.mp4\n" + b"\x00" * (1024 * 50),
        "breaking_news_4k.mp4": b"AdaptiveCost CDN Video Content Data Header: breaking_news_4k.mp4\n" + b"\x01" * (1024 * 100),
        "viral_reel.mp4": b"AdaptiveCost CDN Video Content Data Header: viral_reel.mp4\n" + b"\x02" * (1024 * 20),
        "app_update_v2.bin": b"AdaptiveCost CDN Binary Update File v2.0\n" + b"\x03" * (1024 * 40),
        "hero_banner.jpg": b"\xFF\xD8\xFF\xE0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00" + b"\x04" * (1024 * 5),
        "web_bundle.js": b"console.log('AdaptiveCost CDN Web Bundle Loaded Successfully!');\n" + b"\x05" * (1024 * 2)
    }

    for filename, content in files.items():
        filepath = os.path.join(ORIGIN_DIR, filename)
        if not os.path.exists(filepath):
            with open(filepath, "wb") as f:
                f.write(content)

class RealOriginStorage:
    def __init__(self):
        seed_origin_files()

    def get_file_path(self, filename: str) -> str:
        filepath = os.path.join(ORIGIN_DIR, filename)
        if os.path.exists(filepath):
            return filepath
        raise FileNotFoundError(f"File '{filename}' not found in Origin storage.")

    def read_file_bytes(self, filename: str) -> bytes:
        path = self.get_file_path(filename)
        with open(path, "rb") as f:
            return f.read()
