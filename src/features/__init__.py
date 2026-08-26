"""Các pipeline biến ảnh hoặc keyframe thành vector đặc trưng."""

from .extractor import VisionFeatureExtractor, extract_image_features

__all__ = ["VisionFeatureExtractor", "extract_image_features"]
