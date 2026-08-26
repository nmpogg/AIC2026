from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from pathlib import Path
import json

@dataclass
class KeyframeSample:
    video_id: str
    frame_idx: int
    frame_id_str: str
    filepath: str
    objects: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class KisResult:
    video_id: str
    frame_id: int
    score: float
    filepath: Optional[str] = None
    detected_objects: List[str] = field(default_factory=list)

@dataclass
class VqaResult:
    video_id: str
    frame_id: int
    score: float
    filepath: Optional[str] = None
    answer: Optional[str] = None
    detected_objects: List[str] = field(default_factory=list)

@dataclass
class TrakeResult:
    video_id: str
    frame_ids: List[int]
    score: float
    keyframes_paths: List[Optional[str]] = field(default_factory=list)

@dataclass
class GroundTruthItem:
    video_id: str
    valid_range: Optional[tuple] = None  # (start_frame, end_frame)
    answer: Optional[str] = None         # for Q&A
    valid_ranges: Optional[List[tuple]] = None # for TRAKE: [(s1, e1), (s2, e2), ...]
