import csv

import numpy as np

from src.retrieval.common.feature_index import FeatureIndex


def _write_mapping(path, frame_indices):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["n", "pts_time", "fps", "frame_idx"])
        writer.writeheader()
        for index, frame_idx in enumerate(frame_indices, start=1):
            writer.writerow({"n": index, "pts_time": index - 1, "fps": 30, "frame_idx": frame_idx})


def test_kis_index_returns_real_frame_indices(tmp_path):
    features_dir = tmp_path / "features"
    mappings_dir = tmp_path / "mappings"
    features_dir.mkdir()
    mappings_dir.mkdir()
    np.save(features_dir / "V001.npy", np.asarray([[1, 0], [0, 1]], dtype=np.float32))
    np.save(features_dir / "V002.npy", np.asarray([[0.8, 0.2]], dtype=np.float32))
    _write_mapping(mappings_dir / "V001.csv", [90, 180])
    _write_mapping(mappings_dir / "V002.csv", [300])

    index = FeatureIndex(features_dir, mappings_dir, chunk_size=1)
    results = index.search(np.asarray([1, 0], dtype=np.float32), top_k=2)

    assert [(item.video_id, item.frame_id) for item in results] == [("V001", 90), ("V002", 300)]
