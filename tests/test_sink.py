"""Sink tests: anonymized records persist; image/binary data is refused."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.storage.sink import EventSink
from src.analytics.events import age_to_bucket


def _cfg(tmp_path):
    cfg = load_config()
    cfg.storage.output_dir = str(tmp_path)
    cfg.storage.formats = ["csv", "json"]
    return cfg


def test_writes_csv_and_json(tmp_path):
    sink = EventSink(_cfg(tmp_path))
    record = {
        "timestamp": "2026-06-22T10:00:00",
        "track_id": 7,
        "looked_at_ad": True,
        "attention_seconds": 3.5,
        "dwell_seconds": 5.0,
        "age_bucket": "25-34",
        "gender": "F",
        "emotion": "happiness",
        "distance_m": 1.8,
    }
    sink.write(record)

    files = os.listdir(tmp_path)
    csv_files = [f for f in files if f.endswith(".csv")]
    jsonl_files = [f for f in files if f.endswith(".jsonl")]
    assert csv_files and jsonl_files

    with open(os.path.join(tmp_path, jsonl_files[0])) as fh:
        loaded = json.loads(fh.readline())
    assert loaded == record


def test_rejects_image_data(tmp_path):
    sink = EventSink(_cfg(tmp_path))
    bad = {"timestamp": "x", "frame": np.zeros((4, 4, 3), dtype=np.uint8)}
    with pytest.raises(ValueError):
        sink.write(bad)


def test_rejects_raw_bytes(tmp_path):
    sink = EventSink(_cfg(tmp_path))
    with pytest.raises(ValueError):
        sink.write({"timestamp": "x", "blob": b"\x00\x01\x02"})


def test_age_buckets():
    edges = [0, 12, 18, 25, 35, 45, 55, 65, 120]
    assert age_to_bucket(30, edges) == "25-34"
    assert age_to_bucket(10, edges) == "0-11"
    assert age_to_bucket(70, edges) == "65+"
