"""Anonymized event sinks (CSV + JSONL). Never writes images.

A privacy guard rejects any record value that looks like raw image/binary data
(numpy arrays, bytes), so an accidental frame can never be serialized to disk.
Files are rotated by date.
"""
from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from typing import Dict, Optional

import numpy as np

_FORBIDDEN_TYPES = (bytes, bytearray, memoryview, np.ndarray)


def _assert_anonymized(record: Dict) -> None:
    for key, value in record.items():
        if isinstance(value, _FORBIDDEN_TYPES):
            raise ValueError(
                f"refusing to write non-anonymized field '{key}' ({type(value).__name__}); "
                "this sink stores attributes only, never image/binary data")


def _flatten_for_csv(record: Dict) -> Dict:
    """JSON-encode nested values (e.g. aggregate histograms) for flat CSV cells."""
    out = {}
    for k, v in record.items():
        out[k] = json.dumps(v) if isinstance(v, (dict, list)) else v
    return out


class EventSink:
    def __init__(self, cfg):
        self.formats = [f.lower() for f in cfg.storage.formats]
        self.output_dir = cfg.storage.output_dir
        self.csv_name = cfg.storage.csv_filename
        self.json_name = cfg.storage.json_filename
        os.makedirs(self.output_dir, exist_ok=True)
        self._csv_fieldnames = None  # locked on first CSV record

    def _dated(self, base: str, ext: str) -> str:
        day = datetime.now().strftime("%Y%m%d")
        return os.path.join(self.output_dir, f"{base}_{day}.{ext}")

    def write(self, record: Dict) -> None:
        _assert_anonymized(record)
        if "csv" in self.formats:
            self._write_csv(record)
        if "json" in self.formats:
            self._write_json(record)

    def _write_csv(self, record: Dict) -> None:
        path = self._dated(self.csv_name, "csv")
        flat = _flatten_for_csv(record)
        new_file = not os.path.exists(path)
        if self._csv_fieldnames is None:
            self._csv_fieldnames = list(flat.keys())
        with open(path, "a", newline="") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=self._csv_fieldnames, extrasaction="ignore")
            if new_file:
                writer.writeheader()
            writer.writerow(flat)

    def _write_json(self, record: Dict) -> None:
        path = self._dated(self.json_name, "jsonl")
        with open(path, "a") as fh:
            fh.write(json.dumps(record) + "\n")
