"""Per-track aggregation into anonymized attention events.

A TrackState accumulates votes/timers while a person is in view; when their
track ends (or on an interval) it is finalized into an AttentionEvent. Only
derived, non-identifying attributes are kept — never frames or face crops.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from src.pipeline.attributes import Attributes
from src.pipeline.head_pose import HeadPose


def age_to_bucket(age: float, edges: List[int]) -> str:
    for i in range(len(edges) - 1):
        if edges[i] <= age < edges[i + 1]:
            if i == len(edges) - 2:
                return f"{edges[i]}+"
            return f"{edges[i]}-{edges[i + 1] - 1}"
    return f"{edges[-2]}+" if age >= edges[-1] else f"<{edges[0]}"


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).isoformat(timespec="seconds")


@dataclass
class AttentionEvent:
    timestamp: str
    track_id: int
    looked_at_ad: bool
    attention_seconds: float
    dwell_seconds: float
    age: Optional[float] = None
    gender: Optional[str] = None
    emotion: Optional[str] = None
    distance_m: Optional[float] = None

    def to_record(self, cfg) -> dict:
        rec = {
            "timestamp": self.timestamp,
            "track_id": self.track_id,
            "looked_at_ad": self.looked_at_ad,
            "attention_seconds": round(self.attention_seconds, 2),
            "dwell_seconds": round(self.dwell_seconds, 2),
        }
        if cfg.attributes.enable_age and self.age is not None:
            rec["age_bucket"] = age_to_bucket(self.age, cfg.attributes.age_buckets)
        if cfg.attributes.enable_gender and self.gender is not None:
            rec["gender"] = self.gender
        if cfg.attributes.enable_emotion and self.emotion is not None:
            rec["emotion"] = self.emotion
        if self.distance_m is not None:
            rec["distance_m"] = round(self.distance_m, 2)
        return rec


@dataclass
class TrackState:
    track_id: int
    first_ts: float
    _prev_ts: float = 0.0
    last_ts: float = 0.0
    dwell_seconds: float = 0.0
    looking_seconds: float = 0.0
    cur_looking: bool = False
    gender_votes: Counter = field(default_factory=Counter)
    emotion_votes: Counter = field(default_factory=Counter)
    age_sum: float = 0.0
    age_count: int = 0
    distances: List[float] = field(default_factory=list)
    # latest values, kept for the live overlay
    last_pose: Optional[HeadPose] = None
    last_attrs: Optional[Attributes] = None

    def __post_init__(self):
        self._prev_ts = self.first_ts
        self.last_ts = self.first_ts

    def advance_time(self, now: float) -> None:
        """Accrue dwell/attention time based on the last-known looking state."""
        dt = max(0.0, now - self._prev_ts)
        self.dwell_seconds += dt
        if self.cur_looking:
            self.looking_seconds += dt
        self._prev_ts = now
        self.last_ts = now

    def set_pose(self, pose: HeadPose) -> None:
        self.last_pose = pose
        self.cur_looking = bool(pose.ok and pose.looking_at_ad)

    def set_attrs(self, attrs: Attributes) -> None:
        self.last_attrs = attrs
        if attrs.gender:
            self.gender_votes[attrs.gender] += 1
        if attrs.emotion:
            self.emotion_votes[attrs.emotion] += 1
        if attrs.age is not None:
            self.age_sum += attrs.age
            self.age_count += 1

    def set_distance(self, distance_m: Optional[float]) -> None:
        if distance_m is not None and distance_m > 0:
            self.distances.append(distance_m)

    def to_event(self, cfg) -> AttentionEvent:
        gender = self.gender_votes.most_common(1)[0][0] if self.gender_votes else None
        emotion = self.emotion_votes.most_common(1)[0][0] if self.emotion_votes else None
        age = (self.age_sum / self.age_count) if self.age_count else None
        distance = None
        if self.distances:
            s = sorted(self.distances)
            distance = s[len(s) // 2]  # median
        looked = self.looking_seconds >= cfg.attention.min_attention_seconds
        return AttentionEvent(
            timestamp=_iso(self.first_ts),
            track_id=self.track_id,
            looked_at_ad=looked,
            attention_seconds=self.looking_seconds,
            dwell_seconds=self.dwell_seconds,
            age=age, gender=gender, emotion=emotion, distance_m=distance,
        )


class AnalyticsManager:
    """Owns TrackState for active tracks and turns finished tracks into events."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.states: Dict[int, TrackState] = {}
        # aggregate-mode accumulation
        self._agg_buffer: List[AttentionEvent] = []
        self._agg_window_start: Optional[float] = None

    def ensure(self, track_id: int, now: float) -> TrackState:
        st = self.states.get(track_id)
        if st is None:
            st = TrackState(track_id=track_id, first_ts=now)
            self.states[track_id] = st
        return st

    def finalize(self, track_id: int, now: Optional[float] = None) -> Optional[AttentionEvent]:
        """Turn a finished track into an event.

        Pass `now` only for tracks still present at shutdown (their dwell runs to
        `now`). For aged-out tracks, omit it so the disappearance gap is excluded
        and timers reflect only the time the person was actually seen.
        """
        st = self.states.pop(track_id, None)
        if st is None:
            return None
        if now is not None:
            st.advance_time(now)
        event = st.to_event(self.cfg)
        if self.cfg.analytics.mode == "aggregate":
            self._agg_buffer.append(event)
            return None
        return event

    def flush_all(self, now: float) -> List[AttentionEvent]:
        events = []
        for tid in list(self.states.keys()):
            ev = self.finalize(tid, now)
            if ev is not None:
                events.append(ev)
        return events

    # -- aggregate mode ----------------------------------------------------
    def maybe_aggregate(self, now: float) -> Optional[dict]:
        if self.cfg.analytics.mode != "aggregate":
            return None
        if self._agg_window_start is None:
            self._agg_window_start = now
        if now - self._agg_window_start < self.cfg.analytics.aggregate_interval_seconds:
            return None
        agg = self._summarize(now)
        self._agg_buffer.clear()
        self._agg_window_start = now
        return agg

    def _summarize(self, now: float) -> dict:
        evs = self._agg_buffer
        looked = sum(1 for e in evs if e.looked_at_ad)
        gender_hist = Counter(e.gender for e in evs if e.gender)
        emotion_hist = Counter(e.emotion for e in evs if e.emotion)
        age_hist = Counter(
            age_to_bucket(e.age, self.cfg.attributes.age_buckets)
            for e in evs if e.age is not None)
        return {
            "timestamp": _iso(now),
            "window_seconds": self.cfg.analytics.aggregate_interval_seconds,
            "viewers": len(evs),
            "looked_at_ad": looked,
            "look_rate": round(looked / len(evs), 3) if evs else 0.0,
            "gender_hist": dict(gender_hist),
            "emotion_hist": dict(emotion_hist),
            "age_hist": dict(age_hist),
        }
