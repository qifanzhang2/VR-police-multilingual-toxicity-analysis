"""Data passed between pipeline stages."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    """One transcript segment. `channel` is an independent stream (a voice room or capture file);
    `start` and `end` are seconds on that channel's own clock."""
    segment_id: str
    channel: str
    language: str
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class ScoredSegment:
    segment: Segment
    toxicity: float          # model probability that the segment is toxic, 0 to 1
    is_toxic: bool


@dataclass(frozen=True)
class Alert:
    kind: str                # "toxic_burst" or "severe_segment"
    channel: str
    language: str
    at: float                # channel time (seconds) when the alert fired
    toxic_share: float       # share of toxic segments in the window (1.0 for a severe segment)
    segments_in_window: int
