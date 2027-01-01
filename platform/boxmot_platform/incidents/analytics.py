"""Bounded time-weighted activity from consecutive observed box centroids."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

from boxmot_platform.incidents.geometry import Point


class CentroidHeatmap:
    """Keep a rolling minute of object-seconds in fixed one-second grid buckets.

    Each confirmed observation interval belongs to its previous centroid. The
    partial oldest bucket is prorated, so temporal precision is one second.
    Snapshot reads never extend observations or infer unique visitor counts.
    """

    width = 32
    height = 18
    window_seconds = 60

    def __init__(self) -> None:
        self._buckets: deque[tuple[int, list[float]]] = deque()
        self._previous: dict[int, tuple[int, Point]] = {}
        self._last: float | None = None

    def reset(self) -> None:
        """Discard activity and track continuity on a camera-context interruption."""
        self._buckets.clear()
        self._previous.clear()
        self._last = None

    def update(self, points: dict[int, tuple[int, Point]], now: float) -> None:
        """Accumulate elapsed time only for the same valid observed ID and class."""
        if not math.isfinite(now):
            self.reset()
            return
        if self._last is not None and (now <= self._last or now - self._last > self.window_seconds):
            self.reset()
        if self._last is not None:
            counts: dict[int, int] = {}
            for identity, (class_id, point) in self._previous.items():
                current = points.get(identity)
                if current is None or current[0] != class_id or not all(0 <= coordinate <= 1 for coordinate in point):
                    continue
                x = min(self.width - 1, int(point[0] * self.width))
                y = min(self.height - 1, int(point[1] * self.height))
                index = y * self.width + x
                counts[index] = counts.get(index, 0) + 1
            start = self._last
            while counts and start < now:
                bucket = math.floor(start)
                end = min(now, bucket + 1)
                if not self._buckets or self._buckets[-1][0] != bucket:
                    self._buckets.append((bucket, [0.0] * (self.width * self.height)))
                values = self._buckets[-1][1]
                for index, count in counts.items():
                    values[index] += (end - start) * count
                start = end
        while self._buckets and self._buckets[0][0] + 1 <= now - self.window_seconds:
            self._buckets.popleft()
        self._previous = dict(points)
        self._last = now

    def snapshot(self) -> dict[str, Any]:
        """Return a detached row-major grid measured in observed object-seconds."""
        values = [0.0] * (self.width * self.height)
        cutoff = self._last - self.window_seconds if self._last is not None else 0.0
        for bucket, content in self._buckets:
            fraction = min(1.0, max(0.0, bucket + 1 - cutoff))
            for index, seconds in enumerate(content):
                values[index] += seconds * fraction
        return {
            "width": self.width,
            "height": self.height,
            "window_seconds": self.window_seconds,
            "bucket_seconds": 1,
            "values": values,
        }
