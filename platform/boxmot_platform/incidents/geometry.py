"""Image-space zone geometry without camera calibration requirements."""

from __future__ import annotations

import math
from typing import Any

Point = tuple[float, float]
LINE_DEADBAND = 0.005


def _cross(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Point, b: Point, point: Point) -> bool:
    return (
        abs(_cross(a, b, point)) <= 1e-10
        and min(a[0], b[0]) - 1e-10 <= point[0] <= max(a[0], b[0]) + 1e-10
        and min(a[1], b[1]) - 1e-10 <= point[1] <= max(a[1], b[1]) + 1e-10
    )


def validate_polygon(value: Any, *, coordinate_limit: float | None = None) -> list[list[float]]:
    """Require a simple polygon within normalized or explicitly bounded coordinates."""
    if not isinstance(value, (list, tuple)) or not 3 <= len(value) <= 32:
        raise ValueError("A zone requires 3 to 32 polygon vertices.")
    points = []
    for pair in value:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(type(v) not in (float, int) or not math.isfinite(v)
                   or not (-coordinate_limit <= v <= coordinate_limit if coordinate_limit is not None else 0 <= v <= 1)
                   for v in pair)
        ):
            raise ValueError("Zone vertices must be finite [x,y] pairs within the coordinate bounds.")
        points.append((float(pair[0]), float(pair[1])))
    if len(set(points)) != len(points):
        raise ValueError("Zone polygon vertices must be distinct; do not repeat the first vertex.")
    area = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(points, points[1:] + points[:1]))
    if abs(area) <= 1e-8:
        raise ValueError("Zone polygon must enclose a nonzero area.")
    count = len(points)
    for i, a in enumerate(points):
        b = points[(i + 1) % count]
        for j in range(i + 1, count):
            if j == i + 1 or (i == 0 and j == count - 1):
                continue
            c, d = points[j], points[(j + 1) % count]
            abc, abd, cda, cdb = _cross(a, b, c), _cross(a, b, d), _cross(c, d, a), _cross(c, d, b)
            if (abc * abd < 0 and cda * cdb < 0) or any(
                _on_segment(p, q, r) for p, q, r in ((a, b, c), (a, b, d), (c, d, a), (c, d, b))
            ):
                raise ValueError("Zone polygon must not intersect or touch itself.")
    return [list(point) for point in points]


def contains(polygon: list[list[float]], point: Point) -> bool:
    """Return polygon membership, including its boundary."""
    inside = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        if _on_segment(a, b, point):
            return True
        if (a[1] > point[1]) != (b[1] > point[1]):
            x = a[0] + (point[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if point[0] < x:
                inside = not inside
    return inside


def validate_line(value: Any, *, coordinate_limit: float | None = None) -> list[list[float]]:
    """Require two distinct endpoints within normalized or explicit coordinate bounds."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("A counting line requires exactly two endpoints.")
    points = []
    for pair in value:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(type(v) not in (float, int) or not math.isfinite(v)
                   or not (-coordinate_limit <= v <= coordinate_limit if coordinate_limit is not None else 0 <= v <= 1)
                   for v in pair)
        ):
            raise ValueError("Line endpoints must be finite [x,y] pairs within the coordinate bounds.")
        points.append([float(pair[0]), float(pair[1])])
    if math.dist(*points) <= 1e-8:
        raise ValueError("Line endpoints must be distinct.")
    return points


def line_side(line: list[list[float]], point: Point, *, deadband: float = LINE_DEADBAND) -> int:
    """Return A (-1), B (+1), or zero within the chosen coordinate-space deadband."""
    distance = _cross(line[0], line[1], point) / math.dist(*line)
    boundary = deadband + 1e-10
    return 1 if distance > boundary else -1 if distance < -boundary else 0


def within_line_extent(line: list[list[float]], point: Point) -> bool:
    """Whether the perpendicular projection falls between the finite endpoints."""
    a, b = line
    dx, dy = b[0] - a[0], b[1] - a[1]
    projection = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / (dx * dx + dy * dy)
    return -1e-10 <= projection <= 1 + 1e-10


def crossing_direction(
    line: list[list[float]], previous: Point, current: Point, *, deadband: float = LINE_DEADBAND
) -> str | None:
    """Detect opposite stable sides whose trajectory intersects the finite line."""
    before, after = line_side(line, previous, deadband=deadband), line_side(line, current, deadband=deadband)
    if not before or not after or before == after:
        return None
    a, b = line
    first, last = _cross(a, b, previous), _cross(a, b, current)
    fraction = first / (first - last)
    point = (previous[0] + fraction * (current[0] - previous[0]), previous[1] + fraction * (current[1] - previous[1]))
    if not _on_segment(a, b, point):
        return None
    return "a_to_b" if before < 0 else "b_to_a"


def box_centroid(track: dict[str, Any], width: int, height: int) -> Point | None:
    """Return the normalized centroid of an observed AABB or OBB.

    Predicted-only tracks do not establish continued presence. Invalid boxes
    and unsupported primary geometry do not provide a zone-membership point.
    """
    if type(track.get("detection_index")) is not int or track["detection_index"] < 0:
        return None
    geometry = track.get("geometry")
    mode = track.get("geometry_mode")
    count = {"aabb": 4, "obb": 5}.get(mode)
    if (
        not width > 0
        or not height > 0
        or count is None
        or not isinstance(geometry, (tuple, list))
        or len(geometry) != count
        or any(type(v) not in (float, int) or not math.isfinite(v) for v in geometry)
    ):
        return None
    if mode == "aabb":
        x1, y1, x2, y2 = geometry
        if x2 <= x1 or y2 <= y1:
            return None
        x, y = (x1 + x2) / 2, (y1 + y2) / 2
    else:
        x, y, box_width, box_height, _angle = geometry
        if box_width <= 0 or box_height <= 0:
            return None
    return x / width, y / height
