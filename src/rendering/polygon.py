"""Triangles of a floor plan: shared by the editor's view and the renderer."""

from typing import List, Tuple

import numpy as np


def triangulate(polygon: np.ndarray) -> np.ndarray:
    """Ear clipping: ``(T, 3)`` indices of triangles covering a simple polygon.

    A corner is an "ear" when it is convex and no other corner lies inside
    the triangle it makes with its two neighbours; cutting it off leaves a
    smaller simple polygon. Repeating that until three corners are left
    triangulates any simple polygon, convex or not, in O(n^2).
    """
    count = len(polygon)
    x, y = polygon[:, 0], polygon[:, 1]
    area = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    sign = 1.0 if area > 0 else -1.0  # counter-clockwise: convex = left turn

    def cross(o, a, b) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    remaining = list(range(count))
    triangles: List[Tuple[int, int, int]] = []
    guard = 0
    while len(remaining) > 3 and guard < count * count:
        guard += 1
        for position in range(len(remaining)):
            previous = remaining[position - 1]
            current = remaining[position]
            following = remaining[(position + 1) % len(remaining)]
            a, b, c = polygon[previous], polygon[current], polygon[following]
            if sign * cross(a, b, c) <= 1e-12:
                continue  # reflex (or flat) corner: not an ear
            if any(
                sign * cross(a, b, polygon[other]) >= 0
                and sign * cross(b, c, polygon[other]) >= 0
                and sign * cross(c, a, polygon[other]) >= 0
                for other in remaining
                if other not in (previous, current, following)
            ):
                continue  # another corner inside: cutting would overlap
            triangles.append((previous, current, following))
            remaining.pop(position)
            break
        else:
            break  # degenerate polygon: stop rather than loop forever
    if len(remaining) == 3:
        triangles.append(tuple(remaining))
    return np.array(triangles, dtype=np.int64).reshape(-1, 3)
