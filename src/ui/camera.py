"""Orbit camera controls and orthographic 3D projection."""

from math import cos, pi, radians, sin, sqrt
from typing import List, Optional, Tuple

import pygame


Point3D = Tuple[float, float, float]
ScreenPoint = Tuple[int, int, float]
Vector3D = Tuple[float, float, float]


class OrbitCamera:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.yaw = radians(45)
        self.pitch = radians(38)
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0

    def orbit(self, dx: float, dy: float) -> None:
        self.yaw = (self.yaw + dx * 0.01) % (2 * pi)
        self.pitch = min(radians(82), max(radians(12), self.pitch + dy * 0.01))

    def pan(self, dx: float, dy: float) -> None:
        self.pan_x += dx
        self.pan_y += dy

    def zoom_by(self, steps: int) -> None:
        steps = max(-8, min(8, steps))
        self.zoom = min(4.0, max(0.35, self.zoom * 1.12**steps))

    def project_points(
        self,
        points: List[Point3D],
        target: Point3D,
        area: pygame.Rect,
        fit_count: Optional[int] = None,
    ) -> List[ScreenPoint]:
        """Project points to the screen.

        The view is scaled so that the first ``fit_count`` points (all of
        them by default) fill ``area``; the remaining points use that scale.
        """
        margin = 36
        if area.width <= 2 * margin or area.height <= 2 * margin or not points:
            return []
        fit_points = points if fit_count is None else points[:fit_count]
        if not fit_points:
            return []

        right, up, forward = self._basis()
        projected = []
        for point in points:
            relative = (
                point[0] - target[0],
                point[1] - target[1],
                point[2] - target[2],
            )
            projected.append(
                (
                    dot(relative, right),
                    dot(relative, up),
                    dot(relative, forward),
                )
            )

        fitted = projected[: len(fit_points)]
        min_x = min(point[0] for point in fitted)
        max_x = max(point[0] for point in fitted)
        min_y = min(point[1] for point in fitted)
        max_y = max(point[1] for point in fitted)
        width = max_x - min_x
        height = max_y - min_y
        if width <= 0 or height <= 0:
            return []

        scale = min(
            (area.width - 2 * margin) / width,
            (area.height - 2 * margin) / height,
        ) * self.zoom
        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        return [
            (
                round(area.centerx + self.pan_x + (x - center_x) * scale),
                round(area.centery + self.pan_y - (y - center_y) * scale),
                depth,
            )
            for x, y, depth in projected
        ]

    def view_direction(self) -> Vector3D:
        """Unit vector pointing from the camera into the scene."""
        return self._basis()[2]

    def _basis(self) -> Tuple[Vector3D, Vector3D, Vector3D]:
        horizontal = cos(self.pitch)
        eye_direction = (
            horizontal * sin(self.yaw),
            -horizontal * cos(self.yaw),
            sin(self.pitch),
        )
        forward = (
            -eye_direction[0],
            -eye_direction[1],
            -eye_direction[2],
        )
        right = normalize(cross(forward, (0.0, 0.0, 1.0)))
        up = cross(right, forward)
        return right, up, forward


def dot(first: Vector3D, second: Vector3D) -> float:
    return first[0] * second[0] + first[1] * second[1] + first[2] * second[2]


def cross(first: Vector3D, second: Vector3D) -> Vector3D:
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def normalize(vector: Vector3D) -> Vector3D:
    length = sqrt(dot(vector, vector))
    if length <= 1e-12:
        raise ValueError("Cannot normalize a zero-length vector.")
    return vector[0] / length, vector[1] / length, vector[2] / length
