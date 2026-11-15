"""Orbit camera: view matrix and orthographic projection (PyGLM + NumPy).

World coordinates are metres with Z pointing up; the floor is at z = 0.
"""

from math import pi, radians
from typing import List, Optional, Sequence, Tuple

import glm
import numpy as np
import pygame


Point3D = Tuple[float, float, float]
ScreenPoint = Tuple[int, int, float]

_WORLD_UP = glm.dvec3(0.0, 0.0, 1.0)
_MARGIN = 36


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

    def eye_direction(self) -> glm.dvec3:
        """Unit vector pointing from the target towards the camera."""
        horizontal = glm.cos(self.pitch)
        return glm.dvec3(
            horizontal * glm.sin(self.yaw),
            -horizontal * glm.cos(self.yaw),
            glm.sin(self.pitch),
        )

    def view_direction(self) -> glm.dvec3:
        """Unit vector pointing from the camera into the scene."""
        return -self.eye_direction()

    def view_matrix(self, target: Point3D) -> glm.dmat4:
        """World -> camera space. Orthographic, so the eye distance is irrelevant."""
        center = glm.dvec3(*target)
        return glm.lookAt(center + self.eye_direction(), center, _WORLD_UP)

    def projection_matrix(
        self, view_points: np.ndarray, area: pygame.Rect
    ) -> Optional[glm.mat4]:
        """Orthographic projection fitting ``view_points`` (camera space) in ``area``.

        Zoom and pan (in pixels) are applied by shrinking and shifting the
        visible window, exactly like a 2D camera over the projected plan.
        """
        low = view_points[:, :2].min(axis=0)
        high = view_points[:, :2].max(axis=0)
        size = high - low
        if np.any(size <= 0):
            return None

        pixels_per_metre = min(
            (area.width - 2 * _MARGIN) / size[0],
            (area.height - 2 * _MARGIN) / size[1],
        ) * self.zoom
        center_x = (low[0] + high[0]) / 2 - self.pan_x / pixels_per_metre
        center_y = (low[1] + high[1]) / 2 + self.pan_y / pixels_per_metre
        half_width = area.width / 2 / pixels_per_metre
        half_height = area.height / 2 / pixels_per_metre
        return glm.ortho(
            float(center_x - half_width),
            float(center_x + half_width),
            float(center_y - half_height),
            float(center_y + half_height),
            -1.0,
            1.0,
        )

    def project_points(
        self,
        points: Sequence[Point3D],
        target: Point3D,
        area: pygame.Rect,
        fit_count: Optional[int] = None,
    ) -> List[ScreenPoint]:
        """Project world points to (screen x, screen y, depth).

        The view is scaled so that the first ``fit_count`` points (all of
        them by default) fill ``area``; the remaining points use that scale.
        Larger depth means farther from the camera.
        """
        if area.width <= 2 * _MARGIN or area.height <= 2 * _MARGIN or not points:
            return []
        count = len(points) if fit_count is None else fit_count
        if count <= 0:
            return []

        world = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        homogeneous = np.hstack((world, np.ones((len(world), 1))))
        view = np.array(self.view_matrix(target), dtype=np.float64)
        camera_space = homogeneous @ view.T

        projection = self.projection_matrix(camera_space[:count], area)
        if projection is None:
            return []
        clip = camera_space @ np.array(projection, dtype=np.float64).T

        # Normalised device coordinates (-1..1) -> pixels; screen y grows down.
        screen_x = np.rint(area.centerx + clip[:, 0] * area.width / 2)
        screen_y = np.rint(area.centery - clip[:, 1] * area.height / 2)
        depth = -camera_space[:, 2]  # the camera looks down its -Z axis
        return list(
            zip(
                screen_x.astype(int).tolist(),
                screen_y.astype(int).tolist(),
                depth.tolist(),
            )
        )
