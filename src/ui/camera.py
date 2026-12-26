"""Orbit camera: view matrix and orthographic projection (PyGLM + NumPy).

World coordinates are metres with Z pointing up; the floor is at z = 0.

The rendering pipeline for a point is the classic one:

    world point --(view matrix)--> camera space
                --(projection matrix)--> normalised device coordinates (-1..1)
                --(viewport)--> screen pixels

The camera orbits around a target point (the centre of the room). Its
position is described by two angles: ``yaw`` (rotation around the vertical
Z axis) and ``pitch`` (how far above the floor plane it looks from). The
projection is orthographic (no perspective), so parallel lines stay
parallel and the room keeps its proportions at any distance.
"""

from math import pi, radians
from typing import List, Optional, Sequence, Tuple

import glm
import numpy as np
import pygame


# A point in world space: (x, y, z) in metres.
Point3D = Tuple[float, float, float]
# A projected point: (screen x, screen y) in pixels plus its depth.
ScreenPoint = Tuple[int, int, float]

_WORLD_UP = glm.dvec3(0.0, 0.0, 1.0)  # Z is "up" in the world
_MARGIN = 36  # empty pixels kept around the room when fitting it in the view


class OrbitCamera:
    """Camera that orbits around the room, with zoom and pan.

    Attributes:
        yaw: Rotation around the vertical axis, in radians.
        pitch: Elevation angle above the floor, in radians (12-82 degrees,
            so the camera always looks at the room from above).
        zoom: Scale factor (1.0 = the room fits the view).
        pan_x, pan_y: Screen offset of the view, in pixels.
    """

    def __init__(self) -> None:
        # Matrices of the last :meth:`project_points` call (view, projection
        # and the screen area), reused to project the furniture with the
        # same fit and to turn mouse positions back into floor points.
        self._last_view: Optional[np.ndarray] = None
        self._last_projection: Optional[np.ndarray] = None
        self._last_area: Optional[pygame.Rect] = None
        self.reset()

    def reset(self) -> None:
        """Go back to the initial view (diagonal, from above, no zoom/pan)."""
        self.yaw = radians(45)
        self.pitch = radians(38)
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0

    def orbit(self, dx: float, dy: float) -> None:
        """Rotate the camera by a mouse movement of ``(dx, dy)`` pixels.

        Horizontal movement changes the yaw (wrapping around 360 degrees);
        vertical movement changes the pitch, clamped so the camera can
        neither go below the floor nor look straight down.
        """
        self.yaw = (self.yaw + dx * 0.01) % (2 * pi)
        self.pitch = min(radians(82), max(radians(12), self.pitch + dy * 0.01))

    def pan(self, dx: float, dy: float) -> None:
        """Move the view by a mouse movement of ``(dx, dy)`` pixels."""
        self.pan_x += dx
        self.pan_y += dy

    def zoom_by(self, steps: int) -> None:
        """Zoom in (positive ``steps``) or out (negative), 12% per step.

        The zoom is kept between 0.35x and 4x.
        """
        steps = max(-8, min(8, steps))  # ignore huge jumps from fast wheels
        self.zoom = min(4.0, max(0.35, self.zoom * 1.12**steps))

    def eye_direction(self) -> glm.dvec3:
        """Unit vector pointing from the target towards the camera.

        Spherical coordinates: ``cos(pitch)`` is the horizontal part, split
        into x / y by the yaw, and ``sin(pitch)`` is the vertical part.
        """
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
        """World -> camera space. Orthographic, so the eye distance is irrelevant.

        ``lookAt`` builds the matrix that places the camera at
        ``target + eye_direction`` looking at ``target``. In camera space
        the camera looks down its -Z axis, X points right and Y points up.
        """
        center = glm.dvec3(*target)
        return glm.lookAt(center + self.eye_direction(), center, _WORLD_UP)

    def projection_matrix(
        self, view_points: np.ndarray, area: pygame.Rect
    ) -> Optional[glm.mat4]:
        """Orthographic projection fitting ``view_points`` (camera space) in ``area``.

        Zoom and pan (in pixels) are applied by shrinking and shifting the
        visible window, exactly like a 2D camera over the projected plan.

        Returns ``None`` if the points have no width or height on screen.
        """
        # Bounding box of the points as seen by the camera (x / y only).
        low = view_points[:, :2].min(axis=0)
        high = view_points[:, :2].max(axis=0)
        size = high - low
        if np.any(size <= 0):
            return None

        # Largest scale at which the box fits in the area (minus margins),
        # in both directions, then multiplied by the user's zoom.
        pixels_per_metre = min(
            (area.width - 2 * _MARGIN) / size[0],
            (area.height - 2 * _MARGIN) / size[1],
        ) * self.zoom
        # Centre of the visible window, shifted by the pan (converted from
        # pixels to metres). Screen y grows downwards, hence the "+".
        center_x = (low[0] + high[0]) / 2 - self.pan_x / pixels_per_metre
        center_y = (low[1] + high[1]) / 2 + self.pan_y / pixels_per_metre
        # Half the size of the visible window, in metres.
        half_width = area.width / 2 / pixels_per_metre
        half_height = area.height / 2 / pixels_per_metre
        # ortho(left, right, bottom, top, near, far) maps that window to
        # -1..1. Depth is not used for clipping, so near / far do not matter.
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

        Returns an empty list when nothing can be drawn (area too small,
        no points, or the points collapse to a line).
        """
        self._last_projection = None  # stays None if nothing can be drawn
        if area.width <= 2 * _MARGIN or area.height <= 2 * _MARGIN or not points:
            return []
        count = len(points) if fit_count is None else fit_count
        if count <= 0:
            return []

        # Homogeneous coordinates: (x, y, z, 1), so that 4x4 matrices can
        # also apply translations. Points are rows, so ``p @ M.T`` is the
        # same as ``M @ p`` for each point.
        world = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        homogeneous = np.hstack((world, np.ones((len(world), 1))))
        view = np.array(self.view_matrix(target), dtype=np.float64)
        camera_space = homogeneous @ view.T

        projection = self.projection_matrix(camera_space[:count], area)
        if projection is None:
            return []
        projection_array = np.array(projection, dtype=np.float64)
        self._last_view = view
        self._last_projection = projection_array
        self._last_area = pygame.Rect(area)
        clip = camera_space @ projection_array.T
        # (Orthographic projection keeps w = 1, so no perspective divide.)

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

    def fit(self, points: Sequence[Point3D], target: Point3D, area: pygame.Rect) -> bool:
        """Fit ``points`` in ``area`` (see :meth:`project_points`) and keep
        the matrices for drawing and picking; ``False`` if nothing fits."""
        return bool(self.project_points(points, target, area))

    def gl_matrices(
        self, depth_range: float = 1000.0
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """``(view, projection)`` of the last fit, for the GPU.

        The same matrices as the picking uses, except that the projection
        keeps every depth within ``depth_range`` metres of the target
        (camera-space z from ``-depth_range`` to ``+depth_range``) instead
        of -1..1, so the depth buffer does not clip the room. Only the
        third row changes, so x and y (what is picked) are identical.
        Returns ``None`` before the first successful fit.
        """
        if self._last_projection is None:
            return None
        projection = self._last_projection.copy()
        # ortho(near = -d, far = d): z_ndc = -z / d.
        projection[2, :] = (0.0, 0.0, -1.0 / depth_range, 0.0)
        return self._last_view, projection

    def project_array(
        self, points: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Project ``(N, 3)`` world points with the last :meth:`project_points` fit.

        Faster than :meth:`project_points` for many points (no Python
        lists). Returns ``(screen_xy, depth)``: an ``(N, 2)`` array of pixel
        coordinates and an ``(N,)`` array of depths, or ``None`` if nothing
        has been projected yet.
        """
        if self._last_projection is None:
            return None
        area = self._last_area
        homogeneous = np.hstack((points, np.ones((len(points), 1))))
        camera_space = homogeneous @ self._last_view.T
        clip = camera_space @ self._last_projection.T
        screen = np.empty((len(points), 2))
        screen[:, 0] = area.centerx + clip[:, 0] * area.width / 2
        screen[:, 1] = area.centery - clip[:, 1] * area.height / 2
        return screen, -camera_space[:, 2]

    def screen_to_floor(self, pos: Tuple[int, int]) -> Optional[Tuple[float, float]]:
        """World point ``(x, y)`` on the floor (z = 0) under a screen pixel.

        The pixel is turned back into normalised device coordinates and
        un-projected at two depths; the line through those two world
        points is the "mouse ray", which is intersected with the floor.
        Returns ``None`` if nothing has been projected yet.
        """
        if self._last_projection is None:
            return None
        area = self._last_area
        ndc_x = (pos[0] - area.centerx) / (area.width / 2)
        ndc_y = (area.centery - pos[1]) / (area.height / 2)
        inverse = np.linalg.inv(self._last_projection @ self._last_view)
        near = inverse @ (ndc_x, ndc_y, -1.0, 1.0)
        far = inverse @ (ndc_x, ndc_y, 1.0, 1.0)
        direction = far[:3] - near[:3]
        if abs(direction[2]) < 1e-12:
            return None  # the ray is parallel to the floor
        t = -near[2] / direction[2]
        point = near[:3] + t * direction
        return float(point[0]), float(point[1])
