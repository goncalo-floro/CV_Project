"""3D room geometry projection and drawing helpers.

The room is drawn with Pygame's 2D primitives (polygons and lines), so the
3D part is done by hand:

1. Every face of the room (wall sides, wall tops, opening reveals, door
   leaves, window glass) is described as a :class:`_Panel`: a flat quad
   whose corners are indices into a shared list of 3D points
   (:class:`_Scene`).
2. All the points are projected to the screen in a single call to
   :meth:`OrbitCamera.project_points`.
3. The floor (always the farthest thing) is drawn first; then faces that
   look away from the camera are discarded (back-face culling) and the rest
   are drawn from the farthest to the nearest (painter's algorithm), so
   nearer faces cover farther ones.
4. Each face colour is shaded by how much it faces a fixed light
   (:func:`_shade_face`).
5. Furniture triangles (:class:`FurnitureView`) are projected with NumPy
   and merged into the same back-to-front order as the wall panels.
   Optionally, the walls in front of the camera (and all the interior
   walls) are cut low so the furniture behind them stays visible.
6. Interior walls (partitions between rooms) are blocks centred on their
   line, built with the same code as the outer walls
   (:func:`_add_interior_wall`).

The same geometry and drawing code serve two cameras through a
"projector": :func:`draw_room` (orbit camera, orthographic) and
:func:`draw_room_first_person` (eye height, perspective, with faces cut at
the near plane when they pass behind the eye).
"""

from __future__ import annotations

from dataclasses import replace
from math import ceil, cos, floor, pi, radians, sin, tan
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence, Tuple

import glm
import numpy as np
import pygame

from .camera import OrbitCamera, Point3D


# Works both as ``python src/main.py`` and as ``python -m src.main``.
if __package__ and __package__.startswith("src."):
    from ..room_input import DOOR
    from ..scene.furniture import PlacedFurniture, point_in_polygon
else:
    from room_input import DOOR
    from scene.furniture import PlacedFurniture, point_in_polygon

from .first_person import FIELD_OF_VIEW, NEAR_PLANE, FirstPersonCamera

# Only needed for the type hints, so not imported at run time.
if TYPE_CHECKING:
    from src.room_input.models import InteriorWall, Opening, Point, RoomPlan, Wall


# Colours as (red, green, blue), 0-255, before shading.
FLOOR_COLOR = (64, 83, 102)
FLOOR_GRID_COLOR = (82, 102, 122)
FLOOR_OUTLINE_COLOR = (238, 190, 92)
WALL_COLOR = (124, 160, 190)
WALL_TOP_COLOR = (176, 196, 214)
CEILING_COLOR = (196, 204, 214)  # first-person view only
EDGE_COLOR = (25, 32, 42)
DOOR_COLOR = (166, 112, 70)
DOOR_SWING_COLOR = (196, 160, 118)
WINDOW_FRAME_COLOR = (228, 234, 242)
GLASS_COLOR = (150, 205, 240)
GLASS_ALPHA = 85  # glass opacity, 0 (invisible) - 255 (opaque)

GRID_SPACING = 1.0  # distance between floor grid lines, in metres
CUT_WALL_HEIGHT = 0.3  # height of the walls cut away in front of the camera
# A wall can stay full height only if its interior normal points at least
# this much towards the camera (cosine of the angle, horizontally).
_FACING_CAMERA = 0.3
# Walls are split into narrow vertical strips so that the painter's
# algorithm (sorting faces by depth) stays correct in concave rooms.
_STRIP_WIDTH = 0.5
_DOOR_SWING_STEPS = 12  # number of straight pieces in the door swing arc
_OUTLINE_INSET = 0.03  # the yellow floor outline is drawn 3 cm inside the walls
_TOLERANCE = 1e-6
# Direction *towards* the light (from above, slightly to one side).
_LIGHT_DIRECTION = glm.normalize(glm.dvec3(-0.45, -0.55, 0.7))
_Color = Tuple[int, int, int]
_Edge = Tuple[int, int]  # pair of point indices joined by a line
# point(distance along the wall, height) -> index of a new scene point.
_PointAt = Callable[[float, float], int]


class _Scene:
    """World-space points shared by every face, projected in one call."""

    def __init__(self) -> None:
        self.points: List[Point3D] = []

    def add(self, point: Point3D) -> int:
        """Store a point and return its index (used to refer to it later)."""
        self.points.append(point)
        return len(self.points) - 1


class _Panel:
    """A planar quad sorted by depth and drawn with the painter's algorithm.

    Args:
        corners: Indices (into the scene points) of the polygon corners.
        color: Base colour, shaded when drawn (unless translucent).
        edges: Pairs of point indices drawn as outline lines on top. Only
            the "real" edges are listed, so the strips a wall is split into
            do not show seams between them.
        edge_color, edge_width: Style of those lines.
        alpha: Opacity for translucent panels (glass); ``None`` = opaque.
        normal: Outward normal, for back-face culling.
    """

    def __init__(
        self,
        corners: Sequence[int],
        color: _Color,
        edges: Sequence[_Edge] = (),
        edge_color: _Color = EDGE_COLOR,
        edge_width: int = 2,
        alpha: Optional[int] = None,
        normal: Optional[Point3D] = None,
        lit_as: Optional[Point3D] = None,
        depth_bias: float = 0.0,
    ) -> None:
        self.corners = list(corners)
        # Normal used for the shading instead of the face's own one.
        self.lit_as = lit_as
        # Metres moved towards the camera when sorting (breaks ties).
        self.depth_bias = depth_bias
        self.color = color
        self.edges = list(edges)
        self.edge_color = edge_color
        self.edge_width = edge_width
        self.alpha = alpha
        # Outward normal of one side of a solid; None means double-sided.
        self.normal = normal
        # Shaded fill colour, computed on the first draw: the light is fixed
        # and so are the panel's points, so it never changes.
        self._shaded: Optional[_Color] = None
        self._centre: Optional[Point3D] = None  # also fixed, computed when needed

    def centre(self, world_points: List[Point3D]) -> Point3D:
        """Average of the corners (cached)."""
        if self._centre is None:
            n = len(self.corners)
            self._centre = tuple(
                sum(world_points[index][axis] for index in self.corners) / n
                for axis in range(3)
            )
        return self._centre

    def _shade(self, world_points: List[Point3D]) -> _Color:
        """Fill colour lit by its own orientation, or by ``lit_as``."""
        if self.lit_as is not None:
            brightness = 0.48 + 0.52 * abs(glm.dot(glm.dvec3(self.lit_as), _LIGHT_DIRECTION))
            return tuple(round(channel * brightness) for channel in self.color)
        return _shade_face(self.color, [world_points[index] for index in self.corners])

    def faces_camera(self, view_direction: Point3D) -> bool:
        """Back-face culling test.

        A face is visible when its normal points against the viewing
        direction (negative dot product). Double-sided panels (no normal)
        are always visible.
        """
        return (
            self.normal is None
            or glm.dot(glm.dvec3(self.normal), view_direction) < 0
        )

    def draw(
        self,
        screen: pygame.Surface,
        projector: _Projector,
        world_points: List[Point3D],
        clip: Optional[List[Tuple[int, int]]] = None,
    ) -> None:
        """Fill the polygon (shaded or translucent) and draw its edges.

        With ``clip`` (a convex screen polygon), only the part inside it
        is drawn.
        """
        vertices = projector.polygon(self.corners)
        if clip is not None and len(vertices) >= 3:
            vertices = _clip_polygon(vertices, clip)
        if len(vertices) < 3:
            pass  # clipped away entirely; edges are clipped below as well
        elif self.alpha is None:
            if self._shaded is None:
                self._shaded = self._shade(world_points)
            pygame.draw.polygon(screen, self._shaded, vertices)
        else:
            _draw_translucent(screen, self.color, self.alpha, vertices)
        for first, second in self.edges:
            segment = projector.segment(first, second)
            if segment is None:
                continue
            start, end = segment
            if clip is not None:
                segment = _clip_segment(start, end, clip)
                if segment is None:
                    continue
                start, end = segment
            pygame.draw.line(screen, self.edge_color, start, end, self.edge_width)


class _OpeningGroup:
    """The inside of one door / window hole, drawn as a single unit.

    The reveals (the faces of the hole through the wall thickness) are
    split at mid-thickness, where the glass is. Drawn in this order, from
    the camera's point of view: the far half of the reveals, the glass and
    its frame, the near half. Everything is clipped to the outline of the
    hole on the wall face that looks at the camera: the inside of the hole
    can only be seen through that opening, so anything outside it (a frame
    corner, a reveal edge) would be "inside the wall".

    Sorting these pieces one by one with the rest of the scene does not
    work on walls seen at an angle: the strips of the same wall next to
    the hole can be nearer or farther than the glass depending on where
    they are along the wall, and frame lines then show over the wall.
    """

    def __init__(
        self,
        interior_normal: Point3D,
        inner_halves: List[_Panel],
        outer_halves: List[_Panel],
        inner_hole: List[int],
        outer_hole: List[int],
        open_top: bool,
    ) -> None:
        self.interior_normal = interior_normal
        self.inner_halves = inner_halves  # interior face -> mid-thickness
        self.outer_halves = outer_halves  # mid-thickness -> exterior face
        self.inner_hole = inner_hole  # hole outline on the interior face
        self.outer_hole = outer_hole  # hole outline on the exterior face
        # A hole reaching the top of a cut wall is an open notch: it can be
        # seen from above as well, so it is not clipped.
        self.open_top = open_top
        self.pane: Optional[_Panel] = None  # window glass, if any

    def ground_points(self) -> List[int]:
        return self.inner_hole + self.outer_hole

    def draw(
        self,
        screen: pygame.Surface,
        projector: _Projector,
        world_points: List[Point3D],
    ) -> None:
        view = projector.view_vector(self.ground_points(), world_points)
        interior_visible = glm.dot(glm.dvec3(self.interior_normal), view) < 0
        if interior_visible:
            near, far, hole = self.inner_halves, self.outer_halves, self.inner_hole
        else:
            near, far, hole = self.outer_halves, self.inner_halves, self.outer_hole
        clip = None
        if not self.open_top:
            clip = projector.polygon(hole)
            if len(clip) < 3:
                return  # the hole is behind the camera: nothing to see in it
        parts = far + ([self.pane] if self.pane is not None else []) + near
        for panel in parts:
            if panel.faces_camera(projector.view_from(panel.centre(world_points))):
                panel.draw(screen, projector, world_points, clip)


def _clip_polygon(
    polygon: List[Tuple[float, float]], clip: List[Tuple[float, float]]
) -> List[Tuple[int, int]]:
    """Sutherland-Hodgman: part of ``polygon`` inside the convex ``clip``.

    The polygon is cut by the line of each clip edge in turn, keeping the
    side where the clip polygon is (works for either winding).
    """
    sign = 1.0 if _signed_area(clip) >= 0 else -1.0
    output = list(polygon)
    for a, b in zip(clip, clip[1:] + clip[:1]):
        if not output:
            break

        def side(p):
            return sign * ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))

        current, output = output, []
        for p, q in zip(current, current[1:] + current[:1]):
            sp, sq = side(p), side(q)
            if sp >= 0:
                output.append(p)
            if (sp >= 0) != (sq >= 0):
                t = sp / (sp - sq)
                output.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return [(round(x), round(y)) for x, y in output]


def _clip_segment(start, end, clip):
    """Cyrus-Beck: part of segment ``start``-``end`` inside convex ``clip``,
    or ``None`` if it is entirely outside."""
    sign = 1.0 if _signed_area(clip) >= 0 else -1.0
    t_low, t_high = 0.0, 1.0
    dx, dy = end[0] - start[0], end[1] - start[1]
    for a, b in zip(clip, clip[1:] + clip[:1]):
        # side(p) = sign * cross(b - a, p - a) >= 0 inside; linear in t.
        ex, ey = b[0] - a[0], b[1] - a[1]
        at_start = sign * (ex * (start[1] - a[1]) - ey * (start[0] - a[0]))
        change = sign * (ex * dy - ey * dx)
        if abs(change) < 1e-12:
            if at_start < 0:
                return None  # parallel to this edge and outside it
            continue
        t = -at_start / change
        if change > 0:
            t_low = max(t_low, t)
        else:
            t_high = min(t_high, t)
        if t_low > t_high:
            return None
    return (
        (round(start[0] + t_low * dx), round(start[1] + t_low * dy)),
        (round(start[0] + t_high * dx), round(start[1] + t_high * dy)),
    )


def _signed_area(polygon) -> float:
    return sum(
        a[0] * b[1] - b[0] * a[1] for a, b in zip(polygon, polygon[1:] + polygon[:1])
    )


def draw_room(
    screen: pygame.Surface,
    room: RoomPlan,
    area: pygame.Rect,
    camera: OrbitCamera,
    furniture: Sequence[FurnitureView] = (),
    cut_walls: bool = False,
    player: Optional[PlayerView] = None,
) -> None:
    """Draw the room in 3D inside ``area`` of ``screen``, seen by ``camera``.

    ``furniture`` lists the pieces to draw with the room (placed ones and
    the one being dragged), each with its highlight style. With
    ``cut_walls`` the walls facing the camera are drawn only
    :data:`CUT_WALL_HEIGHT` tall. ``player`` is the person's circle, drawn
    on the floor.
    """
    wall_height = room.wall_height
    if wall_height <= 0 or area.width <= 0 or area.height <= 0:
        return

    # Cutaway: walls that would hide part of the room are cut low (see
    # _cut_walls), so they do not cover the floor and the furniture.
    cut = _cut_walls(room, camera) if cut_walls else [False] * len(room.walls)
    geometry = _cached_room(room, tuple(cut), cut_interior=cut_walls)

    # The camera orbits around the centre of the room's bounding box, at
    # half the wall height, and fits the outside corners of the walls.
    outer_vertices = room.outer_vertices
    min_x = min(x for x, _ in outer_vertices)
    max_x = max(x for x, _ in outer_vertices)
    min_y = min(y for _, y in outer_vertices)
    max_y = max(y for _, y in outer_vertices)
    target = ((min_x + max_x) / 2, (min_y + max_y) / 2, wall_height / 2)
    projector = _OrthoProjector(camera, geometry, area, target)
    if not projector.ok:
        return

    def footprints() -> None:
        # Footprints (collision boxes) and the person, on the floor, under
        # the furniture.
        for view in furniture:
            if view.outline_color is not None:
                _draw_footprint(screen, camera, view)
        if player is not None:
            _draw_player(screen, camera, player)

    _draw_scene(screen, geometry, projector, furniture, after_floor=footprints)

    # The selected piece's box is drawn last, over everything, so it can be
    # seen even behind a wall.
    for view in furniture:
        if view.box_color is not None:
            _draw_box(screen, camera, view)


def draw_room_first_person(
    screen: pygame.Surface,
    room: RoomPlan,
    area: pygame.Rect,
    camera: FirstPersonCamera,
    furniture: Sequence[FurnitureView] = (),
) -> None:
    """Draw the room from the eyes of a person standing in it (perspective).

    Same geometry and painter's algorithm as :func:`draw_room`, with full
    height walls and a ceiling. Faces partly behind the eye are cut at the
    near plane (see :class:`_PerspectiveProjector`).
    """
    if room.wall_height <= 0 or area.width <= 0 or area.height <= 0:
        return
    geometry = _cached_room(room, (False,) * len(room.walls), ceiling=True)
    projector = _PerspectiveProjector(camera, geometry.scene.points, area)
    if projector.ok:
        visibility = _Visibility(room, camera.eye)
        _draw_scene(screen, geometry, projector, furniture, visibility=visibility)


class _Visibility:
    """What the eye can see on the floor plan (occlusion culling).

    Every wall goes from the floor to the ceiling, so whether something is
    hidden behind a wall can be decided in 2D, on the floor plan: rays are
    cast from the eye in every direction and each one stops at the first
    solid piece of wall it meets (doors and windows let it through). A face
    is hidden when, along every ray towards it, a wall comes first. Faces
    hidden this way are not drawn at all; with many rooms that is most of
    them, which keeps the first-person view fast.
    """

    _RAYS = 1440  # one every 0.25 degrees
    _MARGIN = 0.6  # metres: faces this close behind a wall are still drawn

    def __init__(self, room: RoomPlan, eye: Point3D) -> None:
        self.eye = np.array(eye[:2], dtype=np.float64)
        starts, ends = _occluders(room)
        angles = np.linspace(-pi, pi, self._RAYS, endpoint=False)
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        self.distances = _ray_distances(self.eye, directions, starts, ends)

    def hidden(self, ground: np.ndarray) -> np.ndarray:
        """Which faces are hidden; ``ground`` is (N, K, 2): the floor plan
        position of the K corners of each of the N faces."""
        if len(ground) == 0:
            return np.zeros(0, dtype=bool)
        offsets = ground - self.eye
        # Nearest distance, approximated by the corners and edge midpoints.
        midpoints = (offsets + np.roll(offsets, -1, axis=1)) / 2
        near = np.minimum(
            np.linalg.norm(offsets, axis=2).min(axis=1),
            np.linalg.norm(midpoints, axis=2).min(axis=1),
        )
        # Angular span of each face around the eye, measured from the
        # direction of its first corner so it does not wrap around +-pi.
        angles = np.arctan2(offsets[..., 1], offsets[..., 0])
        relative = (angles - angles[:, :1] + pi) % (2 * pi) - pi
        low = angles[:, 0] + relative.min(axis=1)
        high = angles[:, 0] + relative.max(axis=1)
        step = 2 * pi / self._RAYS
        first = np.floor((low + pi) / step).astype(np.int64) - 1
        last = np.ceil((high + pi) / step).astype(np.int64) + 1
        # Farthest a ray in that span gets (indices wrap around the circle).
        count = self._RAYS
        reach = np.empty(len(ground))
        distances = self.distances
        for index, (a, b) in enumerate(zip(first.tolist(), last.tolist())):
            if b - a >= count:
                reach[index] = np.inf
            elif a >= 0 and b < count:
                reach[index] = distances[a : b + 1].max()
            else:
                reach[index] = distances[np.arange(a, b + 1) % count].max()
        wide = (high - low) > pi * 0.9  # around the eye: keep
        return (reach < near - self._MARGIN) & ~wide & (near > self._MARGIN)


# id(room) -> (room, (starts, ends)) of the solid wall segments.
_OCCLUDER_CACHE: dict = {}


def _occluders(room: RoomPlan) -> Tuple[np.ndarray, np.ndarray]:
    """Floor plan segments of the walls that block the view.

    The outer walls are their interior face; interior walls their centre
    line. Door and window holes are left out (one can see through them).
    """
    cached = _OCCLUDER_CACHE.get(id(room))
    if cached is not None and cached[0] is room:
        return cached[1]
    starts, ends = [], []

    def solid(wall, openings, length) -> None:
        position = 0.0
        for opening in sorted(openings, key=lambda o: o.start):
            if opening.start > position:
                starts.append(wall.point_at(position))
                ends.append(wall.point_at(opening.start))
            position = max(position, opening.end)
        if length > position:
            starts.append(wall.point_at(position))
            ends.append(wall.point_at(length))

    for index, wall in enumerate(room.walls):
        solid(wall, room.openings_on(index), wall.length)
    for partition in room.interior_walls:
        solid(partition, partition.openings, partition.length)
    result = (
        np.array(starts, dtype=np.float64).reshape(-1, 2),
        np.array(ends, dtype=np.float64).reshape(-1, 2),
    )
    _OCCLUDER_CACHE.clear()
    _OCCLUDER_CACHE[id(room)] = (room, result)
    return result


def _ray_distances(
    eye: np.ndarray, directions: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> np.ndarray:
    """Distance from ``eye`` along each direction to the first segment hit
    (infinite if none), for all rays and segments at once.

    A point on ray r is ``eye + t * d``; on segment s it is ``a + u * (b - a)``.
    They meet where both are equal; solving with cross products gives
    ``t = cross(a - eye, b - a) / cross(d, b - a)`` and
    ``u = cross(a - eye, d) / cross(d, b - a)``. Hits need t > 0 and 0 <= u <= 1.
    """
    if len(starts) == 0:
        return np.full(len(directions), np.inf)
    edge = ends - starts  # (S, 2)
    to_start = starts - eye  # (S, 2)
    dx, dy = directions[:, 0:1], directions[:, 1:2]  # (R, 1)
    denominator = dx * edge[:, 1] - dy * edge[:, 0]  # (R, S)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (to_start[:, 0] * edge[:, 1] - to_start[:, 1] * edge[:, 0]) / denominator
        u = (to_start[:, 0] * dy - to_start[:, 1] * dx) / denominator
    hit = (np.abs(denominator) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
    return np.where(hit, t, np.inf).min(axis=1)


class _RoomGeometry:
    """World-space description of the room, ready to be projected.

    Attributes:
        scene: All the 3D points.
        fit_count: The first ``fit_count`` points (outside corners of the
            walls) decide the orbit camera's zoom.
        floor_ids, ceiling_ids, outline_ids: Point indices of the floor,
            the ceiling (empty if not drawn) and the yellow floor outline.
        floor_lines: ``(point indices, colour, width)`` polylines on the floor.
        panels: Every flat face (walls, tops, door leaves, ...).
        opening_groups: The insides of the door / window holes.
    """

    def __init__(self) -> None:
        self.scene = _Scene()
        self.fit_count = 0
        self.floor_ids: List[int] = []
        self.ceiling_ids: List[int] = []
        self.outline_ids: List[int] = []
        self.floor_lines: List[Tuple[List[int], _Color, int]] = []
        self.panels: List[_Panel] = []
        self.opening_groups: List[_OpeningGroup] = []
        self._panel_ground: Optional[np.ndarray] = None
        self._group_ground: Optional[np.ndarray] = None

    def panel_ground(self) -> np.ndarray:
        """(N, 4, 2) floor plan position of the corners of every panel."""
        if self._panel_ground is None:
            self._panel_ground = self._ground([p.corners for p in self.panels])
        return self._panel_ground

    def group_ground(self) -> np.ndarray:
        """(N, 8, 2) floor plan position of the hole corners of every opening."""
        if self._group_ground is None:
            self._group_ground = self._ground(
                [g.ground_points() for g in self.opening_groups]
            )
        return self._group_ground

    def _ground(self, corner_lists: List[List[int]]) -> np.ndarray:
        if not corner_lists:
            return np.zeros((0, 4, 2))
        points = np.asarray(self.scene.points, dtype=np.float64)[:, :2]
        return points[np.array(corner_lists)]


# Built geometries: (room, cut, ceiling, cut_interior) -> _RoomGeometry.
# The geometry only depends on these, so it is built once and reused every
# frame (with many walls, building it took as long as drawing it). A few
# entries cover both views and the cut patterns met while orbiting.
_GEOMETRY_CACHE: "dict" = {}
_GEOMETRY_CACHE_SIZE = 8


def _cached_room(
    room: RoomPlan,
    cut: Tuple[bool, ...],
    ceiling: bool = False,
    cut_interior: bool = False,
) -> _RoomGeometry:
    """:func:`_build_room`, reusing the result for the same arguments."""
    key = (id(room), cut, ceiling, cut_interior)
    cached = _GEOMETRY_CACHE.get(key)
    if cached is not None and cached[0] is room:
        return cached[1]
    geometry = _build_room(room, cut, ceiling, cut_interior)
    if len(_GEOMETRY_CACHE) >= _GEOMETRY_CACHE_SIZE:
        _GEOMETRY_CACHE.pop(next(iter(_GEOMETRY_CACHE)))  # oldest entry
    _GEOMETRY_CACHE[key] = (room, geometry)
    return geometry


def _build_room(
    room: RoomPlan,
    cut: Sequence[bool],
    ceiling: bool = False,
    cut_interior: bool = False,
) -> _RoomGeometry:
    """Build every face of the room; walls with ``cut[i]`` are cut low,
    and all the interior walls too with ``cut_interior``."""
    geometry = _RoomGeometry()
    scene = geometry.scene
    wall_height = room.wall_height
    # The outside corners of the walls come first: they decide the camera fit.
    for height in (0.0, wall_height):
        for x, y in room.outer_vertices:
            scene.add((x, y, height))
    geometry.fit_count = len(scene.points)
    geometry.floor_ids = [scene.add((x, y, 0.0)) for x, y in room.vertices]
    if ceiling:
        geometry.ceiling_ids = [scene.add((x, y, wall_height)) for x, y in room.vertices]
    geometry.outline_ids = [
        scene.add((x, y, 0.0)) for x, y in _inset_outline(room, _OUTLINE_INSET)
    ]

    # Lines lying on the floor, drawn right after the floor, before any wall.
    for start, end in floor_grid(room):
        geometry.floor_lines.append(
            ([scene.add((*start, 0.0)), scene.add((*end, 0.0))], FLOOR_GRID_COLOR, 1)
        )

    heights = [
        min(wall_height, CUT_WALL_HEIGHT) if is_cut else wall_height for is_cut in cut
    ]
    for index, wall in enumerate(room.walls):
        height = heights[index]
        openings = _clip_openings(room.openings_on(index), height)
        normal = room.interior_normal(index)
        wall_panels, groups = _wall_solid(scene, room, index, openings, height)
        geometry.panels.extend(wall_panels)
        geometry.opening_groups.extend(groups)
        # Where a cut wall meets a full one, close the end of the full one
        # with a cut section (same colour as the wall tops).
        previous = heights[index - 1]
        if previous != height:
            geometry.panels.append(
                _corner_cap(scene, room, index, min(previous, height), wall_height)
            )
        # The door swing is always drawn on the floor; door leaves and glass
        # only on full walls (on a cut wall they would be stumps 30 cm tall,
        # so only the gap in the wall shows where the opening is).
        for opening in room.openings_on(index):
            if opening.kind == DOOR:
                geometry.floor_lines.append(
                    (_door_swing(scene, wall, opening, normal), DOOR_SWING_COLOR, 1)
                )
        if cut[index]:
            continue
        for position, opening in enumerate(openings):
            if opening.kind == DOOR:
                geometry.panels.append(_door_leaf(scene, wall, opening, normal))
                continue
            pane = _window_pane(scene, wall, opening, normal, room.wall_thickness)
            if groups:
                groups[position].pane = pane  # drawn inside its hole
            else:
                geometry.panels.append(pane)  # paper-thin wall: no hole to draw in

    # Interior walls: in the cutaway they are all cut low (they would hide
    # the rooms behind them), else full height.
    interior_height = min(wall_height, CUT_WALL_HEIGHT) if cut_interior else wall_height
    joins = _interior_joins(room)
    for index, partition in enumerate(room.interior_walls):
        (start_joined, start_extra), (end_joined, end_extra) = joins[index]
        _add_interior_wall(
            geometry,
            _lengthened(partition, start_extra, end_extra),
            interior_height,
            (start_joined, end_joined),
            not cut_interior,
        )
    return geometry


def _add_interior_wall(
    geometry: _RoomGeometry,
    partition: InteriorWall,
    height: float,
    joined: Tuple[bool, bool],
    full: bool,
) -> None:
    """Add one interior wall (a block centred on its line) to ``geometry``.

    ``joined`` tells, for its start and end, whether it runs into another
    wall there; free ends get an end face. ``full`` adds the door leaves
    and the window glass (not drawn when the walls are cut low).
    """
    scene = geometry.scene
    face = partition.side(1.0)  # the side along the wall's normal
    normal = partition.normal
    openings = _clip_openings(partition.openings, height)
    panels, groups = _block_solid(
        scene,
        face,
        normal,
        partition.thickness,
        openings,
        height,
        0.0,
        partition.length,
    )
    geometry.panels.extend(panels)
    geometry.opening_groups.extend(groups)

    # End faces, between the two sides (only where nothing covers them).
    nx, ny = normal
    dx, dy = partition.direction
    for distance, sign, is_joined in (
        (0.0, -1.0, joined[0]),
        (partition.length, 1.0, joined[1]),
    ):
        if is_joined:
            continue
        x, y = face.point_at(distance)
        bx, by = x - nx * partition.thickness, y - ny * partition.thickness
        corners = [
            scene.add((x, y, 0.0)),
            scene.add((bx, by, 0.0)),
            scene.add((bx, by, height)),
            scene.add((x, y, height)),
        ]
        geometry.panels.append(
            _Panel(
                corners,
                WALL_COLOR,
                list(zip(corners, corners[1:] + corners[:1])),
                normal=(dx * sign, dy * sign, 0.0),
            )
        )

    for opening in partition.doors:
        geometry.floor_lines.append(
            (_door_swing(scene, face, opening, normal), DOOR_SWING_COLOR, 1)
        )
    if not full:
        return
    for position, opening in enumerate(openings):
        if opening.kind == DOOR:
            geometry.panels.append(_door_leaf(scene, face, opening, normal))
        else:
            groups[position].pane = _window_pane(
                scene, face, opening, normal, partition.thickness
            )


def _lengthened(partition: InteriorWall, before: float, after: float) -> InteriorWall:
    """The wall made ``before`` metres longer at its start and ``after`` at
    its end (its openings keep their place)."""
    if before <= 0 and after <= 0:
        return partition
    dx, dy = partition.direction
    return replace(
        partition,
        start=(partition.start[0] - dx * before, partition.start[1] - dy * before),
        end=(partition.end[0] + dx * after, partition.end[1] + dy * after),
        openings=tuple(
            replace(o, start=o.start + before, end=o.end + before)
            for o in partition.openings
        ),
    )


# id(room) -> (room, joins); the joins only depend on the room, which does
# not change between frames, so they are computed once per room.
_JOINS_CACHE: dict = {}
_JOIN_TOLERANCE = 0.02  # metres


def _interior_joins(room: RoomPlan) -> List[Tuple[Tuple[bool, float], Tuple[bool, float]]]:
    """For every interior wall, how its start and its end meet other walls.

    Each end gives ``(joined, extra)``. An end is joined when it touches
    the floor outline (or lies outside it, inside an outer wall) or lies
    within another interior wall; joined ends get no end face (it would be
    hidden inside the other wall and could show through it with the
    painter's algorithm). ``extra`` is how much to lengthen the wall
    there: at an L-shaped corner both centre lines end at the same point,
    which would leave a small square notch on the outside of the corner,
    so the wall is extended by half the other wall's thickness.
    """
    cached = _JOINS_CACHE.get(id(room))
    if cached is not None and cached[0] is room:
        return cached[1]
    outline = np.asarray(room.vertices, dtype=np.float64)
    edges = list(zip(outline, np.roll(outline, -1, axis=0)))
    partitions = room.interior_walls
    lines = [
        (np.array(p.start), np.array(p.end), p.thickness / 2) for p in partitions
    ]

    def join(point: np.ndarray, own: int) -> Tuple[bool, float]:
        if not point_in_polygon(point, outline):
            return True, 0.0
        if any(_point_segment_distance(point, a, b) < _JOIN_TOLERANCE for a, b in edges):
            return True, 0.0
        joined, extra = False, 0.0
        direction = np.array(partitions[own].direction)
        for other, (a, b, half) in enumerate(lines):
            if other == own:
                continue
            if _point_segment_distance(point, a, b) > half + _JOIN_TOLERANCE:
                continue
            joined = True
            # An L corner: near an end of a wall that is not parallel.
            across = abs(float(np.cross(direction, (b - a) / max(np.linalg.norm(b - a), 1e-12))))
            at_end = min(np.linalg.norm(point - a), np.linalg.norm(point - b)) <= half + _JOIN_TOLERANCE
            if at_end and across > 0.5:
                extra = max(extra, half)
        return joined, extra

    joins = [
        (join(lines[i][0], i), join(lines[i][1], i))
        for i in range(len(partitions))
    ]
    _JOINS_CACHE.clear()  # only the current room is worth keeping
    _JOINS_CACHE[id(room)] = (room, joins)
    return joins


def _point_segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Distance from ``point`` to the segment ``ab``."""
    ab = b - a
    t = float(np.clip((point - a) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(point - (a + t * ab)))


def _draw_scene(
    screen: pygame.Surface,
    geometry: _RoomGeometry,
    projector: _Projector,
    furniture: Sequence[FurnitureView],
    after_floor: Optional[Callable[[], None]] = None,
    visibility: Optional[_Visibility] = None,
) -> None:
    """Draw the room with the painter's algorithm, through ``projector``.

    With ``visibility``, faces hidden behind walls are skipped.

    Floor and ceiling first: everything else stands on the floor and below
    the ceiling, so they are always behind it. Then the faces that look at
    the camera (back-face culling), the furniture and the openings, from
    the farthest to the nearest.

    Things are ordered by *where they stand on the floor* (see
    ``_Projector.key``), ignoring height: sorting by the average depth of
    the corners instead lets a tall wall (whose top is close to a camera
    looking from above) jump in front of a low wall stump or a piece of
    furniture that is really in front of it. Each piece of furniture is
    one unit at its centre; its own triangles are drawn in true depth order.
    """
    points = geometry.scene.points
    for ids, color in ((geometry.floor_ids, FLOOR_COLOR), (geometry.ceiling_ids, CEILING_COLOR)):
        if ids:
            vertices = projector.polygon(ids)
            if len(vertices) >= 3:
                shaded = _shade_face(color, [points[index] for index in ids])
                pygame.draw.polygon(screen, shaded, vertices)
    for ids, color, width in geometry.floor_lines:
        for first, second in zip(ids, ids[1:]):
            segment = projector.segment(first, second)
            if segment is not None:
                pygame.draw.line(screen, color, segment[0], segment[1], width)
    # Drawn slightly inside the floor so it never peeks out under the walls.
    outline = geometry.outline_ids
    for first, second in zip(outline, outline[1:] + outline[:1]):
        segment = projector.segment(first, second)
        if segment is not None:
            pygame.draw.line(screen, FLOOR_OUTLINE_COLOR, segment[0], segment[1], 2)
    if after_floor is not None:
        after_floor()

    # Faces entirely out of view are dropped first (cheap), then the ones
    # that look away from the camera.
    if visibility is not None:
        panel_hidden = visibility.hidden(geometry.panel_ground()).tolist()
        group_hidden = visibility.hidden(geometry.group_ground()).tolist()
    else:
        panel_hidden = [False] * len(geometry.panels)
        group_hidden = [False] * len(geometry.opening_groups)
    visible = [
        panel
        for panel, hidden in zip(geometry.panels, panel_hidden)
        if not hidden
        and not projector.culled(panel.corners)
        and panel.faces_camera(projector.view_from(panel.centre(points)))
    ]
    groups = [
        group
        for group, hidden in zip(geometry.opening_groups, group_hidden)
        if not hidden and not projector.culled(group.ground_points())
    ]

    def centre_key(indices: Sequence[int]) -> float:
        x = sum(points[index][0] for index in indices) / len(indices)
        y = sum(points[index][1] for index in indices) / len(indices)
        return projector.key(x, y)

    drawables = []
    for index, panel in enumerate(visible):
        x, y, _ = panel.centre(points)
        drawables.append((projector.key(x, y) - panel.depth_bias, 0, index))
    drawables += [
        (projector.key(view.item.x, view.item.y), 1, index)
        for index, view in enumerate(furniture)
    ]
    drawables += [
        (centre_key(group.ground_points()), 2, index)
        for index, group in enumerate(groups)
    ]
    drawables.sort(key=lambda entry: entry[0], reverse=True)
    for _, kind, index in drawables:
        if kind == 0:
            visible[index].draw(screen, projector, points)
        elif kind == 2:
            groups[index].draw(screen, projector, points)
        else:
            # Opaque triangles in depth order; the glass ones of the piece
            # together on one translucent layer afterwards (one temporary
            # surface per piece instead of one per triangle, which was by
            # far the slowest part of the drawing).
            glass = []
            for vertices, color, alpha in projector.furniture(furniture[index]):
                if alpha >= 255:
                    pygame.draw.polygon(screen, color, vertices)
                else:
                    glass.append((vertices, color, alpha))
            _draw_translucent_batch(screen, glass)


class _Projector:
    """How the scene points reach the screen (interface).

    * ``polygon(indices)``: screen polygon of some scene points (possibly
      cut, or empty if nothing of it is in front of the camera);
    * ``segment(a, b)``: screen segment between two points, or ``None``;
    * ``view_vector(indices, points)``: direction from the camera to those
      points (for back-face culling); ``view_from(centre)`` is the same for
      an already known centre point;
    * ``key(x, y)``: painter's sort key of a floor position (larger =
      farther, drawn first);
    * ``culled(indices)``: whether a convex face with those corners is
      certainly out of view (so it can be skipped);
    * ``furniture(view)``: the projected, shaded triangles of a piece.
    """

    ok = False

    def culled(self, indices) -> bool:
        return False  # the orbit view always fits the whole room


class _OrthoProjector(_Projector):
    """Orbit camera: orthographic, all points projected in one call."""

    def __init__(
        self,
        camera: OrbitCamera,
        geometry: _RoomGeometry,
        area: pygame.Rect,
        target: Point3D,
    ) -> None:
        self.camera = camera
        self.screen_points = camera.project_points(
            geometry.scene.points, target, area, geometry.fit_count
        )
        self.ok = bool(self.screen_points)
        self.view_direction = camera.view_direction()
        ground = np.array((self.view_direction.x, self.view_direction.y))
        self.ground = ground / max(np.linalg.norm(ground), 1e-12)

    def polygon(self, indices):
        return [self.screen_points[index][:2] for index in indices]

    def segment(self, first, second):
        return self.screen_points[first][:2], self.screen_points[second][:2]

    def view_vector(self, indices, points):
        return self.view_direction  # parallel projection: the same everywhere

    def view_from(self, centre):
        return self.view_direction

    def key(self, x, y):
        # Distance along the horizontal viewing direction ("ground depth").
        return float(x * self.ground[0] + y * self.ground[1])

    def furniture(self, view):
        return _furniture_triangles(self.camera, view)


class _PerspectiveProjector(_Projector):
    """First-person camera: perspective, with near-plane clipping.

    Points are first moved into camera space (the eye at the origin,
    looking down -Z). A point is in front of the eye when ``z < -near``;
    faces and lines crossing that plane are cut there before projecting
    (otherwise points behind the eye would project to nonsense positions).
    """

    def __init__(
        self, camera: FirstPersonCamera, points: List[Point3D], area: pygame.Rect
    ) -> None:
        self.camera = camera
        self.area = area
        self.eye = camera.eye
        self.view = camera.view_matrix()
        self.projection = camera.projection_matrix(area)
        self.ok = self.projection is not None and bool(points)
        if not self.ok:
            return
        self.near = NEAR_PLANE
        self.camera_points = self.to_camera(np.asarray(points, dtype=np.float64))
        self.screen_points = self.to_screen(self.camera_points)
        self.outcodes = self._outcodes(self.camera_points, area)

    def _outcodes(self, camera_points: np.ndarray, area: pygame.Rect) -> List[int]:
        """One bit per view-frustum plane a point is outside of.

        The planes are: behind the near plane, and left / right / below /
        above the field of view. They are planes, so a convex face whose
        corners are all outside the same one is entirely out of view.
        """
        x, y, z = camera_points.T
        depth = -z  # distance in front of the eye
        tan_v = tan(radians(FIELD_OF_VIEW) / 2)
        tan_h = tan_v * area.width / area.height
        codes = (
            (depth < self.near).astype(np.int64)
            | (x < -depth * tan_h) << 1
            | (x > depth * tan_h) << 2
            | (y < -depth * tan_v) << 3
            | (y > depth * tan_v) << 4
        )
        return codes.tolist()

    def culled(self, indices) -> bool:
        common = 31
        for index in indices:
            common &= self.outcodes[index]
            if not common:
                return False
        return True

    def to_camera(self, world: np.ndarray) -> np.ndarray:
        homogeneous = np.hstack((world, np.ones((len(world), 1))))
        return (homogeneous @ self.view.T)[:, :3]

    def to_screen(self, camera_points: np.ndarray) -> np.ndarray:
        homogeneous = np.hstack((camera_points, np.ones((len(camera_points), 1))))
        clip = homogeneous @ self.projection.T
        w = clip[:, 3:4]
        w = np.where(np.abs(w) < 1e-12, 1e-12, w)
        ndc = clip[:, :2] / w
        screen = np.empty((len(camera_points), 2))
        screen[:, 0] = self.area.centerx + ndc[:, 0] * self.area.width / 2
        screen[:, 1] = self.area.centery - ndc[:, 1] * self.area.height / 2
        return screen

    def _project_one(self, point) -> Tuple[int, int]:
        x, y = self.to_screen(np.array([point]))[0]
        return round(x), round(y)

    def polygon(self, indices):
        points = self.camera_points[indices]
        if np.all(points[:, 2] < -self.near):
            return [
                (round(x), round(y)) for x, y in self.screen_points[indices].tolist()
            ]
        clipped = _clip_near(points.tolist(), self.near)
        return [self._project_one(point) for point in clipped]

    def segment(self, first, second):
        a, b = self.camera_points[first], self.camera_points[second]
        za, zb = a[2] + self.near, b[2] + self.near  # < 0 means in front
        if za >= 0 and zb >= 0:
            return None
        if za < 0 and zb < 0:
            sa, sb = self.screen_points[first], self.screen_points[second]
            return (round(sa[0]), round(sa[1])), (round(sb[0]), round(sb[1]))
        t = za / (za - zb)
        cut = a + t * (b - a)
        if za < 0:
            return self._project_one(a), self._project_one(cut)
        return self._project_one(cut), self._project_one(b)

    def view_vector(self, indices, points):
        n = len(indices)
        centre = [sum(points[index][axis] for index in indices) / n for axis in range(3)]
        return self.view_from(centre)

    def view_from(self, centre):
        return glm.dvec3(
            centre[0] - self.eye[0], centre[1] - self.eye[1], centre[2] - self.eye[2]
        )

    def key(self, x, y):
        # Horizontal distance from the eye.
        return float(np.hypot(x - self.eye[0], y - self.eye[1]))

    def furniture(self, view):
        model = view.item.model
        world = view.item.world_vertices()
        camera_points = self.to_camera(world)
        screen = self.to_screen(camera_points)
        faces = model.faces
        in_front = camera_points[faces, 2] < -self.near  # (M, 3)
        visible = np.nonzero(in_front.any(axis=1))[0]
        if len(visible) == 0:
            return []
        whole = in_front.all(axis=1).tolist()
        colors = _furniture_colors(view, world)
        depth = -camera_points[faces, 2].mean(axis=1)
        order = visible[np.argsort(-depth[visible], kind="stable")].tolist()
        # Screen triangles for all faces at once; only the few crossing the
        # near plane are cut and projected one by one.
        triangles_xy = np.rint(screen[faces]).astype(int).tolist()
        alphas = model.face_alpha.tolist()
        triangles = []
        for index in order:
            if whole[index]:
                vertices = triangles_xy[index]
            else:
                clipped = _clip_near(camera_points[faces[index]].tolist(), self.near)
                vertices = [self._project_one(point) for point in clipped]
                if len(vertices) < 3:
                    continue
            triangles.append((vertices, colors[index], alphas[index]))
        return triangles


def _clip_near(polygon: List[List[float]], near: float) -> List[List[float]]:
    """Sutherland-Hodgman against the near plane ``z = -near`` (camera space).

    Keeps the part of the polygon in front of the eye (``z <= -near``).
    """
    output = []
    count = len(polygon)
    for index in range(count):
        p, q = polygon[index], polygon[(index + 1) % count]
        dp, dq = p[2] + near, q[2] + near  # <= 0 in front
        if dp <= 0:
            output.append(p)
        if (dp <= 0) != (dq <= 0):
            t = dp / (dp - dq)
            output.append([p[i] + t * (q[i] - p[i]) for i in range(3)])
    return output


class FurnitureView:
    """How to draw one piece of furniture.

    Args:
        item: The piece (model + position).
        tint: Colour mixed into the model (e.g. red when it cannot be
            placed); ``None`` keeps the model's own colours.
        outline_color: Colour of its footprint drawn on the floor, or ``None``.
        box_color: Colour of its 3D collision box drawn on top, or ``None``.
    """

    def __init__(
        self,
        item: PlacedFurniture,
        tint: Optional[_Color] = None,
        outline_color: Optional[_Color] = None,
        box_color: Optional[_Color] = None,
    ) -> None:
        self.item = item
        self.tint = tint
        self.outline_color = outline_color
        self.box_color = box_color


def _furniture_triangles(
    camera: OrbitCamera, view: FurnitureView
) -> List[Tuple[List[Tuple[float, float]], _Color, int]]:
    """Projected, shaded triangles of one piece of furniture, farthest first.

    Each entry is ``(screen vertices, colour, alpha)``. Everything is
    computed with NumPy for all the triangles at once; only the final
    list is built in Python, for the drawing loop.
    """
    model = view.item.model
    world = view.item.world_vertices()
    projected = camera.project_array(world)
    if projected is None:
        return []
    screen_xy, depth = projected
    faces = model.faces
    colors = _furniture_colors(view, world)
    order = np.argsort(-depth[faces].mean(axis=1), kind="stable")
    return list(
        zip(
            screen_xy[faces][order].tolist(),
            [colors[index] for index in order.tolist()],
            model.face_alpha[order].tolist(),
        )
    )


def _furniture_colors(view: FurnitureView, world: np.ndarray) -> List[_Color]:
    """Shaded colour of every triangle of a piece (``world``: its vertices).

    Same shading as the walls: ambient + two-sided Lambert term, plus the
    view's tint (e.g. red while it cannot be placed).
    """
    model = view.item.model
    corners = world[model.faces]  # (M, 3, 3)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths < 1e-12] = 1.0
    light = np.array(_LIGHT_DIRECTION)
    brightness = 0.48 + 0.52 * np.abs(normals @ light) / lengths
    color = model.face_colors.astype(np.float64)
    if view.tint is not None:
        color = color * 0.35 + np.array(view.tint) * 0.65
    shaded = np.clip(np.rint(color * brightness[:, None]), 0, 255).astype(int)
    return [tuple(c) for c in shaded.tolist()]


class PlayerView:
    """How to draw the person: floor position, facing, size and colour."""

    def __init__(
        self, x: float, y: float, yaw: float, radius: float, color: _Color
    ) -> None:
        self.x, self.y, self.yaw = x, y, yaw
        self.radius = radius
        self.color = color


_PLAYER_SEGMENTS = 24  # straight pieces of the circle
_PLAYER_ALPHA = 110  # opacity of the disc's fill


def _circle_points(x: float, y: float, radius: float) -> np.ndarray:
    """Points of a circle on the floor (slightly above it, z = 5 mm)."""
    angles = np.linspace(0.0, 2 * pi, _PLAYER_SEGMENTS, endpoint=False)
    return np.column_stack(
        (x + radius * np.cos(angles), y + radius * np.sin(angles), np.full(len(angles), 0.005))
    )


def player_hull(
    camera: OrbitCamera, x: float, y: float, radius: float
) -> List[Tuple[float, float]]:
    """Screen outline of the person's circle (for clicking it)."""
    projected = camera.project_array(_circle_points(x, y, radius))
    if projected is None:
        return []
    return _convex_hull(projected[0].tolist())


def _draw_player(screen: pygame.Surface, camera: OrbitCamera, view: PlayerView) -> None:
    """Translucent disc with an outline and a line showing where it faces."""
    projected = camera.project_array(_circle_points(view.x, view.y, view.radius))
    if projected is None:
        return
    outline = [(round(px), round(py)) for px, py in projected[0].tolist()]
    _draw_translucent(screen, view.color, _PLAYER_ALPHA, outline)
    pygame.draw.polygon(screen, view.color, outline, 2)
    tip = (
        view.x + cos(view.yaw) * view.radius * 1.6,
        view.y + sin(view.yaw) * view.radius * 1.6,
        0.005,
    )
    line = camera.project_array(np.array([(view.x, view.y, 0.005), tip]))
    if line is not None:
        start, end = line[0].tolist()
        pygame.draw.line(screen, view.color, start, end, 3)


def _draw_footprint(
    screen: pygame.Surface, camera: OrbitCamera, view: FurnitureView
) -> None:
    """Outline of a piece's collision box on the floor."""
    corners = view.item.footprint()
    floor = np.hstack((corners, np.zeros((4, 1))))
    projected = camera.project_array(floor)
    if projected is not None:
        pygame.draw.lines(
            screen, view.outline_color, True, projected[0].tolist(), 2
        )


def _draw_box(screen: pygame.Surface, camera: OrbitCamera, view: FurnitureView) -> None:
    """Wireframe of a piece's 3D collision box (12 edges)."""
    projected = camera.project_array(np.array(view.item.box_corners()))
    if projected is None:
        return
    points = projected[0].tolist()
    for first, second in _BOX_EDGES:
        pygame.draw.line(screen, view.box_color, points[first], points[second], 2)


# Edges of a box whose corners are bottom 0-3 then top 4-7 (same order).
_BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)  # fmt: skip


def screen_hull(camera: OrbitCamera, item: PlacedFurniture) -> List[Tuple[float, float]]:
    """Screen outline (convex hull) of a piece's 3D box; empty if not drawn."""
    projected = camera.project_array(np.array(item.box_corners()))
    if projected is None:
        return []
    return _convex_hull(projected[0].tolist())


def item_depth(camera: OrbitCamera, item: PlacedFurniture) -> float:
    """Depth of the centre of a piece's box (smaller = nearer the camera)."""
    projected = camera.project_array(np.array(item.box_corners()))
    return float(projected[1].mean()) if projected is not None else float("inf")


def _convex_hull(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Andrew's monotone chain: convex hull of 2D points, counter-clockwise."""
    points = sorted(set(map(tuple, points)))
    if len(points) < 3:
        return points

    def build(sequence):
        hull = []
        for p in sequence:
            while len(hull) >= 2 and (
                (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1])
                - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0])
            ) <= 0:
                hull.pop()
            hull.append(p)
        return hull

    lower = build(points)
    upper = build(reversed(points))
    return lower[:-1] + upper[:-1]


def point_in_hull(point: Tuple[float, float], hull: List[Tuple[float, float]]) -> bool:
    """Whether ``point`` is inside a convex polygon (any winding)."""
    if len(hull) < 3:
        return False
    signs = set()
    for (x1, y1), (x2, y2) in zip(hull, hull[1:] + hull[:1]):
        cross = (x2 - x1) * (point[1] - y1) - (y2 - y1) * (point[0] - x1)
        if cross != 0:
            signs.add(cross > 0)
    return len(signs) <= 1


def floor_grid(
    room: RoomPlan, spacing: float = GRID_SPACING
) -> List[Tuple[Point, Point]]:
    """Metre grid lines clipped to the floor outline (works for any simple polygon).

    For every grid line (first the vertical ones, x = constant, then the
    horizontal ones, y = constant) it finds where the line crosses the
    outline edges. Sorted, those crossings alternate between entering and
    leaving the room (even-odd rule), so each consecutive pair is a piece
    of the line that lies inside the floor.
    """
    vertices = room.vertices
    edges = list(zip(vertices, vertices[1:] + vertices[:1]))  # closed polygon
    min_x, min_y, max_x, max_y = room.bounds
    segments: List[Tuple[Point, Point]] = []
    # ``axis`` is the coordinate that is constant along the grid line.
    for axis, low, high in ((0, min_x, max_x), (1, min_y, max_y)):
        other = 1 - axis
        # Grid lines at multiples of ``spacing`` strictly inside the bounds.
        step = floor(low / spacing) + 1
        while step * spacing < high - _TOLERANCE:
            value = step * spacing
            step += 1
            if value <= low + _TOLERANCE:
                continue
            crossings = []
            for first, second in edges:
                # Half-open test (<= on one side, < on the other) so a line
                # passing exactly through a vertex is counted only once.
                if (first[axis] <= value < second[axis]) or (
                    second[axis] <= value < first[axis]
                ):
                    # Linear interpolation along the edge.
                    t = (value - first[axis]) / (second[axis] - first[axis])
                    crossings.append(
                        first[other] + t * (second[other] - first[other])
                    )
            crossings.sort()
            # Pairs (0, 1), (2, 3), ...: the inside pieces.
            for enter, leave in zip(crossings[0::2], crossings[1::2]):
                if axis == 0:
                    segments.append(((value, enter), (value, leave)))
                else:
                    segments.append(((enter, value), (leave, value)))
    return segments


def _inset_outline(room: RoomPlan, distance: float) -> List[Point]:
    """Floor outline moved ``distance`` metres into the room (mitred corners)."""
    return [(float(x), float(y)) for x, y in room.offset_outline(-distance)]


def _clip_openings(openings: Sequence[Opening], height: float) -> List[Opening]:
    """Openings of a wall cut to ``height``: the part above it is removed.

    Openings that start above the cut disappear; the others keep at most
    the part below it (their top becomes an open notch in the wall).
    """
    clipped = []
    for opening in openings:
        if opening.sill >= height - _TOLERANCE:
            continue
        if opening.top > height:
            opening = replace(opening, height=height - opening.sill)
        clipped.append(opening)
    return clipped


def _corner_cap(
    scene: _Scene, room: RoomPlan, vertex: int, low: float, high: float
) -> _Panel:
    """End face of a full wall where it meets a cut one, at ``vertex``.

    Corners are mitred, so normally the two walls close each other; when
    one is cut, the other one's mitre would be open above the cut.
    """
    inner = room.vertices[vertex]
    outer = room.outer_vertices[vertex]
    corners = [
        scene.add((*inner, low)),
        scene.add((*outer, low)),
        scene.add((*outer, high)),
        scene.add((*inner, high)),
    ]
    # Lit like the wall tops (an upward face), not by its own diagonal
    # orientation, so it reads as the same cut section.
    return _Panel(
        corners,
        WALL_TOP_COLOR,
        list(zip(corners, corners[1:] + corners[:1])),
        lit_as=(0.0, 0.0, 1.0),
    )


def _cut_walls(room: RoomPlan, camera: OrbitCamera) -> List[bool]:
    """Which walls to cut low so that they do not hide the room.

    A wall is kept at full height only if both hold:

    * its interior face clearly looks towards the camera (walls seen from
      outside or edge-on are cut: edge-on ones would be thin "fins"
      sticking up between cut walls);
    * it hides no floor of the room. Seen from the camera, a wall of
      height ``h`` covers the floor behind it up to ``h / tan(pitch)``
      metres away; points are sampled in that strip, and if any is inside
      the room (e.g. the other arm of an L-shaped room), the wall is cut.
    """
    view = camera.view_direction()
    horizontal = np.array((view.x, view.y))
    length = np.linalg.norm(horizontal)
    if length < 1e-9:  # looking straight down: nothing is hidden
        return [False] * len(room.walls)
    horizontal /= length
    shadow = room.wall_height / max(tan(camera.pitch), 1e-3)
    distances = np.arange(room.wall_thickness + 0.05, shadow + 1e-9, 0.2)
    outline = np.asarray(room.vertices, dtype=np.float64)

    cut = []
    for index, wall in enumerate(room.walls):
        normal = np.array(room.interior_normal(index))
        if normal @ horizontal > -_FACING_CAMERA:
            cut.append(True)
            continue
        hides_room = any(
            point_in_polygon(np.array(wall.point_at(wall.length * t)) + horizontal * d, outline)
            for t in (0.1, 0.3, 0.5, 0.7, 0.9)
            for d in distances
        )
        cut.append(hides_room)
    return cut


def _wall_solid(
    scene: _Scene,
    room: RoomPlan,
    index: int,
    openings: Sequence[Opening],
    height: float,
) -> Tuple[List[_Panel], List[_OpeningGroup]]:
    """Interior face, exterior face, top and opening reveals of one wall.

    The wall is a solid block ``height`` metres tall between its interior
    face (on the floor outline) and its exterior face (``thickness``
    metres outwards), with a rectangular hole for every door / window.
    """
    outer_first, outer_last = room.outer_range(index)
    return _block_solid(
        scene,
        room.walls[index],
        room.interior_normal(index),
        room.wall_thickness,
        openings,
        height,
        outer_first,
        outer_last,
    )


def _block_solid(
    scene: _Scene,
    wall: Wall,
    normal: Point,
    thickness: float,
    openings: Sequence[Opening],
    height: float,
    outer_first: float,
    outer_last: float,
) -> Tuple[List[_Panel], List[_OpeningGroup]]:
    """Faces of a straight block of wall with door / window holes.

    ``wall`` is one face of the block (the "inner" one) and ``normal`` the
    direction it faces; the other face is ``thickness`` metres behind it
    and runs from ``outer_first`` to ``outer_last`` (distances along
    ``wall``). Used for the outer walls (inner face = the floor outline)
    and for the interior walls (inner face = one of their two sides).
    """
    nx, ny = normal
    dx, dy = wall.direction

    # Helpers that create a scene point from (distance along the wall,
    # height) on the interior face or on the exterior face.
    def inner(distance: float, z: float) -> int:
        x, y = wall.point_at(distance)
        return scene.add((x, y, z))

    def outer(distance: float, z: float) -> int:
        x, y = wall.point_at(distance)
        # Exterior = interior moved against the interior normal.
        return scene.add((x - nx * thickness, y - ny * thickness, z))

    # Interior face: normal points into the room.
    panels = _face_panels(
        inner, 0.0, wall.length, openings, height, (nx, ny, 0.0)
    )
    if thickness <= _TOLERANCE:
        return panels, []  # paper-thin wall: no exterior face, top or reveals

    # Exterior face: may be longer or shorter than the interior one,
    # depending on the corners (see RoomPlan.outer_range).
    panels += _face_panels(
        outer, outer_first, outer_last, openings, height, (-nx, -ny, 0.0)
    )

    # Top of the wall, in strips that follow the mitred corners.
    count = max(1, ceil(wall.length / _STRIP_WIDTH - 1e-9))
    for strip in range(count):
        # The same fraction of the interior and of the exterior edge, so
        # the strips are trapezoids that end exactly at the mitred corners.
        inner_a = wall.length * strip / count
        inner_b = wall.length * (strip + 1) / count
        outer_a = outer_first + (outer_last - outer_first) * strip / count
        outer_b = outer_first + (outer_last - outer_first) * (strip + 1) / count
        corners = [
            inner(inner_a, height),
            inner(inner_b, height),
            outer(outer_b, height),
            outer(outer_a, height),
        ]
        panels.append(
            _Panel(
                corners,
                WALL_TOP_COLOR,
                # Only the long edges; the strip ends are not real edges.
                [(corners[0], corners[1]), (corners[2], corners[3])],
                normal=(0.0, 0.0, 1.0),
            )
        )

    # Reveals: the faces inside each hole, through the wall thickness,
    # split at mid-thickness (where the glass is) and grouped per opening
    # (see _OpeningGroup).
    def across(distance: float, z: float, depth: float) -> int:
        """Point ``depth`` (0 = interior face, 1 = exterior) into the wall."""
        x, y = wall.point_at(distance)
        offset = thickness * depth
        return scene.add((x - nx * offset, y - ny * offset, z))

    def halves(a, b, color, normal, inner_list, outer_list) -> None:
        """Two half-panels of the reveal strip between edges ``a`` and ``b``
        (each a (distance, height) on the faces); the seam is not outlined."""
        for near, far, target in ((0.0, 0.5, inner_list), (0.5, 1.0, outer_list)):
            corners = [
                across(*a, near),
                across(*b, near),
                across(*b, far),
                across(*a, far),
            ]
            # The edge on the wall face and the two ends are real edges;
            # the cut at mid-thickness is not.
            face_edge = (corners[0], corners[1]) if near == 0.0 else (corners[2], corners[3])
            target.append(
                _Panel(
                    corners,
                    color,
                    [face_edge, (corners[1], corners[2]), (corners[3], corners[0])],
                    normal=normal,
                )
            )

    groups: List[_OpeningGroup] = []
    for opening in openings:
        sill, top = opening.sill, opening.top
        inner_halves: List[_Panel] = []
        outer_halves: List[_Panel] = []
        # Left and right sides of the hole; their normals point into the
        # hole (+direction at the start, -direction at the end).
        for distance, sign in ((opening.start, 1.0), (opening.end, -1.0)):
            halves(
                (distance, sill),
                (distance, top),
                WALL_COLOR,
                (dx * sign, dy * sign, 0.0),
                inner_halves,
                outer_halves,
            )
        # Bottom (sill, facing up) and top (lintel, facing down) of the
        # hole. A door's bottom is at floor level, so it gets the floor
        # colour. A hole reaching the top of a cut wall has no lintel.
        open_top = top >= height - _TOLERANCE
        for z, up, color in (
            (sill, 1.0, FLOOR_COLOR if sill <= _TOLERANCE else WALL_COLOR),
            (top, -1.0, WALL_COLOR),
        ):
            if up < 0 and open_top:
                continue
            halves(
                (opening.start, z),
                (opening.end, z),
                color,
                (0.0, 0.0, up),
                inner_halves,
                outer_halves,
            )
        hole = [(opening.start, sill), (opening.end, sill), (opening.end, top), (opening.start, top)]
        groups.append(
            _OpeningGroup(
                (nx, ny, 0.0),
                inner_halves,
                outer_halves,
                [across(d, z, 0.0) for d, z in hole],
                [across(d, z, 1.0) for d, z in hole],
                open_top,
            )
        )
    return panels, groups


def _face_panels(
    point: _PointAt,
    first: float,
    last: float,
    openings: Sequence[Opening],
    height: float,
    normal: Point3D,
) -> List[_Panel]:
    """Split one wall face into solid strips around its door and window holes.

    ``point(distance, z)`` places a point on the face; ``first`` and ``last``
    bound the face, measured along the wall like the openings.

    The face is cut vertically at every opening side. Each resulting column
    is either solid (floor to ceiling) or crosses a hole, in which case
    only the parts below the sill and above the top are kept.
    """
    # Distances along the wall where the face must be cut.
    cuts = sorted(
        {
            first,
            last,
            *(o.start for o in openings if first < o.start < last),
            *(o.end for o in openings if first < o.end < last),
        }
    )

    # Solid rectangles (left, right, bottom, top) of the face.
    rectangles = []
    for left, right in zip(cuts, cuts[1:]):
        if right - left <= _TOLERANCE:
            continue
        # Is the middle of this column inside a hole?
        middle = (left + right) / 2
        hole = next(
            (o for o in openings if o.start <= middle <= o.end), None
        )
        if hole is None:
            rectangles.append((left, right, 0.0, height))
            continue
        if hole.sill > _TOLERANCE:
            rectangles.append((left, right, 0.0, hole.sill))  # below the hole
        if hole.top < height - _TOLERANCE:
            rectangles.append((left, right, hole.top, height))  # above the hole

    panels = []
    for left, right, bottom, top in rectangles:
        # Split each rectangle into strips at most _STRIP_WIDTH wide (see
        # the note on _STRIP_WIDTH).
        count = max(1, ceil((right - left) / _STRIP_WIDTH - 1e-9))
        for strip in range(count):
            a = left + (right - left) * strip / count
            b = left + (right - left) * (strip + 1) / count
            corners = [point(a, bottom), point(b, bottom), point(b, top), point(a, top)]
            # Bottom and top edges are always drawn ...
            edges: List[_Edge] = [
                (corners[0], corners[1]),
                (corners[3], corners[2]),
            ]
            # ... but vertical edges only at the ends of the rectangle, and
            # only where they are real edges (wall end or hole side).
            sides = []
            if strip == 0:
                sides.append(a)
            if strip == count - 1:
                sides.append(b)
            for side in sides:
                for low, high in _vertical_edges(
                    side, bottom, top, first, last, openings
                ):
                    edges.append((point(side, low), point(side, high)))
            panels.append(_Panel(corners, WALL_COLOR, edges, normal=normal))
    return panels


def _vertical_edges(
    distance: float,
    bottom: float,
    top: float,
    first: float,
    last: float,
    openings: Sequence[Opening],
) -> List[Tuple[float, float]]:
    """Height ranges of a strip side that are real edges (face ends or hole sides).

    At the ends of the face the whole side is an edge. Elsewhere, only
    the part next to a hole (between its sill and top) is an edge; the
    rest is just a cut between two solid pieces and is not outlined.
    """
    if distance <= first + _TOLERANCE or distance >= last - _TOLERANCE:
        return [(bottom, top)]
    ranges = []
    for opening in openings:
        if (
            abs(distance - opening.start) <= _TOLERANCE
            or abs(distance - opening.end) <= _TOLERANCE
        ):
            low, high = max(bottom, opening.sill), min(top, opening.top)
            if high - low > _TOLERANCE:
                ranges.append((low, high))
    return ranges


def _door_leaf(
    scene: _Scene, wall: Wall, opening: Opening, normal: Point
) -> _Panel:
    """Door leaf hinged at the opening start, open 90 degrees into the room.

    The leaf is a rectangle perpendicular to the wall: from the hinge it
    extends ``opening.width`` metres along the interior normal.
    """
    hinge = wall.point_at(opening.start)
    tip = (
        hinge[0] + normal[0] * opening.width,
        hinge[1] + normal[1] * opening.width,
    )
    corners = [
        scene.add((*hinge, opening.sill)),
        scene.add((*tip, opening.sill)),
        scene.add((*tip, opening.top)),
        scene.add((*hinge, opening.top)),
    ]
    edges = list(zip(corners, corners[1:] + corners[:1]))
    return _Panel(corners, DOOR_COLOR, edges)  # double-sided (no normal)


def _door_swing(
    scene: _Scene, wall: Wall, opening: Opening, normal: Point
) -> List[int]:
    """Quarter-circle swing arc on the floor, as in architectural plans.

    The arc is centred on the hinge, with radius = door width, and goes
    from the closed position (along the wall, angle 0) to the open one
    (along the interior normal, angle 90 degrees). It is approximated by
    :data:`_DOOR_SWING_STEPS` straight pieces.
    """
    hinge = wall.point_at(opening.start)
    direction = wall.direction
    ids = []
    for step in range(_DOOR_SWING_STEPS + 1):
        angle = (pi / 2) * step / _DOOR_SWING_STEPS
        # Point on the circle, using the wall direction and the normal as
        # the two axes: hinge + r * (cos(a) * direction + sin(a) * normal).
        ids.append(
            scene.add(
                (
                    hinge[0]
                    + opening.width
                    * (cos(angle) * direction[0] + sin(angle) * normal[0]),
                    hinge[1]
                    + opening.width
                    * (cos(angle) * direction[1] + sin(angle) * normal[1]),
                    opening.sill,
                )
            )
        )
    return ids


def _window_pane(
    scene: _Scene, wall: Wall, opening: Opening, normal: Point, thickness: float
) -> _Panel:
    """Translucent glass in the middle of the wall, with a frame and mullion.

    Windows 1 m wide or more get a vertical bar (mullion) in the middle.
    """
    offset = thickness / 2  # half-way between the interior and exterior faces

    def point(distance: float, height: float) -> int:
        x, y = wall.point_at(distance)
        return scene.add((x - normal[0] * offset, y - normal[1] * offset, height))

    corners = [
        point(opening.start, opening.sill),
        point(opening.end, opening.sill),
        point(opening.end, opening.top),
        point(opening.start, opening.top),
    ]
    edges = list(zip(corners, corners[1:] + corners[:1]))  # the frame
    if opening.width >= 1.0:
        middle = (opening.start + opening.end) / 2
        edges.append((point(middle, opening.sill), point(middle, opening.top)))
    return _Panel(
        corners,
        GLASS_COLOR,
        edges,
        edge_color=WINDOW_FRAME_COLOR,
        edge_width=3,
        alpha=GLASS_ALPHA,
    )


def _draw_translucent(
    screen: pygame.Surface,
    color: _Color,
    alpha: int,
    vertices: List[Tuple[int, int]],
) -> None:
    """Draw a semi-transparent polygon.

    ``pygame.draw`` ignores alpha on the screen surface, so the polygon is
    drawn on a temporary transparent surface (just the size of its
    bounding box, cut to the screen) which is then blended onto the screen.
    """
    _draw_translucent_batch(screen, [(vertices, color, alpha)])


def _draw_translucent_batch(
    screen: pygame.Surface,
    polygons: Sequence[Tuple[List[Tuple[int, int]], _Color, int]],
) -> None:
    """Draw several ``(vertices, colour, alpha)`` polygons on one layer.

    Where they overlap, the later one replaces the earlier (alpha is not
    accumulated), which suits the panes of a single glass object.
    """
    if not polygons:
        return
    xs = [x for vertices, _, _ in polygons for x, _ in vertices]
    ys = [y for vertices, _, _ in polygons for _, y in vertices]
    # Only the part on screen is needed (perspective can throw far points).
    left = max(min(xs), 0)
    top = max(min(ys), 0)
    right = min(max(xs), screen.get_width() - 1)
    bottom = min(max(ys), screen.get_height() - 1)
    if right <= left or bottom <= top:
        return
    overlay = pygame.Surface((right - left + 1, bottom - top + 1), pygame.SRCALPHA)
    for vertices, color, alpha in polygons:
        pygame.draw.polygon(
            overlay, (*color, alpha), [(x - left, y - top) for x, y in vertices]
        )
    screen.blit(overlay, (left, top))


def _shade_face(color: _Color, points: List[Point3D]) -> _Color:
    """Simple two-sided diffuse shading from the face normal.

    The normal is the cross product of two edges from the first corner
    (the first pair that is not collinear). Brightness follows Lambert's
    law, ``|normal . light|``, on top of a 48% ambient term, so faces
    turned away from the light are darker but never black. The absolute
    value makes both sides of a face equally lit.
    """
    origin = glm.dvec3(points[0])
    normal = None
    for index in range(1, len(points) - 1):
        candidate = glm.cross(
            glm.dvec3(points[index]) - origin,
            glm.dvec3(points[index + 1]) - origin,
        )
        if glm.length2(candidate) > 1e-12:
            normal = glm.normalize(candidate)
            break
    if normal is None:
        raise ValueError("Room face must contain three non-collinear points.")
    brightness = 0.48 + 0.52 * abs(glm.dot(normal, _LIGHT_DIRECTION))
    return tuple(round(channel * brightness) for channel in color)
