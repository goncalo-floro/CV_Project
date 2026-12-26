"""Room geometry for the 3D views, and mouse picking in the editor.

The views themselves are drawn with ModernGL (see ``gl_view``); this
module only describes *what* to draw, in world coordinates (metres, Z up):

* Every face of the room (wall sides, wall tops, opening reveals, door
  leaves, window glass, the floor and ceiling) is a :class:`Panel`: a flat
  polygon whose corners are indices into a shared list of 3D points
  (:class:`Scene`), with a base colour, optional outline edges and, for
  glass, an opacity. :func:`room_geometry` builds them all
  (:class:`RoomGeometry`) and caches the result, which only depends on
  the room and on which walls are cut.
* Lines lying on the floor: the metre grid, the floor outline and the door
  swing arcs.
* Interior walls (partitions between rooms) are blocks centred on their
  line, built with the same code as the outer walls
  (:func:`_add_interior_wall`).
* In the editor, the walls in front of the camera (and all the interior
  walls) can be cut low so the furniture behind them stays visible
  (:func:`walls_to_cut`).

The picking helpers (:func:`screen_hull`, :func:`player_hull`,
:func:`item_depth`, :func:`point_in_hull`) project with the orbit camera's
last fit (:meth:`OrbitCamera.project_array`), the same matrices the GPU
uses, so what is clicked is what is shown.
"""

from __future__ import annotations

from dataclasses import replace
from math import cos, floor, pi, sin, tan
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence, Tuple

import numpy as np

from .camera import OrbitCamera, Point3D


# Works both as ``python src/main.py`` and as ``python -m src.main``.
if __package__ and __package__.startswith("src."):
    from ..room_input import DOOR
    from ..scene.furniture import PlacedFurniture, point_in_polygon
else:
    from room_input import DOOR
    from scene.furniture import PlacedFurniture, point_in_polygon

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
_DOOR_SWING_STEPS = 12  # number of straight pieces in the door swing arc
_OUTLINE_INSET = 0.03  # the yellow floor outline is drawn 3 cm inside the walls
_TOLERANCE = 1e-6
_Color = Tuple[int, int, int]
_Edge = Tuple[int, int]  # pair of point indices joined by a line
# point(distance along the wall, height) -> index of a new scene point.
_PointAt = Callable[[float, float], int]


class Scene:
    """World-space points shared by every face, projected in one call."""

    def __init__(self) -> None:
        self.points: List[Point3D] = []

    def add(self, point: Point3D) -> int:
        """Store a point and return its index (used to refer to it later)."""
        self.points.append(point)
        return len(self.points) - 1


class Panel:
    """A flat, convex face of the room (drawn as a triangle fan).

    Args:
        corners: Indices (into the scene points) of the polygon corners.
        color: Base colour, shaded when drawn (unless translucent).
        edges: Pairs of point indices drawn as outline lines on top. Only
            the "real" edges are listed, so the pieces a face is split into
            (around its holes) do not show seams between them.
        edge_color, edge_width: Style of those lines.
        alpha: Opacity for translucent panels (glass); ``None`` = opaque.
        normal: Outward normal of one side of a solid; ``None`` for
            double-sided faces (door leaves, glass).
        lit_as: Normal used for the shading instead of the face's own one.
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
    ) -> None:
        self.corners = list(corners)
        self.lit_as = lit_as
        self.color = color
        self.edges = list(edges)
        self.edge_color = edge_color
        self.edge_width = edge_width
        self.alpha = alpha
        self.normal = normal


class OpeningGroup:
    """The inside of one door / window hole.

    The reveals (the faces of the hole through the wall thickness) are
    split at mid-thickness, where the glass (``pane``) is.
    """

    def __init__(
        self,
        interior_normal: Point3D,
        inner_halves: List[Panel],
        outer_halves: List[Panel],
        inner_hole: List[int],
        outer_hole: List[int],
        open_top: bool,
    ) -> None:
        self.interior_normal = interior_normal
        self.inner_halves = inner_halves  # interior face -> mid-thickness
        self.outer_halves = outer_halves  # mid-thickness -> exterior face
        self.inner_hole = inner_hole  # hole outline on the interior face
        self.outer_hole = outer_hole  # hole outline on the exterior face
        # A hole reaching the top of a cut wall (an open notch).
        self.open_top = open_top
        self.pane: Optional[Panel] = None  # window glass, if any

    def ground_points(self) -> List[int]:
        return self.inner_hole + self.outer_hole


class RoomGeometry:
    """World-space description of the room, ready to be drawn.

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
        self.scene = Scene()
        self.fit_count = 0
        self.floor_ids: List[int] = []
        self.ceiling_ids: List[int] = []
        self.outline_ids: List[int] = []
        self.floor_lines: List[Tuple[List[int], _Color, int]] = []
        self.panels: List[Panel] = []
        self.opening_groups: List[OpeningGroup] = []


# Built geometries: (room, cut, ceiling, cut_interior) -> RoomGeometry.
# The geometry only depends on these, so it is built once and reused every
# frame (the GPU buffers made from it are cached the same way, see
# gl_view). A few entries cover both views and the cut patterns met while
# orbiting.
_GEOMETRY_CACHE: "dict" = {}
_GEOMETRY_CACHE_SIZE = 8


def room_geometry(
    room: RoomPlan,
    cut: Tuple[bool, ...],
    ceiling: bool = False,
    cut_interior: bool = False,
) -> RoomGeometry:
    """Every face of ``room`` (built by :func:`_build_room`, then cached).

    ``cut[i]`` cuts outer wall ``i`` low; ``cut_interior`` cuts all the
    interior walls; ``ceiling`` adds the ceiling (first-person view).
    """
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
) -> RoomGeometry:
    """Build every face of the room; walls with ``cut[i]`` are cut low,
    and all the interior walls too with ``cut_interior``."""
    geometry = RoomGeometry()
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
    geometry: RoomGeometry,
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
            Panel(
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
            other_dir = (b - a) / max(np.linalg.norm(b - a), 1e-12)
            # 2D cross product (z only): |sin| of the angle between both walls.
            # Written out because np.cross no longer accepts 2D vectors
            # (deprecated in NumPy 2.0).
            across = abs(float(direction[0] * other_dir[1] - direction[1] * other_dir[0]))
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


class PlayerView:
    """How to draw the person: floor position, facing, size and colour."""

    def __init__(
        self, x: float, y: float, yaw: float, radius: float, color: _Color
    ) -> None:
        self.x, self.y, self.yaw = x, y, yaw
        self.radius = radius
        self.color = color


class LightView:
    """How to draw one light (a ``scene.luminaires.PlacedLight``).

    Args:
        light: The light (its ``position``, ``floor_point``, ``kind``...).
        color: Colour of its marker.
        box_color: Colour of the box drawn around it on top (selection,
            or green / red while it is dragged), or ``None``.
        tint: Colour mixed into its 3D model (red where it cannot stay).
    """

    def __init__(
        self,
        light,
        color: _Color,
        box_color: Optional[_Color] = None,
        tint: Optional[_Color] = None,
    ) -> None:
        self.light = light
        self.color = color
        self.box_color = box_color
        self.tint = tint


_PLAYER_SEGMENTS = 24  # straight pieces of the circle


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
    scene: Scene, room: RoomPlan, vertex: int, low: float, high: float
) -> Panel:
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
    return Panel(
        corners,
        WALL_TOP_COLOR,
        list(zip(corners, corners[1:] + corners[:1])),
        lit_as=(0.0, 0.0, 1.0),
    )


def walls_to_cut(room: RoomPlan, camera: OrbitCamera) -> List[bool]:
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
    scene: Scene,
    room: RoomPlan,
    index: int,
    openings: Sequence[Opening],
    height: float,
) -> Tuple[List[Panel], List[OpeningGroup]]:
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
    scene: Scene,
    wall: Wall,
    normal: Point,
    thickness: float,
    openings: Sequence[Opening],
    height: float,
    outer_first: float,
    outer_last: float,
) -> Tuple[List[Panel], List[OpeningGroup]]:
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

    # Top of the wall: a trapezoid ending exactly at the mitred corners.
    corners = [
        inner(0.0, height),
        inner(wall.length, height),
        outer(outer_last, height),
        outer(outer_first, height),
    ]
    panels.append(
        Panel(
            corners,
            WALL_TOP_COLOR,
            # Only the long edges; the ends are hidden in the corners.
            [(corners[0], corners[1]), (corners[2], corners[3])],
            normal=(0.0, 0.0, 1.0),
        )
    )

    # Reveals: the faces inside each hole, through the wall thickness,
    # split at mid-thickness (where the glass is) and grouped per opening
    # (see OpeningGroup).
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
                Panel(
                    corners,
                    color,
                    [face_edge, (corners[1], corners[2]), (corners[3], corners[0])],
                    normal=normal,
                )
            )

    groups: List[OpeningGroup] = []
    for opening in openings:
        sill, top = opening.sill, opening.top
        inner_halves: List[Panel] = []
        outer_halves: List[Panel] = []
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
            OpeningGroup(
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
) -> List[Panel]:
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
        corners = [
            point(left, bottom),
            point(right, bottom),
            point(right, top),
            point(left, top),
        ]
        # Bottom and top edges are always drawn, the sides only where they
        # are real edges (wall end or hole side), not between two solid
        # pieces of the same face.
        edges: List[_Edge] = [(corners[0], corners[1]), (corners[3], corners[2])]
        for side in (left, right):
            for low, high in _vertical_edges(side, bottom, top, first, last, openings):
                edges.append((point(side, low), point(side, high)))
        panels.append(Panel(corners, WALL_COLOR, edges, normal=normal))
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
    scene: Scene, wall: Wall, opening: Opening, normal: Point
) -> Panel:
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
    return Panel(corners, DOOR_COLOR, edges)  # double-sided (no normal)


def _door_swing(
    scene: Scene, wall: Wall, opening: Opening, normal: Point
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
    scene: Scene, wall: Wall, opening: Opening, normal: Point, thickness: float
) -> Panel:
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
    return Panel(
        corners,
        GLASS_COLOR,
        edges,
        edge_color=WINDOW_FRAME_COLOR,
        edge_width=3,
        alpha=GLASS_ALPHA,
    )


