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
"""

from __future__ import annotations

from math import ceil, cos, floor, pi, sin
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence, Tuple

import glm
import pygame

from .camera import OrbitCamera, Point3D, ScreenPoint


# Works both as ``python src/main.py`` and as ``python -m src.main``.
if __package__ and __package__.startswith("src."):
    from ..room_input import DOOR
else:
    from room_input import DOOR

# Only needed for the type hints, so not imported at run time.
if TYPE_CHECKING:
    from src.room_input.models import Opening, Point, RoomPlan, Wall


# Colours as (red, green, blue), 0-255, before shading.
FLOOR_COLOR = (64, 83, 102)
FLOOR_GRID_COLOR = (82, 102, 122)
FLOOR_OUTLINE_COLOR = (238, 190, 92)
WALL_COLOR = (124, 160, 190)
WALL_TOP_COLOR = (176, 196, 214)
EDGE_COLOR = (25, 32, 42)
DOOR_COLOR = (166, 112, 70)
DOOR_SWING_COLOR = (196, 160, 118)
WINDOW_FRAME_COLOR = (228, 234, 242)
GLASS_COLOR = (150, 205, 240)
GLASS_ALPHA = 85  # glass opacity, 0 (invisible) - 255 (opaque)

GRID_SPACING = 1.0  # distance between floor grid lines, in metres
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
    ) -> None:
        self.corners = list(corners)
        self.color = color
        self.edges = list(edges)
        self.edge_color = edge_color
        self.edge_width = edge_width
        self.alpha = alpha
        # Outward normal of one side of a solid; None means double-sided.
        self.normal = normal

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

    def depth(self, screen_points: List[ScreenPoint]) -> float:
        """Average depth of the corners, used to sort the panels."""
        return sum(screen_points[index][2] for index in self.corners) / len(
            self.corners
        )

    def draw(
        self,
        screen: pygame.Surface,
        screen_points: List[ScreenPoint],
        world_points: List[Point3D],
    ) -> None:
        """Fill the polygon (shaded or translucent) and draw its edges."""
        vertices = [screen_points[index][:2] for index in self.corners]
        if self.alpha is None:
            color = _shade_face(
                self.color, [world_points[index] for index in self.corners]
            )
            pygame.draw.polygon(screen, color, vertices)
        else:
            _draw_translucent(screen, self.color, self.alpha, vertices)
        for first, second in self.edges:
            pygame.draw.line(
                screen,
                self.edge_color,
                screen_points[first][:2],
                screen_points[second][:2],
                self.edge_width,
            )


def draw_room(
    screen: pygame.Surface,
    room: RoomPlan,
    area: pygame.Rect,
    camera: OrbitCamera,
) -> None:
    """Draw the room in 3D inside ``area`` of ``screen``, seen by ``camera``."""
    wall_height = room.wall_height
    if wall_height <= 0 or area.width <= 0 or area.height <= 0:
        return

    # --- 1. Build the geometry (points + panels) in world space -----------
    scene = _Scene()
    # The outside corners of the walls come first: they decide the camera fit.
    outer_vertices = room.outer_vertices
    for height in (0.0, wall_height):
        for x, y in outer_vertices:
            scene.add((x, y, height))
    fit_count = len(scene.points)
    floor_ids = [scene.add((x, y, 0.0)) for x, y in room.vertices]
    outline_ids = [
        scene.add((x, y, 0.0)) for x, y in _inset_outline(room, _OUTLINE_INSET)
    ]

    # Lines lying on the floor: (point indices, colour, width). They are
    # drawn right after the floor, before any wall.
    floor_lines: List[Tuple[List[int], _Color, int]] = []
    for start, end in floor_grid(room):
        floor_lines.append(
            (
                [scene.add((*start, 0.0)), scene.add((*end, 0.0))],
                FLOOR_GRID_COLOR,
                1,
            )
        )

    panels: List[_Panel] = []
    for index, wall in enumerate(room.walls):
        openings = room.openings_on(index)
        normal = room.interior_normal(index)
        panels.extend(_wall_solid(scene, room, index, openings))
        for opening in openings:
            if opening.kind == DOOR:
                panels.append(_door_leaf(scene, wall, opening, normal))
                floor_lines.append(
                    (
                        _door_swing(scene, wall, opening, normal),
                        DOOR_SWING_COLOR,
                        1,
                    )
                )
            else:
                panels.append(
                    _window_pane(scene, wall, opening, normal, room.wall_thickness)
                )

    # --- 2. Project every point to the screen ------------------------------
    # The camera orbits around the centre of the room's bounding box,
    # at half the wall height.
    min_x = min(x for x, _ in outer_vertices)
    max_x = max(x for x, _ in outer_vertices)
    min_y = min(y for _, y in outer_vertices)
    max_y = max(y for _, y in outer_vertices)
    target = ((min_x + max_x) / 2, (min_y + max_y) / 2, wall_height / 2)
    screen_points = camera.project_points(scene.points, target, area, fit_count)
    if not screen_points:
        return

    # --- 3. Draw: floor first, then the panels back to front ---------------
    # The camera always looks from above, so the floor is behind everything.
    floor_vertices = [screen_points[index][:2] for index in floor_ids]
    floor_world = [scene.points[index] for index in floor_ids]
    pygame.draw.polygon(screen, _shade_face(FLOOR_COLOR, floor_world), floor_vertices)
    for ids, color, width in floor_lines:
        pygame.draw.lines(
            screen, color, False, [screen_points[i][:2] for i in ids], width
        )
    # Drawn slightly inside the floor so it never peeks out under the walls.
    pygame.draw.lines(
        screen,
        FLOOR_OUTLINE_COLOR,
        True,
        [screen_points[index][:2] for index in outline_ids],
        2,
    )

    # Back-face culling: only the sides of the walls facing the camera.
    view_direction = camera.view_direction()
    visible = [panel for panel in panels if panel.faces_camera(view_direction)]
    # Painter's algorithm: farthest (largest depth) first.
    for panel in sorted(
        visible, key=lambda panel: panel.depth(screen_points), reverse=True
    ):
        panel.draw(screen, screen_points, scene.points)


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


def _wall_solid(
    scene: _Scene, room: RoomPlan, index: int, openings: Sequence[Opening]
) -> List[_Panel]:
    """Interior face, exterior face, top and opening reveals of one wall.

    The wall is a solid block between its interior face (on the floor
    outline) and its exterior face (``thickness`` metres outwards), with
    a rectangular hole for every door / window.
    """
    wall = room.walls[index]
    height = room.wall_height
    thickness = room.wall_thickness
    nx, ny = room.interior_normal(index)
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
        return panels  # paper-thin wall: no exterior face, top or reveals

    # Exterior face: may be longer or shorter than the interior one,
    # depending on the corners (see RoomPlan.outer_range).
    outer_first, outer_last = room.outer_range(index)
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

    # Reveals: the faces inside each hole, through the wall thickness.
    for opening in openings:
        sill, top = opening.sill, opening.top
        # Left and right sides of the hole; their normals point into the
        # hole (+direction at the start, -direction at the end).
        for distance, sign in ((opening.start, 1.0), (opening.end, -1.0)):
            corners = [
                inner(distance, sill),
                outer(distance, sill),
                outer(distance, top),
                inner(distance, top),
            ]
            panels.append(
                _Panel(
                    corners,
                    WALL_COLOR,
                    list(zip(corners, corners[1:] + corners[:1])),
                    normal=(dx * sign, dy * sign, 0.0),
                )
            )
        # Bottom (sill, facing up) and top (lintel, facing down) of the
        # hole. A door's bottom is at floor level, so it gets the floor colour.
        for z, up, color in (
            (sill, 1.0, FLOOR_COLOR if sill <= _TOLERANCE else WALL_COLOR),
            (top, -1.0, WALL_COLOR),
        ):
            corners = [
                inner(opening.start, z),
                inner(opening.end, z),
                outer(opening.end, z),
                outer(opening.start, z),
            ]
            panels.append(
                _Panel(
                    corners,
                    color,
                    list(zip(corners, corners[1:] + corners[:1])),
                    normal=(0.0, 0.0, up),
                )
            )
    return panels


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
    bounding box) which is then blended onto the screen.
    """
    left = min(x for x, _ in vertices)
    top = min(y for _, y in vertices)
    width = max(x for x, _ in vertices) - left + 1
    height = max(y for _, y in vertices) - top + 1
    if width <= 1 or height <= 1:
        return
    overlay = pygame.Surface((width, height), pygame.SRCALPHA)
    # Vertices shifted so the bounding box starts at (0, 0) of the overlay.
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
