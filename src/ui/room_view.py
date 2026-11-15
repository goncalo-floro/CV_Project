"""3D room geometry projection and drawing helpers."""

from __future__ import annotations

from math import ceil, cos, floor, pi, sin
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence, Tuple

import pygame

from .camera import OrbitCamera, Point3D, ScreenPoint, cross, dot, normalize


if __package__ and __package__.startswith("src."):
    from ..room_input import DOOR
else:
    from room_input import DOOR

if TYPE_CHECKING:
    from src.room_input.models import Opening, Point, RoomPlan, Wall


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
GLASS_ALPHA = 85

GRID_SPACING = 1.0
# Walls are split into narrow vertical strips so that the painter's
# algorithm (sorting faces by depth) stays correct in concave rooms.
_STRIP_WIDTH = 0.5
_DOOR_SWING_STEPS = 12
_OUTLINE_INSET = 0.03
_TOLERANCE = 1e-6
_LIGHT_DIRECTION = normalize((-0.45, -0.55, 0.7))
_Color = Tuple[int, int, int]
_Edge = Tuple[int, int]
_PointAt = Callable[[float, float], int]


class _Scene:
    """World-space points shared by every face, projected in one call."""

    def __init__(self) -> None:
        self.points: List[Point3D] = []

    def add(self, point: Point3D) -> int:
        self.points.append(point)
        return len(self.points) - 1


class _Panel:
    """A planar quad sorted by depth and drawn with the painter's algorithm."""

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
        return self.normal is None or dot(self.normal, view_direction) < 0

    def depth(self, screen_points: List[ScreenPoint]) -> float:
        return sum(screen_points[index][2] for index in self.corners) / len(
            self.corners
        )

    def draw(
        self,
        screen: pygame.Surface,
        screen_points: List[ScreenPoint],
        world_points: List[Point3D],
    ) -> None:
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
    wall_height = room.wall_height
    if wall_height <= 0 or area.width <= 0 or area.height <= 0:
        return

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

    min_x = min(x for x, _ in outer_vertices)
    max_x = max(x for x, _ in outer_vertices)
    min_y = min(y for _, y in outer_vertices)
    max_y = max(y for _, y in outer_vertices)
    target = ((min_x + max_x) / 2, (min_y + max_y) / 2, wall_height / 2)
    screen_points = camera.project_points(scene.points, target, area, fit_count)
    if not screen_points:
        return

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
    for panel in sorted(
        visible, key=lambda panel: panel.depth(screen_points), reverse=True
    ):
        panel.draw(screen, screen_points, scene.points)


def floor_grid(
    room: RoomPlan, spacing: float = GRID_SPACING
) -> List[Tuple[Point, Point]]:
    """Metre grid lines clipped to the floor outline (works for any simple polygon)."""
    vertices = room.vertices
    edges = list(zip(vertices, vertices[1:] + vertices[:1]))
    min_x, min_y, max_x, max_y = room.bounds
    segments: List[Tuple[Point, Point]] = []
    for axis, low, high in ((0, min_x, max_x), (1, min_y, max_y)):
        other = 1 - axis
        step = floor(low / spacing) + 1
        while step * spacing < high - _TOLERANCE:
            value = step * spacing
            step += 1
            if value <= low + _TOLERANCE:
                continue
            crossings = []
            for first, second in edges:
                if (first[axis] <= value < second[axis]) or (
                    second[axis] <= value < first[axis]
                ):
                    t = (value - first[axis]) / (second[axis] - first[axis])
                    crossings.append(
                        first[other] + t * (second[other] - first[other])
                    )
            crossings.sort()
            for enter, leave in zip(crossings[0::2], crossings[1::2]):
                if axis == 0:
                    segments.append(((value, enter), (value, leave)))
                else:
                    segments.append(((enter, value), (leave, value)))
    return segments


def _inset_outline(room: RoomPlan, distance: float) -> List[Point]:
    """Floor outline moved ``distance`` metres into the room (mitred corners)."""
    count = len(room.walls)
    normals = [room.interior_normal(index) for index in range(count)]
    inset = []
    for index, (x, y) in enumerate(room.vertices):
        before, after = normals[index - 1], normals[index]
        factor = distance / max(0.2, 1.0 + dot((*before, 0.0), (*after, 0.0)))
        inset.append(
            (x + (before[0] + after[0]) * factor, y + (before[1] + after[1]) * factor)
        )
    return inset


def _wall_solid(
    scene: _Scene, room: RoomPlan, index: int, openings: Sequence[Opening]
) -> List[_Panel]:
    """Interior face, exterior face, top and opening reveals of one wall."""
    wall = room.walls[index]
    height = room.wall_height
    thickness = room.wall_thickness
    nx, ny = room.interior_normal(index)
    dx, dy = wall.direction

    def inner(distance: float, z: float) -> int:
        x, y = wall.point_at(distance)
        return scene.add((x, y, z))

    def outer(distance: float, z: float) -> int:
        x, y = wall.point_at(distance)
        return scene.add((x - nx * thickness, y - ny * thickness, z))

    panels = _face_panels(
        inner, 0.0, wall.length, openings, height, (nx, ny, 0.0)
    )
    if thickness <= _TOLERANCE:
        return panels

    outer_first, outer_last = room.outer_range(index)
    panels += _face_panels(
        outer, outer_first, outer_last, openings, height, (-nx, -ny, 0.0)
    )

    # Top of the wall, in strips that follow the mitred corners.
    count = max(1, ceil(wall.length / _STRIP_WIDTH - 1e-9))
    for strip in range(count):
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
                [(corners[0], corners[1]), (corners[2], corners[3])],
                normal=(0.0, 0.0, 1.0),
            )
        )

    # Reveals: the faces inside each hole, through the wall thickness.
    for opening in openings:
        sill, top = opening.sill, opening.top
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
    """
    cuts = sorted(
        {
            first,
            last,
            *(o.start for o in openings if first < o.start < last),
            *(o.end for o in openings if first < o.end < last),
        }
    )

    rectangles = []
    for left, right in zip(cuts, cuts[1:]):
        if right - left <= _TOLERANCE:
            continue
        middle = (left + right) / 2
        hole = next(
            (o for o in openings if o.start <= middle <= o.end), None
        )
        if hole is None:
            rectangles.append((left, right, 0.0, height))
            continue
        if hole.sill > _TOLERANCE:
            rectangles.append((left, right, 0.0, hole.sill))
        if hole.top < height - _TOLERANCE:
            rectangles.append((left, right, hole.top, height))

    panels = []
    for left, right, bottom, top in rectangles:
        count = max(1, ceil((right - left) / _STRIP_WIDTH - 1e-9))
        for strip in range(count):
            a = left + (right - left) * strip / count
            b = left + (right - left) * (strip + 1) / count
            corners = [point(a, bottom), point(b, bottom), point(b, top), point(a, top)]
            edges: List[_Edge] = [
                (corners[0], corners[1]),
                (corners[3], corners[2]),
            ]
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
    """Height ranges of a strip side that are real edges (face ends or hole sides)."""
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
    """Door leaf hinged at the opening start, open 90 degrees into the room."""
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
    return _Panel(corners, DOOR_COLOR, edges)


def _door_swing(
    scene: _Scene, wall: Wall, opening: Opening, normal: Point
) -> List[int]:
    """Quarter-circle swing arc on the floor, as in architectural plans."""
    hinge = wall.point_at(opening.start)
    direction = wall.direction
    ids = []
    for step in range(_DOOR_SWING_STEPS + 1):
        angle = (pi / 2) * step / _DOOR_SWING_STEPS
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
    """Translucent glass in the middle of the wall, with a frame and mullion."""
    offset = thickness / 2

    def point(distance: float, height: float) -> int:
        x, y = wall.point_at(distance)
        return scene.add((x - normal[0] * offset, y - normal[1] * offset, height))

    corners = [
        point(opening.start, opening.sill),
        point(opening.end, opening.sill),
        point(opening.end, opening.top),
        point(opening.start, opening.top),
    ]
    edges = list(zip(corners, corners[1:] + corners[:1]))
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
    left = min(x for x, _ in vertices)
    top = min(y for _, y in vertices)
    width = max(x for x, _ in vertices) - left + 1
    height = max(y for _, y in vertices) - top + 1
    if width <= 1 or height <= 1:
        return
    overlay = pygame.Surface((width, height), pygame.SRCALPHA)
    pygame.draw.polygon(
        overlay, (*color, alpha), [(x - left, y - top) for x, y in vertices]
    )
    screen.blit(overlay, (left, top))


def _shade_face(color: _Color, points: List[Point3D]) -> _Color:
    normal = None
    for index in range(1, len(points) - 1):
        candidate = cross(
            _subtract(points[index], points[0]),
            _subtract(points[index + 1], points[0]),
        )
        if dot(candidate, candidate) > 1e-12:
            normal = normalize(candidate)
            break
    if normal is None:
        raise ValueError("Room face must contain three non-collinear points.")
    brightness = 0.48 + 0.52 * abs(dot(normal, _LIGHT_DIRECTION))
    return tuple(round(channel * brightness) for channel in color)


def _subtract(first: Point3D, second: Point3D) -> Point3D:
    return (
        first[0] - second[0],
        first[1] - second[1],
        first[2] - second[2],
    )
