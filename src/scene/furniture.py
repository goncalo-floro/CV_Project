"""Furniture placed in the room and the collision rules for placing it.

Every piece of furniture stands on the floor, so collisions are tested in
2D, on the floor plane: each piece is represented by its footprint, the
rectangle of its bounding box seen from above (its *collision box*),
rotated with the piece. A position is valid when:

* the footprint is entirely inside the floor outline (it may touch the
  walls but not go through them), and
* it does not overlap the footprint of another piece, nor an interior
  wall, nor the area a door needs to swing open, nor the person
  (:class:`Player`).

The person is a circle on the floor (the first-person body). It has its
own rule, :meth:`FurnitureLayout.can_stand`: inside the room, away from
the walls (interior ones too, except through their doors) and from every
footprint. So the two never overlap, whichever
of them is moved.

Lights (``scene.luminaires``) live in the layout too (:attr:`FurnitureLayout.lights`):
the foot of a floor lamp is an obstacle for furniture and the person, and
a light attached to a piece is removed with it.

Touching is allowed: the footprints are shrunk by :data:`_CONTACT_GAP`
before testing, so pieces can stand flush against a wall or each other.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin
from typing import TYPE_CHECKING, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .catalog import FurnitureModel
from .doors import InteriorDoors

if TYPE_CHECKING:
    from src.room_input.models import InteriorWall, RoomPlan
    from src.scene.luminaires import PlacedLight


# Overlaps smaller than this (1 mm) are ignored, so flush contact is valid.
_CONTACT_GAP = 0.001
PLAYER_RADIUS = 0.25  # metres: the person's body on the floor
# In a narrow doorway the person turns sideways to leave this much room on
# each side, so that every door can be crossed.
_DOORWAY_MARGIN = 0.1
_SPAWN_SEARCH_STEP = 0.1  # grid used to look for a free spot for the person
_Polygon = np.ndarray  # (K, 2) convex or simple polygon, metres


@dataclass(eq=False)
class PlacedFurniture:
    """One piece of furniture in the room.

    Attributes:
        model: The catalogue model it is an instance of.
        x, y: Floor position of the footprint centre, in metres.
        rotation: Rotation around the vertical axis, in radians.
    """

    model: FurnitureModel
    x: float
    y: float
    rotation: float = 0.0

    def footprint(self) -> _Polygon:
        """The collision box seen from above: 4 corners, counter-clockwise."""
        return footprint(self.model, self.x, self.y, self.rotation)

    def world_vertices(self) -> np.ndarray:
        """Model vertices rotated and moved to the piece's position."""
        c, s = cos(self.rotation), sin(self.rotation)
        rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return self.model.vertices @ rotation.T + (self.x, self.y, 0.0)

    def box_corners(self) -> List[Tuple[float, float, float]]:
        """The 8 corners of the 3D collision box (bottom 4, then top 4)."""
        height = self.model.size[2]
        corners = self.footprint().tolist()
        return [(x, y, 0.0) for x, y in corners] + [
            (x, y, height) for x, y in corners
        ]


@dataclass(eq=False)
class Player:
    """The person who walks around the room in first person.

    Attributes:
        x, y: Floor position, in metres.
        yaw: Direction the person faces (radians, 0 = +X, counter-clockwise).
        radius: Size of the body (its collision circle).
    """

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    radius: float = PLAYER_RADIUS


def footprint(model: FurnitureModel, x: float, y: float, rotation: float) -> _Polygon:
    """Footprint corners of ``model`` placed at ``(x, y)`` with ``rotation``."""
    half_w, half_d = model.half_extents
    local = np.array(
        [[-half_w, -half_d], [half_w, -half_d], [half_w, half_d], [-half_w, half_d]]
    )
    c, s = cos(rotation), sin(rotation)
    return local @ np.array([[c, s], [-s, c]]) + (x, y)


class FurnitureLayout:
    """The furniture of one room, with the rules for where it can go."""

    def __init__(self, room: RoomPlan) -> None:
        self.room = room
        self.items: List[PlacedFurniture] = []
        # Placed with the rules of scene.luminaires (can_place_light).
        self.lights: List[PlacedLight] = []
        self._outline = np.asarray(room.vertices, dtype=np.float64)
        self._door_areas = _door_swing_areas(room)
        # Furniture may not stand on any part of an interior wall; the
        # person is only stopped by the solid parts (not the doorways).
        self._partitions = [wall.footprint() for wall in room.interior_walls]
        self._partition_solids = [
            piece for wall in room.interior_walls for piece in _solid_pieces(wall)
        ]
        self.doors = InteriorDoors(room)
        self.player = Player()
        self.spawn_player()

    def spawn_player(self) -> None:
        """Put the person where most of the room can be seen.

        The preferred spot is a third of the way back along the longer
        side of the room's bounding box, facing along that side. That spot
        may be outside the floor (L-shaped rooms) or inside a piece of
        furniture, so the free spot closest to it is searched on a 10 cm
        grid (see :meth:`can_stand`).
        """
        min_x, min_y, max_x, max_y = self.room.bounds
        cx, cy = (min_x + max_x) / 2, (min_y + max_y) / 2
        if max_x - min_x >= max_y - min_y:
            direction, extent = (1.0, 0.0), max_x - min_x
        else:
            direction, extent = (0.0, 1.0), max_y - min_y
        want_x = cx - direction[0] * extent / 3
        want_y = cy - direction[1] * extent / 3
        candidates = [
            (float(x), float(y))
            for x in np.arange(min_x, max_x, _SPAWN_SEARCH_STEP)
            for y in np.arange(min_y, max_y, _SPAWN_SEARCH_STEP)
        ]
        candidates.sort(key=lambda p: (p[0] - want_x) ** 2 + (p[1] - want_y) ** 2)
        radius = self.player.radius
        x, y = next(
            (p for p in candidates if self.can_stand(p[0], p[1], radius)), (cx, cy)
        )
        self.player.x, self.player.y = x, y
        self.player.yaw = float(np.arctan2(direction[1], direction[0]))

    def can_place(
        self,
        model: FurnitureModel,
        x: float,
        y: float,
        rotation: float,
        ignore: Optional[PlacedFurniture] = None,
    ) -> bool:
        """Whether ``model`` fits at ``(x, y, rotation)``.

        ``ignore`` is left out of the test: it is the piece being moved,
        which must not collide with its own old position. The piece must
        not cover the person either.
        """
        box = _shrink(footprint(model, x, y, rotation), _CONTACT_GAP)
        if not _inside_polygon(box, self._outline):
            return False
        half_w, half_d = model.half_extents
        player = self.player
        if (
            _point_rect_distance(
                np.array((player.x, player.y)), x, y, rotation, half_w, half_d
            )
            < player.radius
        ):
            return False
        for light in self.lights:  # the foot of a floor lamp
            foot = light.foot()
            if foot is not None and (
                _point_rect_distance(np.array(foot[:2]), x, y, rotation, half_w, half_d)
                < foot[2]
            ):
                return False
        obstacles: Iterable[_Polygon] = (
            self._door_areas
            + self._partitions
            + [item.footprint() for item in self.items if item is not ignore]
        )
        return not any(_convex_overlap(box, other) for other in obstacles)

    def can_stand(self, x: float, y: float, radius: float) -> bool:
        """Whether a person (a circle of ``radius`` on the floor) fits at ``(x, y)``.

        The centre must be inside the room, at least ``radius`` from every
        wall (the solid parts of the interior walls included), and at least
        ``radius`` from every footprint (collision box). Door swing areas
        and doorways do not count: people walk through them.
        """
        point = np.array((x, y))
        if not point_in_polygon(point, self._outline):
            return False
        for a, b in zip(self._outline, np.roll(self._outline, -1, axis=0)):
            if _point_segment_distance(point, a, b) < radius:
                return False
        body = self._doorway_radius(point, radius)
        for piece in self._partition_solids:
            if _point_polygon_distance(point, piece) < body:
                return False
        for light in self.lights:  # the foot of a floor lamp
            foot = light.foot()
            if foot is not None and np.hypot(x - foot[0], y - foot[1]) < radius + foot[2]:
                return False
        return all(
            _point_box_distance(point, item) >= radius for item in self.items
        )

    def _doorway_radius(self, point: np.ndarray, radius: float) -> float:
        """``radius``, or less if ``point`` is in the doorway of a narrow
        interior door (e.g. the 50 cm ones of toilet cubicles)."""
        for wall in self.room.interior_walls:
            offset = point - np.array(wall.start)
            if abs(offset @ np.array(wall.normal)) > wall.thickness / 2 + radius:
                continue
            along = offset @ np.array(wall.direction)
            for door in wall.doors:
                if door.start < along < door.end:
                    return min(radius, max(0.0, door.width / 2 - _DOORWAY_MARGIN))
        return radius

    def add(self, item: PlacedFurniture) -> None:
        self.items.append(item)

    def remove(self, item: PlacedFurniture) -> None:
        """Remove a piece and the lights attached to it."""
        self.items.remove(item)
        self.lights = [light for light in self.lights if light.host is not item]

    def add_light(self, light: PlacedLight) -> None:
        self.lights.append(light)

    def remove_light(self, light: PlacedLight) -> None:
        self.lights.remove(light)

    def switch_all_lights(self) -> None:
        """Every light off; or, if none is on, every light on."""
        on = not any(light.on for light in self.lights)
        for light in self.lights:
            light.on = on


def _point_segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Distance from ``point`` to the segment ``ab``."""
    ab = b - a
    t = float(np.clip((point - a) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(point - (a + t * ab)))


def _point_box_distance(point: np.ndarray, item: PlacedFurniture) -> float:
    """Distance from ``point`` to a piece's footprint (0 if inside it).

    The point is moved into the box's own axes (undoing its rotation);
    there the box is axis-aligned and the distance is the length of the
    part of the offset that sticks out of the half extents.
    """
    half_w, half_d = item.model.half_extents
    return _point_rect_distance(point, item.x, item.y, item.rotation, half_w, half_d)


def _point_rect_distance(
    point: np.ndarray,
    x: float,
    y: float,
    rotation: float,
    half_w: float,
    half_d: float,
) -> float:
    """Distance from ``point`` to a rotated rectangle (0 if inside it)."""
    c, s = cos(rotation), sin(rotation)
    dx, dy = point[0] - x, point[1] - y
    local_x, local_y = c * dx + s * dy, -s * dx + c * dy
    out_x = max(abs(local_x) - half_w, 0.0)
    out_y = max(abs(local_y) - half_d, 0.0)
    return float(np.hypot(out_x, out_y))


def _door_swing_areas(room: RoomPlan) -> List[_Polygon]:
    """Square in front of every door, where its leaf swings (kept free).

    It matches the swing arc drawn on the floor: ``width`` metres along the
    wall and ``width`` metres into the room (for an interior wall, from
    the side its normal points to, where the leaf is drawn).
    """
    hinged = [
        (room.walls[door.wall_index], room.interior_normal(door.wall_index), door)
        for door in room.doors
    ]
    hinged += [
        (wall.side(1.0), wall.normal, door)
        for wall in room.interior_walls
        for door in wall.doors
    ]
    areas = []
    for wall, (nx, ny), door in hinged:
        start = np.array(wall.point_at(door.start))
        end = np.array(wall.point_at(door.end))
        depth = np.array((nx, ny)) * door.width
        areas.append(np.array([start, end, end + depth, start + depth]))
    return areas


def _solid_pieces(wall: InteriorWall) -> List[_Polygon]:
    """Footprints of the parts of an interior wall a person cannot cross:
    the wall without its doorways (windows still block)."""
    cuts = [0.0]
    for door in wall.doors:
        cuts += [door.start, door.end]
    cuts.append(wall.length)
    nx, ny = wall.normal
    half = np.array((nx, ny)) * wall.thickness / 2
    pieces = []
    for start, end in zip(cuts[0::2], cuts[1::2]):
        if end - start <= 1e-6:
            continue
        a, b = np.array(wall.point_at(start)), np.array(wall.point_at(end))
        pieces.append(np.array([a - half, b - half, b + half, a + half]))
    return pieces


def _point_polygon_distance(point: np.ndarray, polygon: _Polygon) -> float:
    """Distance from ``point`` to a convex polygon (0 if inside it)."""
    if _point_in_convex(point, polygon):
        return 0.0
    return min(
        _point_segment_distance(point, a, b)
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0))
    )


def _shrink(rectangle: _Polygon, distance: float) -> _Polygon:
    """Move each corner of a rectangle ``distance`` towards its centre (per axis)."""
    center = rectangle.mean(axis=0)
    # The two edge directions of the rectangle, normalised.
    u = rectangle[1] - rectangle[0]
    v = rectangle[3] - rectangle[0]
    u /= max(np.linalg.norm(u), 1e-12)
    v /= max(np.linalg.norm(v), 1e-12)
    offsets = rectangle - center
    du = np.sign(offsets @ u)[:, None] * u * distance
    dv = np.sign(offsets @ v)[:, None] * v * distance
    return rectangle - du - dv


def _inside_polygon(box: _Polygon, outline: _Polygon) -> bool:
    """Whether the convex ``box`` lies entirely inside the simple polygon ``outline``.

    All its corners must be inside, and no box edge may cross an outline
    edge (in a concave room the corners can all be inside while a wall
    corner pokes into the box).
    """
    if not all(point_in_polygon(point, outline) for point in box):
        return False
    box_edges = list(zip(box, np.roll(box, -1, axis=0)))
    outline_edges = list(zip(outline, np.roll(outline, -1, axis=0)))
    if any(
        _segments_cross(a, b, c, d) for a, b in box_edges for c, d in outline_edges
    ):
        return False
    # A wall corner strictly inside the box (box edges then cross nothing
    # only if the corner is a spike, but check anyway).
    return not any(_point_in_convex(point, box) for point in outline)


def point_in_polygon(point: Sequence[float], polygon: _Polygon) -> bool:
    """Even-odd ray casting test (a ray towards +x counts edge crossings)."""
    x, y = point
    inside = False
    for (x1, y1), (x2, y2) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if (y1 > y) != (y2 > y):
            crossing_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if crossing_x > x:
                inside = not inside
    return inside


def _point_in_convex(point: Sequence[float], polygon: _Polygon) -> bool:
    """Whether ``point`` is strictly inside a convex polygon (any winding)."""
    signs = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        signs.append(_cross(b - a, np.asarray(point) - a))
    return all(s > 0 for s in signs) or all(s < 0 for s in signs)


def _cross(u: np.ndarray, v: np.ndarray) -> float:
    return float(u[0] * v[1] - u[1] * v[0])


def _segments_cross(a, b, c, d) -> bool:
    """Whether segments ab and cd cross at a point inside both (not just touch)."""
    d1 = _cross(b - a, c - a)
    d2 = _cross(b - a, d - a)
    d3 = _cross(d - c, a - c)
    d4 = _cross(d - c, b - c)
    return d1 * d2 < 0 and d3 * d4 < 0


def _convex_overlap(first: _Polygon, second: _Polygon) -> bool:
    """Separating axis test for two convex polygons.

    Two convex shapes are apart if, along the normal of one of their
    edges, their projections do not overlap. If no such axis exists they
    overlap. Projections that only touch count as apart.
    """
    for polygon in (first, second):
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
            edge = b - a
            axis = np.array((-edge[1], edge[0]))
            p1 = first @ axis
            p2 = second @ axis
            if p1.max() <= p2.min() or p2.max() <= p1.min():
                return False
    return True
