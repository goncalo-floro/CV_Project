"""3D room geometry projection and drawing helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Tuple

import pygame

from .camera import OrbitCamera, Point3D, cross, dot, normalize


if TYPE_CHECKING:
    from src.room_input.models import RoomPlan


DEFAULT_WALL_HEIGHT = 2.7
FLOOR_COLOR = (64, 83, 102)
WALL_COLOR = (124, 160, 190)
EDGE_COLOR = (25, 32, 42)
_LIGHT_DIRECTION = normalize((-0.45, -0.55, 0.7))
_Color = Tuple[int, int, int]
_Face = Tuple[List[Point3D], _Color]


def draw_room(
    screen: pygame.Surface,
    room: RoomPlan,
    area: pygame.Rect,
    camera: OrbitCamera,
    wall_height: float = DEFAULT_WALL_HEIGHT,
) -> None:
    if wall_height <= 0 or area.width <= 0 or area.height <= 0:
        return

    floor = [(x, y, 0.0) for x, y in room.vertices]
    faces: List[_Face] = [(floor, FLOOR_COLOR)]
    for wall in room.walls:
        start_x, start_y = wall.start
        end_x, end_y = wall.end
        faces.append(
            (
                [
                    (start_x, start_y, 0.0),
                    (end_x, end_y, 0.0),
                    (end_x, end_y, wall_height),
                    (start_x, start_y, wall_height),
                ],
                WALL_COLOR,
            )
        )

    points = [point for face, _ in faces for point in face]
    min_x, min_y, max_x, max_y = room.bounds
    target = ((min_x + max_x) / 2, (min_y + max_y) / 2, wall_height / 2)
    screen_points = camera.project_points(points, target, area)
    if not screen_points:
        return
    projected = dict(zip(points, screen_points))

    draw_faces = []
    for face, base_color in faces:
        projected_face = [projected[point] for point in face]
        depth = sum(point[2] for point in projected_face) / len(projected_face)
        draw_faces.append((depth, face, projected_face, base_color))

    for _, face, projected_face, base_color in sorted(
        draw_faces, key=lambda item: item[0], reverse=True
    ):
        screen_vertices = [(point[0], point[1]) for point in projected_face]
        color = _shade_face(base_color, face)
        pygame.draw.polygon(screen, color, screen_vertices)
        pygame.draw.lines(
            screen, EDGE_COLOR, True, screen_vertices, width=2
        )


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
