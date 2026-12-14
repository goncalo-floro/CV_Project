"""Reflected light: one lux estimate for the whole room (integrating
sphere, docs/lux/README.md section 9). Furniture is left out."""

from math import cos, radians
from typing import Any, Dict, Sequence, Tuple

import numpy as np

from .gpu_scene import CEILING_COLOR, FLOOR_COLOR, WALL_COLOR

GLASS_REFLECTANCE = 0.08  # ~4 % per face; the rest leaves through the window
DOOR_REFLECTANCE = 0.0  # a hole
DIRECTIONS = 4096


def luminance(rgb: Sequence[float]) -> float:
    """Y of a linear RGB colour (Rec. 709 weights)."""
    r, g, b = rgb
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


FLOOR_REFLECTANCE = luminance(FLOOR_COLOR)
WALL_REFLECTANCE = luminance(WALL_COLOR)
CEILING_REFLECTANCE = luminance(CEILING_COLOR)


def _fibonacci_sphere(count: int) -> np.ndarray:
    """``count`` unit vectors spread evenly over the sphere."""
    i = np.arange(count) + 0.5
    z = 1.0 - 2.0 * i / count
    angle = np.pi * (1.0 + 5.0**0.5) * i
    radius = np.sqrt(1.0 - z * z)
    return np.stack((radius * np.cos(angle), radius * np.sin(angle), z), axis=1)


_SPHERE = _fibonacci_sphere(DIRECTIONS)


def _openings_area(room: Any) -> Tuple[float, float]:
    windows = sum(o.width * o.height for o in room.windows)
    doors = sum(o.width * o.height for o in room.doors)
    return windows, doors


def room_surfaces(room: Any) -> Tuple[float, float]:
    """``(A, rho_avg)``: total area (m2) and area-weighted reflectance."""
    outline = room.vertex_array
    perimeter = float(np.linalg.norm(np.roll(outline, -1, axis=0) - outline, axis=1).sum())
    floor = room.area_m2
    walls = perimeter * room.wall_height
    partitions = sum(2 * wall.length for wall in room.interior_walls) * room.wall_height
    windows, doors = _openings_area(room)
    area = 2 * floor + walls + partitions
    reflected = (
        floor * FLOOR_REFLECTANCE
        + floor * CEILING_REFLECTANCE
        + (walls - windows - doors + partitions) * WALL_REFLECTANCE
        + windows * GLASS_REFLECTANCE
        + doors * DOOR_REFLECTANCE
    )
    return area, reflected / area


def _segments(room: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Starts, ends (M, 2) and outer-wall index (-1 for partitions)."""
    outline = room.vertex_array
    starts, ends = [outline], [np.roll(outline, -1, axis=0)]
    index = [np.arange(len(outline))]
    for wall in room.interior_walls:
        footprint = wall.footprint()
        starts.append(footprint)
        ends.append(np.roll(footprint, -1, axis=0))
        index.append(np.full(len(footprint), -1))
    return np.concatenate(starts), np.concatenate(ends), np.concatenate(index)


def _beam_weights(light: Any) -> np.ndarray:
    """How much of the flux leaves in each direction of ``_SPHERE``."""
    if hasattr(light, "direction"):
        axis = np.asarray(tuple(light.direction), dtype=np.float64)
        axis /= np.linalg.norm(axis)
        cos_outer = cos(radians(light.outer_angle_deg))
        cos_inner = cos(radians(min(light.inner_angle_deg, light.outer_angle_deg)))
        t = np.clip((_SPHERE @ axis - cos_outer) / max(cos_inner - cos_outer, 1e-9), 0.0, 1.0)
        return t * t * (3 - 2 * t)  # the shader's smoothstep
    if getattr(light, "downward", False):
        return np.maximum(-_SPHERE[:, 2], 0.0)  # Lambertian, cos from straight down
    return np.ones(len(_SPHERE))


def first_reflectance(room: Any, light: Any) -> float:
    """Reflectance of the surfaces the light hits first, weighted by its beam."""
    origin = np.asarray(tuple(light.position), dtype=np.float64)
    d = _SPHERE
    with np.errstate(divide="ignore", invalid="ignore"):
        t_plane = np.where(
            d[:, 2] < 0, -origin[2] / d[:, 2], (room.wall_height - origin[2]) / d[:, 2]
        )
    rho = np.where(d[:, 2] < 0, FLOOR_REFLECTANCE, CEILING_REFLECTANCE)

    starts, ends, wall_index = _segments(room)
    edge = ends - starts  # (M, 2)
    to_start = starts - origin[:2]  # (M, 2)
    denom = d[:, None, 0] * edge[None, :, 1] - d[:, None, 1] * edge[None, :, 0]  # (N, M)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (to_start[:, 0] * edge[:, 1] - to_start[:, 1] * edge[:, 0])[None, :] / denom
        s = (to_start[None, :, 0] * d[:, None, 1] - to_start[None, :, 1] * d[:, None, 0]) / denom
    t = np.where((np.abs(denom) > 1e-12) & (t > 1e-6) & (s >= 0) & (s <= 1), t, np.inf)
    nearest = np.argmin(t, axis=1)
    rows = np.arange(len(d))
    t_wall = t[rows, nearest]
    hits_wall = t_wall < t_plane

    wall_rho = np.full(len(d), WALL_REFLECTANCE)
    along = s[rows, nearest] * np.linalg.norm(edge[nearest], axis=1)
    height = origin[2] + t_wall * d[:, 2]
    for opening in room.openings:
        inside = (
            (wall_index[nearest] == opening.wall_index)
            & (along >= opening.start)
            & (along <= opening.end)
            & (height >= opening.sill)
            & (height <= opening.top)
        )
        hole = GLASS_REFLECTANCE if opening.kind == "window" else DOOR_REFLECTANCE
        wall_rho = np.where(inside, hole, wall_rho)
    rho = np.where(hits_wall, wall_rho, rho)

    weights = _beam_weights(light)
    total = weights.sum()
    return float((weights * rho).sum() / total) if total > 0 else 0.0


_cache: Dict[tuple, Tuple[Any, float]] = {}


def _light_key(light: Any) -> tuple:
    key = (tuple(light.position), getattr(light, "downward", False))
    if hasattr(light, "direction"):
        key += (tuple(light.direction), light.inner_angle_deg, light.outer_angle_deg)
    return key


def ambient_lux(room: Any, lights: Sequence[Any]) -> float:
    """Reflected lux, the same everywhere in the room (0 without lights)."""
    if room is None or not lights:
        return 0.0
    if len(_cache) > 512:
        _cache.clear()
    reflected = 0.0
    for light in lights:
        key = (id(room), _light_key(light))
        entry = _cache.get(key)
        if entry is None or entry[0] is not room:
            entry = (room, first_reflectance(room, light))
            _cache[key] = entry
        reflected += light.flux_lm * entry[1]
    area, rho_avg = room_surfaces(room)
    return reflected / (area * (1 - rho_avg))
