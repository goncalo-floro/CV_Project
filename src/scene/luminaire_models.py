"""The 3D models of the luminaires (``models/luminaires/*.glb``, made in Blender).

A model has up to three groups (empties in the file), placed separately so
that one file fits any lamp height:

* ``head``: its origin is the light itself (``PlacedLight.position``);
* ``base``: its origin is what the lamp stands on (floor or furniture top);
* ``pole``: goes from z = 0 to z = 1 and is stretched from the base to the
  light.

Ceiling lights only have a ``head``; the ceiling is ``CEILING_GAP`` above
its origin. Materials with an emissive factor glow in the light's colour.

The models are only looked at: they are never shadow casters, so a lamp
does not block its own light, and shadows and lux are the same with or
without them.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import cos, sin
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
import trimesh

from .catalog import (
    MODELS_DIR,
    CatalogError,
    DetailedPart,
    _descendants,
    _load_scene,
    _Y_UP_TO_Z_UP,
    detailed_part,
)

if TYPE_CHECKING:
    from .luminaires import PlacedLight

BASE, POLE, HEAD = "base", "pole", "head"
FURNITURE_SCALE = 0.6  # a lamp on a piece of furniture is a smaller one


@dataclass(eq=False)
class LuminairePart:
    """One mesh of a model, in the coordinates of its ``group``.

    ``glow``: 0 for ordinary surfaces, up to 1 for the ones that shine
    (bulb, lamp shade)."""

    group: str
    mesh: DetailedPart
    glow: float


@lru_cache(maxsize=None)
def luminaire_parts(file: Optional[str]) -> Optional[List[LuminairePart]]:
    """The parts of ``file`` (relative to ``models/``), read once. ``None``
    without a file or if it cannot be read (the reason is printed once)."""
    if not file:
        return None
    try:
        return _read_parts(MODELS_DIR / file)
    except Exception as error:  # noqa: BLE001 - the light still works without a model
        print("Aviso (luminária '{}'): sem modelo 3D: {}".format(file, error))
        return None


def _read_parts(path: Path) -> List[LuminairePart]:
    scene = _load_scene(path)
    graph = scene.graph
    to_z_up = _Y_UP_TO_Z_UP
    parts = []
    for group in (BASE, POLE, HEAD):
        if group not in graph.nodes:
            continue
        # Undo the group's own place in the file: only the mesh's place
        # inside the group matters.
        to_group = np.linalg.inv(graph[group][0])
        for node in sorted(_descendants(graph, group) & set(graph.nodes_geometry)):
            transform, name = graph[node]
            mesh = scene.geometry[name]
            if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
                continue
            part = detailed_part(to_z_up @ to_group @ transform, mesh)
            emissive = getattr(part.material, "emissiveFactor", None)
            glow = 0.0 if emissive is None else float(np.max(emissive))
            parts.append(LuminairePart(group, part, glow))
    if not parts:
        raise CatalogError("não há malhas nos grupos base, pole ou head")
    return parts


@lru_cache(maxsize=None)
def _head_corners(file: Optional[str]) -> Optional[np.ndarray]:
    """The 8 corners of the box around the model's head, in its own coordinates."""
    points = [p.mesh.positions for p in luminaire_parts(file) or () if p.group == HEAD]
    if not points:
        return None
    stacked = np.vstack(points)
    low, high = stacked.min(axis=0), stacked.max(axis=0)
    return np.array(
        [(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    )


def head_bounds(light: PlacedLight) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Lowest and highest corner, in the world, of the box around the part
    of the model that surrounds the light (``None`` without a model)."""
    corners = _head_corners(light.preset.model)
    if corners is None:
        return None
    matrix = group_matrices(light)[HEAD]
    world = corners @ matrix[:3, :3].T + matrix[:3, 3]
    return world.min(axis=0), world.max(axis=0)


def group_matrices(light: PlacedLight) -> Dict[str, np.ndarray]:
    """Local -> world (``M @ p``) of each group of ``light``'s model."""
    x, y, z = light.position
    floor = light.floor_point[2]
    host = light.host
    scale = FURNITURE_SCALE if host is not None else 1.0
    angle = light.model_rotation
    c, s = cos(angle) * scale, sin(angle) * scale

    def place(origin_z: float, scale_z: float) -> np.ndarray:
        return np.array(
            [[c, -s, 0.0, x], [s, c, 0.0, y], [0.0, 0.0, scale_z, origin_z], [0.0, 0.0, 0.0, 1.0]]
        )

    return {BASE: place(floor, scale), POLE: place(floor, z - floor), HEAD: place(z, scale)}
