"""Furniture catalogue: the 3D models listed in ``models/catalog.json``.

Each catalogue entry points to a glTF file (and, optionally, to one node of
it, for packs that hold several objects in one scene). Loading an entry:

1. reads the glTF with Trimesh and applies every node transform, so the
   vertices are in metres in the file's world space;
2. turns glTF's Y-up axes into the program's Z-up ones (+90 degrees
   around X);
3. moves the model so that its footprint is centred on the origin and its
   base sits on the floor (z = 0), which makes placing and rotating it
   in the room a matter of one translation and one rotation around Z;
4. gives each triangle one flat colour, sampled from the base-colour
   texture, because the current renderer fills flat polygons;
5. simplifies the mesh (vertex clustering), which keeps the preview
   light (it was needed when the preview was drawn on the CPU).

The full-detail meshes and PBR textures are still in the glTF files for
the render pipeline; only this preview mesh is simplified. Each model
remembers where it came from (``source``, ``node``) and how far it was moved
in step 3 (``origin_offset``), so :func:`load_detailed_parts` can rebuild
the full-detail meshes in exactly the same place. Every glTF file is read
once (:func:`_load_scene` caches it) and shared by both loaders.
"""

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import trimesh


# <project>/models: folder of the catalogue and of the model files.
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
CATALOG_PATH = MODELS_DIR / "catalog.json"

# Size of the vertex-clustering grid cells, in metres: vertices closer than
# this are merged. 1.5 cm keeps chair legs and table edges recognisable.
SIMPLIFY_CELL = 0.015

# glTF is Y-up, the program is Z-up: (x, y, z) -> (x, -z, y).
_Y_UP_TO_Z_UP = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
_DEFAULT_COLOR = (180, 180, 180)  # for meshes without colour information


class CatalogError(RuntimeError):
    """Raised when the catalogue file or one of its models cannot be read."""


@dataclass
class FurnitureModel:
    """One piece of furniture, ready to be placed in the room.

    Coordinates are metres, Z up, with the footprint centred on the origin
    and the base at z = 0.

    Attributes:
        id: Unique identifier from the catalogue.
        name: Name shown in the sidebar.
        vertices: ``(N, 3)`` vertex positions.
        faces: ``(M, 3)`` vertex indices of each triangle.
        face_colors: ``(M, 3)`` RGB colour of each triangle (0-255).
        face_alpha: ``(M,)`` opacity of each triangle (255 = opaque).
        size: ``(width, depth, height)``: extent along X, Y and Z.
        source: The glTF file it was loaded from (None if not from a file).
        node: The node of that file it is made of (None = the whole file).
        origin_offset: ``(3,)`` shift subtracted from the file's (Z-up)
            coordinates to centre the footprint and put the base at z = 0.
    """

    id: str
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    face_colors: np.ndarray
    face_alpha: np.ndarray
    size: Tuple[float, float, float]
    source: Optional[Path] = None
    node: Optional[str] = None
    origin_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def half_extents(self) -> Tuple[float, float]:
        """Half of the footprint's width (X) and depth (Y)."""
        return self.size[0] / 2, self.size[1] / 2


def load_catalog(path: Path = CATALOG_PATH) -> Tuple[List[FurnitureModel], List[str]]:
    """Load every model listed in the catalogue.

    A model that fails to load is skipped (the others are still usable);
    the reason is returned in the list of warnings.

    Raises:
        CatalogError: If the catalogue file itself is missing or invalid.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = data["items"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise CatalogError(
            "Não foi possível ler o catálogo {}: {}".format(path.name, error)
        ) from error

    models: List[FurnitureModel] = []
    warnings: List[str] = []
    for entry in entries:
        name = entry.get("name") or entry.get("id") or "?"
        try:
            # Each file is read once, even if several entries use it.
            file_path = (path.parent / entry["file"]).resolve()
            model = _build_model(
                entry.get("id", name), name, _load_scene(file_path), entry.get("node")
            )
            model.source = file_path
            models.append(model)
        except Exception as error:  # noqa: BLE001 - any loader error skips the model
            warnings.append("Modelo '{}' ignorado: {}".format(name, error))
    return models, warnings


@lru_cache(maxsize=16)
def _load_scene(path: Path) -> trimesh.Scene:
    """The glTF file at ``path``, read once and shared (catalogue loading
    and :func:`load_detailed_parts` use the same copy; nothing modifies it)."""
    return trimesh.load(path, force="scene")


def _selected_nodes(graph, node: Optional[str]) -> List[str]:
    """The geometry nodes that make up a model, in a fixed order: all of
    them (``node`` is None) or the ones at and below ``node``."""
    geometry_nodes = set(graph.nodes_geometry)
    if node is None:
        selected = geometry_nodes
    else:
        if node not in graph.nodes:
            raise CatalogError("o nó '{}' não existe no ficheiro".format(node))
        selected = {n for n in _descendants(graph, node) | {node} if n in geometry_nodes}
    if not selected:
        raise CatalogError("não há malhas para mostrar")
    return sorted(selected)


def _model_meshes(
    scene: trimesh.Scene, node: Optional[str]
) -> List[Tuple[np.ndarray, trimesh.Trimesh]]:
    """``(matrix, mesh)`` of every non-empty mesh of a model. ``matrix``
    takes the mesh's own coordinates to the program's Z-up world: the node
    transform, then Y-up -> Z-up."""
    parts = []
    for geometry_node in _selected_nodes(scene.graph, node):
        transform, geometry_name = scene.graph[geometry_node]
        mesh = scene.geometry[geometry_name]
        if isinstance(mesh, trimesh.Trimesh) and len(mesh.faces) > 0:
            parts.append((_Y_UP_TO_Z_UP @ transform, mesh))
    return parts


def _build_model(
    model_id: str, name: str, scene: trimesh.Scene, node: Optional[str]
) -> FurnitureModel:
    """Collect the meshes under ``node`` into one centred, simplified model."""
    all_vertices, all_faces, all_colors, all_alpha = [], [], [], []
    offset = 0
    for matrix, mesh in _model_meshes(scene, node):
        vertices = trimesh.transform_points(mesh.vertices, matrix)
        colors, alpha = _face_colors(mesh)
        all_vertices.append(vertices)
        all_faces.append(mesh.faces + offset)
        all_colors.append(colors)
        all_alpha.append(alpha)
        offset += len(vertices)
    if not all_vertices:
        raise CatalogError("não há malhas para mostrar")

    vertices = np.vstack(all_vertices)
    faces = np.vstack(all_faces)
    colors = np.vstack(all_colors)
    alpha = np.concatenate(all_alpha)

    # Centre the footprint on the origin and put the base on the floor.
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    origin_offset = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
    vertices = vertices - origin_offset
    size = tuple(float(value) for value in high - low)

    vertices, faces, colors, alpha = _simplify(
        vertices, faces, colors, alpha, SIMPLIFY_CELL
    )
    return FurnitureModel(
        id=model_id,
        name=name,
        vertices=vertices,
        faces=faces,
        face_colors=colors,
        face_alpha=alpha,
        size=size,
        node=node,
        origin_offset=origin_offset,
    )


@dataclass
class DetailedPart:
    """One full-detail mesh of a model (one glTF primitive), not simplified.

    Same coordinates as :attr:`FurnitureModel.vertices` (metres, Z up,
    footprint centred, base at z = 0).

    Attributes:
        positions: ``(N, 3)`` vertex positions.
        normals: ``(N, 3)`` unit vertex normals.
        uvs: ``(N, 2)`` texture coordinates, or None if the mesh has none.
        faces: ``(M, 3)`` vertex indices, counter-clockwise seen from the
            side the normals point to.
        material: The glTF material as Trimesh gives it (a ``PBRMaterial``),
            or None.
    """

    positions: np.ndarray
    normals: np.ndarray
    uvs: Optional[np.ndarray]
    faces: np.ndarray
    material: Any


def load_detailed_parts(model: FurnitureModel) -> List[DetailedPart]:
    """The full-detail meshes of ``model`` with their glTF materials, for
    the render pipeline (the preview and the collisions keep the
    simplified mesh). Placed exactly like the simplified mesh.

    Raises:
        CatalogError: If the model has no source file, or it cannot be read.
    """
    if model.source is None:
        raise CatalogError("o modelo '{}' não tem ficheiro".format(model.name))
    try:
        scene = _load_scene(Path(model.source))
    except Exception as error:  # noqa: BLE001 - any loader error
        raise CatalogError("não foi possível ler {}: {}".format(model.source, error)) from error

    return [
        detailed_part(matrix, mesh, model.origin_offset)
        for matrix, mesh in _model_meshes(scene, model.node)
    ]


def detailed_part(
    matrix: np.ndarray, mesh: trimesh.Trimesh, origin_offset: Any = 0.0
) -> DetailedPart:
    """``mesh`` moved by ``matrix``, then by minus ``origin_offset``."""
    positions = trimesh.transform_points(mesh.vertices, matrix) - origin_offset
    # Normals turn with the inverse transpose (right even with scaling),
    # then are made unit length again.
    linear = matrix[:3, :3]
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64) @ np.linalg.inv(linear)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(lengths, 1e-12)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if np.linalg.det(linear) < 0:
        # A mirroring transform flips the winding: flip it back, so the
        # front face is still the one the normals point out of.
        faces = faces[:, ::-1]
    uv = getattr(mesh.visual, "uv", None)
    uvs = np.asarray(uv, dtype=np.float64) if uv is not None and len(uv) == len(positions) else None
    return DetailedPart(
        positions=positions,
        normals=normals,
        uvs=uvs,
        faces=faces,
        material=getattr(mesh.visual, "material", None),
    )


def _descendants(graph, node: str) -> set:
    """All nodes below ``node`` in the scene tree."""
    children = graph.transforms.children
    found, pending = set(), [node]
    while pending:
        for child in children.get(pending.pop(), []):
            if child not in found:
                found.add(child)
                pending.append(child)
    return found


def _face_colors(mesh: trimesh.Trimesh) -> Tuple[np.ndarray, np.ndarray]:
    """One RGB colour and opacity per triangle, from the glTF material.

    The colour is the base-colour texture sampled at the triangle's three
    corners and its centre (averaged), times the material's base-colour
    factor. Without a texture only the factor is used.
    """
    count = len(mesh.faces)
    material = getattr(mesh.visual, "material", None)
    factor = np.array([255, 255, 255, 255], dtype=np.float64)
    if material is not None and getattr(material, "baseColorFactor", None) is not None:
        factor = np.asarray(material.baseColorFactor, dtype=np.float64)
    factor = factor / 255.0  # Trimesh stores the factor as 0-255 integers

    texture = getattr(material, "baseColorTexture", None) if material else None
    uv = getattr(mesh.visual, "uv", None)
    if texture is not None and uv is not None and len(uv) == len(mesh.vertices):
        image = np.asarray(texture.convert("RGBA"), dtype=np.float64)
        height, width = image.shape[:2]
        corners = uv[mesh.faces]  # (M, 3, 2)
        samples = np.concatenate((corners, corners.mean(axis=1, keepdims=True)), axis=1)
        # UVs repeat outside 0..1; Trimesh flips V, so row 0 is v = 1.
        u = np.mod(samples[..., 0], 1.0)
        v = np.mod(samples[..., 1], 1.0)
        columns = np.clip((u * width).astype(int), 0, width - 1)
        rows = np.clip(((1.0 - v) * height).astype(int), 0, height - 1)
        rgba = image[rows, columns].mean(axis=1)  # (M, 4)
    else:
        rgba = np.tile([*_DEFAULT_COLOR, 255.0], (count, 1))

    rgba = rgba * factor
    colors = np.clip(np.rint(rgba[:, :3]), 0, 255).astype(np.uint8)
    blended = material is not None and getattr(material, "alphaMode", None) == "BLEND"
    alpha = (
        np.clip(np.rint(rgba[:, 3]), 0, 255).astype(np.uint8)
        if blended
        else np.full(count, 255, dtype=np.uint8)
    )
    return colors, alpha


def _simplify(
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    alpha: np.ndarray,
    cell: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vertex-clustering simplification.

    Space is divided into cubes of side ``cell``; all the vertices in one
    cube are merged into their average. Triangles whose corners end up in
    fewer than three cubes become degenerate and are removed, as are
    duplicated triangles (e.g. the front and back copies of a thin panel).
    """
    keys = np.floor(vertices / cell).astype(np.int64)
    _, inverse, counts = np.unique(
        keys, axis=0, return_inverse=True, return_counts=True
    )
    inverse = inverse.reshape(-1)
    merged = np.zeros((len(counts), 3))
    np.add.at(merged, inverse, vertices)
    merged /= counts[:, None]

    new_faces = inverse[faces]
    keep = (
        (new_faces[:, 0] != new_faces[:, 1])
        & (new_faces[:, 1] != new_faces[:, 2])
        & (new_faces[:, 0] != new_faces[:, 2])
    )
    new_faces, colors, alpha = new_faces[keep], colors[keep], alpha[keep]
    _, unique_rows = np.unique(np.sort(new_faces, axis=1), axis=0, return_index=True)
    unique_rows.sort()
    new_faces = new_faces[unique_rows]

    # Drop the vertices no triangle uses any more and renumber the rest.
    used, remap = np.unique(new_faces, return_inverse=True)
    return (
        merged[used],
        remap.reshape(-1, 3).astype(np.int32),
        colors[unique_rows],
        alpha[unique_rows],
    )
