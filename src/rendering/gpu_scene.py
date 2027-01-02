"""The scene on the GPU: room, furniture and lamps as buffers + model matrices.

This is the bridge between the CPU-side scene (``room_input.RoomPlan`` and
``scene.furniture.FurnitureLayout``) and anything that draws with OpenGL:
the shadow maps and the G-buffer. It does not draw anything.

Design (see docs/sombras/integracao.md):
  - one :class:`GpuMesh` per *catalogue model*, shared by every placed copy
    (5 chairs = 1 set of buffers + 5 model matrices);
  - for the G-buffer, also the model's full-detail glTF meshes with their
    PBR materials (:meth:`GpuScene.detailed_parts`), likewise loaded once
    per catalogue model. Shadows keep the simplified mesh;
  - one :class:`SceneObject` per thing in the room. It has ``positions``,
    ``indices`` and ``model``, so it satisfies the shadow module's
    ``ShadowCaster`` contract without importing it (structural typing);
  - transparent faces (glass, glTF alphaMode BLEND) are left out of the
    shadow index buffer: glass lets light through;
  - meshes that are not closed solids say so (``cull_front_faces = False``),
    because culling front faces would delete them from the shadow map;
  - the room is built from the ``RoomPlan``: outer walls, interior walls,
    the holes of doors and windows (light goes through them), window glass
    (drawn, but casts no shadow), the doors (:class:`_DoorBuilder`), the
    ground around the house and, optionally, the ceiling;
  - every room object carries a PBR :class:`Material` (metallic,
    roughness) for the G-buffer; its colour stays in the per-vertex
    ``colors``. Window glass has :data:`GLASS_MATERIAL` (alphaMode BLEND):
    it is not drawn into the G-buffer but by a forward pass, blended;
  - furniture's full-detail glTF meshes are split into opaque parts
    (:meth:`GpuScene.detailed_parts`, for the G-buffer) and translucent
    ones (:meth:`GpuScene.transparent_parts`, for the forward pass);
  - the luminaires' 3D models (``scene.luminaire_models``) are objects like
    the others, one per part. They also know which light they belong to
    (:attr:`SceneObject.source`), so that a lamp does not block its own.

World convention: metres, Z up, floor at z = 0.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import glm
import moderngl
import numpy as np

from .material import BLEND, Material
from .polygon import triangulate

if __package__ and __package__.startswith("src."):
    from ..scene.catalog import load_detailed_parts
    from ..scene.doors import FRAME_LINING, FRAME_RELIEF, InteriorDoor, InteriorDoors, has_leaf
    from ..scene.luminaire_models import group_matrices, luminaire_parts
else:
    from scene.catalog import load_detailed_parts
    from scene.doors import FRAME_LINING, FRAME_RELIEF, InteriorDoor, InteriorDoors, has_leaf
    from scene.luminaire_models import group_matrices, luminaire_parts

Vec3 = Tuple[float, float, float]

WALL_COLOR = (0.80, 0.80, 0.78)  # linear albedo
FLOOR_COLOR = (0.45, 0.33, 0.22)
CEILING_COLOR = (0.85, 0.85, 0.85)
GLASS_COLOR = (0.55, 0.70, 0.78)
DOOR_COLOR = (0.30, 0.17, 0.09)
DOOR_FRAME_COLOR = (0.37, 0.23, 0.13)
DOOR_HANDLE_COLOR = (0.55, 0.51, 0.44)
DOOR_LEAF_THICKNESS = 0.04
FLOOR_THICKNESS = 0.05  # the floor is a thin closed slab under z = 0
GROUND_COLOR = (0.17, 0.25, 0.09)  # grass
GROUND_Z = -FLOOR_THICKNESS  # the ground outside, one small step down
GROUND_MARGIN = 150.0  # how far it goes (the camera sees 200 m)
# Room surfaces are dielectric (not metal) and fairly matte.
ROOM_ROUGHNESS = 0.85
# Window glass: a dielectric, smooth and mostly see-through (alpha = how
# much of the glass's own lit colour covers what is behind it). Its tint
# is GLASS_COLOR, in the mesh's per-vertex colours.
GLASS_MATERIAL = Material(
    base_color_factor=(1.0, 1.0, 1.0, 0.15),
    metallic=0.0,
    roughness=0.05,
    alpha_mode=BLEND,
    double_sided=True,
    name="glass",
)
# For the glass faces of simplified furniture meshes (drawn when a model's
# glTF file cannot be read): same glass, colour from the mesh.
FALLBACK_GLASS_MATERIAL = Material(
    base_color_factor=(1.0, 1.0, 1.0, 0.15),
    metallic=0.0,
    roughness=0.05,
    alpha_mode=BLEND,
    double_sided=True,
    name="furniture glass",
)


@dataclass(eq=False)
class GpuMesh:
    """Triangles on the GPU.

    Two kinds: flat-shaded (:func:`_upload_flat`: every triangle has its own
    3 vertices, so each face can carry its own normal and colour) and smooth
    indexed ones (:func:`_upload_indexed`: vertices shared between
    triangles, with per-vertex normals and texture coordinates).

    Attributes:
        positions: float32 x, y, z per vertex (local space, metres).
        normals: float32 per vertex (the face normal).
        colors: float32 linear RGB per vertex (0..1).
        indices: uint32, every triangle (for drawing the image).
        shadow_indices: uint32, only the opaque triangles (for shadows and
            for drawing the opaque part), or ``None`` when there are none.
        glass_indices: uint32, only the see-through triangles (drawn
            blended, after the opaque ones), or ``None`` when there are none.
        closed: Whether the mesh is a closed solid (every edge shared by
            exactly two triangles with opposite directions).
        uvs: float32 u, v per vertex (texture coordinates), or ``None``
            when the mesh has no textures (the room).
        center: Centre of the mesh's bounding box, local space (metres),
            to sort transparent meshes by distance from the camera.
    """

    positions: moderngl.Buffer
    normals: moderngl.Buffer
    colors: moderngl.Buffer
    indices: moderngl.Buffer
    index_count: int
    shadow_indices: Optional[moderngl.Buffer]
    closed: bool
    glass_indices: Optional[moderngl.Buffer] = None
    uvs: Optional[moderngl.Buffer] = None
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def release(self) -> None:
        for buffer in (self.positions, self.normals, self.colors, self.indices):
            buffer.release()
        for buffer in (self.shadow_indices, self.glass_indices, self.uvs):
            if buffer is not None:
                buffer.release()


# (mesh, material) pairs of one catalogue model's full-detail glTF parts.
_Parts = List[Tuple[GpuMesh, Material]]


@dataclass(eq=False)
class _LampPart:
    """One part of a luminaire's model, shared by every copy of the lamp."""

    group: str  # scene.luminaire_models: base, pole or head
    mesh: GpuMesh
    material: Material
    glow: float


@dataclass(eq=False)
class SceneObject:
    """One thing in the room: a shared mesh placed with a model matrix.

    Satisfies the shadow module's ShadowCaster contract (``positions``,
    ``indices``, ``model``) plus the optional ``cull_front_faces`` hint.
    """

    name: str
    mesh: GpuMesh
    model: glm.mat4
    # Walls only: interior normal (x, y) and one point of the wall, so a
    # viewer can hide the walls standing between the camera and the room.
    wall_normal: Optional[Tuple[float, float]] = None
    wall_point: Optional[Tuple[float, float]] = None
    # PBR material (None: not drawn with PBR). Opaque ones go into the
    # G-buffer; BLEND ones (window glass) are drawn by the forward pass.
    material: Optional[Material] = None
    # Furniture only: the catalogue model (scene.catalog.FurnitureModel) it
    # is a copy of, for its full-detail meshes (GpuScene.detailed_parts).
    catalog_model: Optional[object] = None
    # False: opaque, but left out of the shadow maps (the ground outside,
    # which has nothing below it to shade).
    blocks_light: bool = True
    # Luminaires only: the light (scene.luminaires.PlacedLight) this is part
    # of, which it never blocks (the bulb is inside the shade), and how much
    # the part shines while that light is on (0..1).
    source: Optional[Any] = None
    glow: float = 0.0

    @property
    def positions(self) -> moderngl.Buffer:
        return self.mesh.positions

    @property
    def indices(self) -> Optional[moderngl.Buffer]:
        """Indices of the triangles that block light (opaque ones only)."""
        return self.mesh.shadow_indices

    @property
    def cull_front_faces(self) -> bool:
        """Front-face culling in the depth pass only works on closed solids."""
        return self.mesh.closed

    @property
    def casts_shadow(self) -> bool:
        return self.blocks_light and self.mesh.shadow_indices is not None


class GpuScene:
    """Room, furniture and lamps on the GPU, kept in sync with the layout.

    Usage::

        gpu = GpuScene(ctx, room)
        gpu.sync_furniture(layout.items)   # after any add / move / remove
        gpu.sync_luminaires(layout.lights)
        casters = gpu.shadow_casters()     # for the shadow maps

    ``version`` grows by one every time something that casts shadows
    changes, so passes can skip work when nothing moved (dirty flag).
    """

    def __init__(self, ctx: moderngl.Context, room, ceiling: bool = False) -> None:
        """
        Args:
            ctx: The ModernGL context the buffers belong to.
            room: The ``RoomPlan``.
            ceiling: Also build the ceiling (first-person views need it; a
                view from above does not).
        """
        self.ctx = ctx
        self.room = room
        self.room_objects: List[SceneObject] = _room_objects(ctx, room, ceiling)
        # The leaves of the doors between rooms, which move (sync_doors).
        self.doors = _hinged_doors(ctx, room)
        self.room_objects += [door.object for door in self.doors]
        self._door_state: Tuple[float, ...] = (1.0,) * len(self.doors)
        self.furniture_objects: List[SceneObject] = []
        self._model_meshes: Dict[str, GpuMesh] = {}  # catalogue id -> mesh
        # catalogue id -> full-detail (opaque, translucent) (mesh, material)
        # lists, or None if the model's file could not be read (callers then
        # use the simple mesh).
        self._detailed: Dict[str, Optional[Tuple[_Parts, _Parts]]] = {}
        self._furniture_state: Tuple = ()
        self.luminaire_objects: List[SceneObject] = []
        self._lamp_parts: Dict[str, List[_LampPart]] = {}  # model file -> parts
        self._luminaire_state: Tuple = ()
        self.version = 0

    @property
    def objects(self) -> List[SceneObject]:
        return self.room_objects + self.furniture_objects + self.luminaire_objects

    def sync_furniture(self, items: Sequence) -> None:
        """Mirror ``FurnitureLayout.items`` (``PlacedFurniture`` objects).

        Meshes are created once per catalogue model; only the model
        matrices are rebuilt. ``version`` changes only if something moved,
        appeared or disappeared.
        """
        state = tuple((id(item.model), item.x, item.y, item.rotation) for item in items)
        if state == self._furniture_state:
            return
        self._furniture_state = state
        self.furniture_objects = [
            SceneObject(
                name=item.model.name,
                mesh=self._mesh_for(item.model),
                model=furniture_model_matrix(item.x, item.y, item.rotation),
                catalog_model=item.model,
            )
            for item in items
        ]
        self.version += 1

    def sync_luminaires(self, lights: Sequence) -> None:
        """Mirror the 3D models of ``FurnitureLayout.lights`` (``PlacedLight``
        objects, on or off). ``version`` changes only if a lamp moved,
        appeared or disappeared, not when one is switched or dimmed."""
        placed = [(light, group_matrices(light)) for light in lights if light.preset.model]
        state = tuple(
            (id(light), light.preset.model) + tuple(m.tobytes() for m in matrices.values())
            for light, matrices in placed
        )
        if state == self._luminaire_state:
            return
        self._luminaire_state = state
        self.luminaire_objects = [
            SceneObject(
                name=light.preset.name,
                mesh=part.mesh,
                model=glm.mat4(*matrices[part.group].T.ravel().tolist()),
                material=part.material,
                source=light,
                glow=part.glow,
            )
            for light, matrices in placed
            for part in self._lamp_parts_for(light.preset.model)
        ]
        self.version += 1

    def sync_doors(self, openness: Optional[Sequence[float]] = None) -> None:
        """Turn the doors between rooms: the ``openness`` of
        ``scene.doors.InteriorDoors`` (``None``: all open)."""
        state = tuple(
            1.0 if openness is None else round(float(openness[door.index]), 3)
            for door in self.doors
        )
        if state == self._door_state:
            return
        for door, old, new in zip(self.doors, self._door_state, state):
            if new != old:
                door.object.model = door.matrix(new)
        self._door_state = state
        self.version += 1

    def shadow_casters(self) -> List[SceneObject]:
        """Everything that blocks light (objects made only of glass do not)."""
        return [obj for obj in self.objects if obj.casts_shadow]

    def detailed_parts(self, model) -> Optional[_Parts]:
        """The opaque full-detail meshes of catalogue ``model`` with their
        PBR materials, uploaded on first use and shared by every placed copy.

        Translucent parts (glTF alphaMode BLEND, e.g. glass tabletops) are
        not here: they cannot go into a G-buffer (see
        :meth:`transparent_parts`). Returns None if the model's glTF file
        cannot be read (the reason is printed once).
        """
        split = self._detailed_split(model)
        return None if split is None else split[0]

    def transparent_parts(self, model) -> Optional[_Parts]:
        """The translucent (glTF alphaMode BLEND) full-detail meshes of
        catalogue ``model`` with their materials, for a forward pass; an
        empty list when the model has none. Same caching and ``None`` as
        :meth:`detailed_parts`."""
        split = self._detailed_split(model)
        return None if split is None else split[1]

    def _detailed_split(self, model) -> Optional[Tuple[_Parts, _Parts]]:
        """(opaque, translucent) parts of ``model``, loaded on first use."""
        if model.id in self._detailed:
            return self._detailed[model.id]
        try:
            loaded = load_detailed_parts(model)
        except Exception as error:  # noqa: BLE001 - fall back to the simple mesh
            print("Aviso (modelo '{}'): sem malha detalhada: {}".format(model.name, error))
            self._detailed[model.id] = None
            return None
        opaque: _Parts = []
        translucent: _Parts = []
        for part in loaded:
            material = Material.from_trimesh(part.material)
            mesh = _upload_indexed(
                self.ctx, part.positions, part.normals, part.faces, part.uvs
            )
            (translucent if material.is_blend else opaque).append((mesh, material))
        self._detailed[model.id] = (opaque, translucent)
        return opaque, translucent

    def release(self) -> None:
        for obj in self.room_objects:
            obj.mesh.release()
        for mesh in self._model_meshes.values():
            mesh.release()
        self._model_meshes.clear()
        for split in self._detailed.values():
            for parts in split or ():
                for mesh, _ in parts:
                    mesh.release()
        self._detailed.clear()
        for parts in self._lamp_parts.values():
            for part in parts:
                part.mesh.release()
        self._lamp_parts.clear()

    def _lamp_parts_for(self, file: str) -> List[_LampPart]:
        """The parts of a luminaire's model, uploaded on first use (none if
        the file cannot be read)."""
        if file not in self._lamp_parts:
            self._lamp_parts[file] = [
                _LampPart(
                    part.group,
                    _upload_indexed(
                        self.ctx, part.mesh.positions, part.mesh.normals,
                        part.mesh.faces, part.mesh.uvs, casts_shadow=True,
                    ),
                    Material.from_trimesh(part.mesh.material),
                    part.glow,
                )
                for part in luminaire_parts(file) or ()
            ]
        return self._lamp_parts[file]

    def _mesh_for(self, model) -> GpuMesh:
        mesh = self._model_meshes.get(model.id)
        if mesh is None:
            colors = _srgb_to_linear(np.asarray(model.face_colors, dtype=np.float64) / 255.0)
            mesh = _upload_flat(
                self.ctx,
                model.vertices,
                model.faces,
                colors,
                opaque=np.asarray(model.face_alpha) == 255,
            )
            self._model_meshes[model.id] = mesh
        return mesh


def furniture_model_matrix(x: float, y: float, rotation: float) -> glm.mat4:
    """Local -> world for a piece of furniture: rotate about Z, then move.

    Same transform as ``PlacedFurniture.world_vertices`` (the catalogue
    models are already Z-up, centred on the origin, base at z = 0).
    """
    return glm.translate(glm.vec3(x, y, 0.0)) * glm.rotate(rotation, glm.vec3(0, 0, 1))


def column_major(matrix: np.ndarray) -> bytes:
    """A maths-layout NumPy matrix (``M @ p``, e.g. the camera's) as the
    bytes a GLSL ``mat4`` uniform expects (column-major).

    ``glm`` matrices are column-major already and are written as they are.
    """
    return np.ascontiguousarray(np.asarray(matrix).T, dtype="f4").tobytes()


# --- Building meshes -----------------------------------------------------------


def _upload_flat(
    ctx: moderngl.Context,
    vertices: np.ndarray,
    faces: np.ndarray,
    face_colors: np.ndarray,
    opaque: Optional[np.ndarray] = None,
) -> GpuMesh:
    """Upload indexed triangles as flat-shaded ones (3 own vertices each)."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    corners = vertices[faces]  # (M, 3, 3)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(lengths, 1e-12)
    count = len(faces)

    positions = corners.reshape(-1, 3)
    per_vertex_normals = np.repeat(normals, 3, axis=0)
    per_vertex_colors = np.repeat(np.asarray(face_colors, dtype=np.float64), 3, axis=0)
    indices = np.arange(count * 3, dtype=np.uint32)
    if opaque is None:
        opaque = np.ones(count, dtype=bool)
    shadow = indices.reshape(-1, 3)[opaque].reshape(-1)
    glass = indices.reshape(-1, 3)[~np.asarray(opaque, dtype=bool)].reshape(-1)

    return GpuMesh(
        positions=ctx.buffer(positions.astype("f4").tobytes()),
        normals=ctx.buffer(per_vertex_normals.astype("f4").tobytes()),
        colors=ctx.buffer(per_vertex_colors.astype("f4").tobytes()),
        indices=ctx.buffer(indices.tobytes()),
        index_count=len(indices),
        shadow_indices=ctx.buffer(shadow.astype("u4").tobytes()) if len(shadow) else None,
        closed=is_closed(faces),
        glass_indices=ctx.buffer(glass.astype("u4").tobytes()) if len(glass) else None,
        center=_box_center(positions),
    )


def _upload_indexed(
    ctx: moderngl.Context,
    positions: np.ndarray,
    normals: np.ndarray,
    indices: np.ndarray,
    uvs: Optional[np.ndarray] = None,
    color: Vec3 = (1.0, 1.0, 1.0),
    casts_shadow: bool = False,
) -> GpuMesh:
    """Upload a smooth, indexed mesh (detailed glTF furniture, luminaires).

    Unlike :func:`_upload_flat`, vertices are shared between triangles and
    keep their own normals and texture coordinates. Every vertex gets the
    same linear ``color`` (white by default: the colour then comes from
    the material), so these meshes have the same attributes as the room's.
    Furniture casts shadows with its simplified mesh, so these only do it
    (have ``shadow_indices``) with ``casts_shadow``.

    Args:
        positions: ``(N, 3)`` vertex positions (local space, metres).
        normals: ``(N, 3)`` vertex normals (normalised here).
        indices: ``(M, 3)`` vertex indices of each triangle.
        uvs: ``(N, 2)`` texture coordinates, or ``None`` for none.
        casts_shadow: Whether every triangle also blocks light.
    """
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    count = len(positions)
    normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(lengths, 1e-12)
    faces = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if len(normals) != count or (uvs is not None and len(uvs) != count):
        raise ValueError("positions, normals and uvs must have one row per vertex")
    if len(faces) and (faces.min() < 0 or faces.max() >= count):
        raise ValueError("triangle index out of range")
    colors = np.tile(np.asarray(color, dtype=np.float64), (count, 1))

    return GpuMesh(
        positions=ctx.buffer(positions.astype("f4").tobytes()),
        normals=ctx.buffer(normals.astype("f4").tobytes()),
        colors=ctx.buffer(colors.astype("f4").tobytes()),
        indices=ctx.buffer(faces.astype("u4").tobytes()),
        index_count=faces.size,
        shadow_indices=ctx.buffer(faces.astype("u4").tobytes()) if casts_shadow else None,
        closed=is_closed(_weld(positions, faces)),
        uvs=(
            ctx.buffer(np.asarray(uvs, dtype="f4").reshape(-1, 2).tobytes())
            if uvs is not None
            else None
        ),
        center=_box_center(positions),
    )


def _box_center(positions: np.ndarray) -> Vec3:
    """Centre of the axis-aligned bounding box of ``(N, 3)`` points
    (the origin when there are none)."""
    if len(positions) == 0:
        return (0.0, 0.0, 0.0)
    low, high = positions.min(axis=0), positions.max(axis=0)
    return tuple(float(v) for v in (low + high) / 2.0)


def _weld(positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """``faces`` with vertices at the same place merged: smooth meshes repeat
    a vertex along hard edges, which is not a hole."""
    _, index = np.unique(np.round(positions, 6), axis=0, return_inverse=True)
    return index.reshape(-1)[faces]


def is_closed(faces: np.ndarray) -> bool:
    """True if every directed edge a->b has exactly one partner b->a.

    That is what a closed, consistently oriented solid looks like: each
    edge is shared by two triangles that walk it in opposite directions.
    A single open panel or a mesh with holes fails the test.
    """
    faces = np.asarray(faces, dtype=np.int64)
    if len(faces) == 0:
        return False
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    directed = set(map(tuple, edges.tolist()))
    if len(directed) != len(edges):  # the same directed edge twice
        return False
    return all((b, a) in directed for a, b in directed)


def _srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Exact sRGB transfer function: textures are sRGB, lighting is linear."""
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


class QuadBuilder:
    """Collects quads (as indexed triangles) for the room's solids."""

    def __init__(self) -> None:
        self.vertices: List[Vec3] = []
        self.faces: List[Tuple[int, int, int]] = []
        self._lookup: Dict[tuple, int] = {}  # rounded coordinates -> index

    def quad(self, corners: Sequence[Vec3], normal: Vec3) -> None:
        """Planar quad in perimeter order, wound counter-clockwise when seen
        from the side its normal points to (= front face in OpenGL).

        Corners are shared between quads (same coordinates -> same index),
        so a closed solid passes :func:`is_closed`.
        """
        points = [np.asarray(p, dtype=np.float64) for p in corners]
        winding = np.cross(points[1] - points[0], points[2] - points[0])
        if np.dot(winding, normal) < 0:
            points.reverse()
        ids = [self._index(p) for p in points]
        self.faces += [(ids[0], ids[1], ids[2]), (ids[0], ids[2], ids[3])]

    def new_solid(self) -> None:
        """Start a separate solid: its corners are not shared with the quads
        added before, so several closed pieces in one mesh stay closed."""
        self._lookup = {}

    def box(self, low: Vec3, high: Vec3) -> None:
        x0, y0, z0 = low
        x1, y1, z1 = high
        self.quad([(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)], (-1, 0, 0))
        self.quad([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0))
        self.quad([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0))
        self.quad([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], (0, 1, 0))
        self.quad([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], (0, 0, -1))
        self.quad([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1))

    def prism(self, outline: np.ndarray, low: float, high: float) -> None:
        """Closed slab with the shape of ``outline`` (``(N, 2)`` corners of a
        simple polygon, in either direction)."""
        x, y = outline[:, 0], outline[:, 1]
        if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
            outline = outline[::-1]  # counter-clockwise from now on
        top = [self._index(np.array((*p, high))) for p in outline]
        bottom = [self._index(np.array((*p, low))) for p in outline]
        for a, b, c in triangulate(outline):
            self.faces += [(top[a], top[b], top[c]), (bottom[a], bottom[c], bottom[b])]
        for i in range(len(outline)):
            j = (i + 1) % len(outline)
            self.faces += [(bottom[i], bottom[j], top[j]), (bottom[i], top[j], top[i])]

    def upload(self, ctx: moderngl.Context, color: Vec3, opaque: bool = True) -> GpuMesh:
        """Upload every quad in one colour; ``opaque=False`` makes it glass
        (drawn, but not a shadow caster)."""
        faces = np.array(self.faces, dtype=np.int64)
        colors = np.tile(np.asarray(color, dtype=np.float64), (len(faces), 1))
        return _upload_flat(
            ctx, np.array(self.vertices), faces, colors, opaque=np.full(len(faces), opaque)
        )

    def _index(self, point: np.ndarray) -> int:
        key = tuple(np.round(point, 6))
        if key not in self._lookup:
            self._lookup[key] = len(self.vertices)
            self.vertices.append(tuple(float(v) for v in point))
        return self._lookup[key]


def _room_objects(ctx: moderngl.Context, room, ceiling: bool) -> List[SceneObject]:
    """Ground, floor (and ceiling) slabs, one object per wall and the window glass.

    Each wall is split into closed blocks around its doors and windows, so
    light goes through the holes and every block stays a closed solid.
    """
    objects: List[SceneObject] = []
    inner = room.vertex_array
    outer = room.outer_array
    normals = room.interior_normals
    height = room.wall_height

    (gx0, gy0), (gx1, gy1) = outer.min(axis=0) - GROUND_MARGIN, outer.max(axis=0) + GROUND_MARGIN
    ground = QuadBuilder()
    ground.quad([(gx0, gy0, GROUND_Z), (gx1, gy0, GROUND_Z), (gx1, gy1, GROUND_Z), (gx0, gy1, GROUND_Z)], (0, 0, 1))
    objects.append(
        SceneObject(
            "ground", ground.upload(ctx, GROUND_COLOR), glm.mat4(1.0),
            material=_room_material("ground"), blocks_light=False,
        )
    )
    # Both slabs follow the walls: in a house that is not a rectangle they
    # must not stick out into the garden.
    floor = QuadBuilder()
    floor.prism(outer, -FLOOR_THICKNESS, 0.0)
    objects.append(
        SceneObject(
            "floor", floor.upload(ctx, FLOOR_COLOR), glm.mat4(1.0),
            material=_room_material("floor"),
        )
    )
    if ceiling:
        top = QuadBuilder()
        top.prism(outer, height, height + FLOOR_THICKNESS)
        objects.append(
            SceneObject(
                "ceiling", top.upload(ctx, CEILING_COLOR), glm.mat4(1.0),
                material=_room_material("ceiling"),
            )
        )

    glass = QuadBuilder()
    doors = _DoorBuilder()
    count = len(inner)
    for i in range(count):
        j = (i + 1) % count
        nx, ny = normals[i]
        wall = QuadBuilder()
        # Interior face a -> b; the outer face c -> d is "thickness" behind it.
        across = (-nx * room.wall_thickness, -ny * room.wall_thickness)
        _wall_blocks(
            wall, glass, inner[i], inner[j], outer[i], outer[j], across,
            room.openings_on(i), height,
        )
        # Nobody can leave through the outer walls: their doors are closed.
        doors.add_wall(inner[i], inner[j], across, room.openings_on(i), height)
        objects.append(
            SceneObject(
                "wall {}".format(i),
                wall.upload(ctx, WALL_COLOR),
                glm.mat4(1.0),
                wall_normal=(float(nx), float(ny)),
                wall_point=(float(inner[i][0]), float(inner[i][1])),
                material=_room_material("wall"),
            )
        )

    for k, partition in enumerate(room.interior_walls):
        right, left = partition.side(-1.0), partition.side(1.0)
        nx, ny = partition.normal
        across = (nx * partition.thickness, ny * partition.thickness)
        wall = QuadBuilder()
        _wall_blocks(
            wall, glass, right.start, right.end, left.start, left.end, across,
            partition.openings, height,
        )
        # Only the frames: the leaves move (see _hinged_doors).
        doors.add_wall(right.start, right.end, across, partition.doors, height, leaves=False)
        objects.append(
            SceneObject(
                "interior wall {}".format(k), wall.upload(ctx, WALL_COLOR), glm.mat4(1.0),
                material=_room_material("wall"),
            )
        )

    objects += doors.objects(ctx)
    if glass.faces:
        objects.append(
            SceneObject(
                "window glass", glass.upload(ctx, GLASS_COLOR, opaque=False), glm.mat4(1.0),
                material=GLASS_MATERIAL,
            )
        )
    return objects


class _DoorBuilder:
    """Collects the parts of the doors that do not move: every frame, and the
    closed leaves (with handles) of the outer walls, in the middle of the wall.

    Everything is made of boxes sized from the ``Opening``.
    """

    _TRIM = 0.05  # how much of the wall around the opening it covers

    def __init__(self) -> None:
        self.frames = QuadBuilder()
        self.leaves = QuadBuilder()
        self.handles = QuadBuilder()

    def add_wall(
        self, a, b, across: Tuple[float, float], openings: Sequence, height: float, leaves: bool = True
    ) -> None:
        """Add the doors among ``openings``; ``a``, ``b`` and ``across`` as in
        :func:`_wall_blocks`; ``leaves=False``: only their frames."""
        a, b, across = (np.asarray(p, dtype=np.float64) for p in (a, b, across))
        length, thickness = float(np.linalg.norm(b - a)), float(np.linalg.norm(across))
        if length < 1e-9 or thickness < 1e-9:
            return
        along, out = (b - a) / length, across / thickness
        for door in openings:
            if not has_leaf(door, height):
                continue
            top = min(door.top, height)
            origin = a + along * door.start  # the corner of the opening
            faces = (-FRAME_RELIEF, thickness + FRAME_RELIEF)
            inside, outside = FRAME_LINING, -self._TRIM
            head = top - FRAME_LINING
            for sides in ((outside, inside), (door.width - inside, door.width - outside)):
                _oriented_box(self.frames, origin, along, out, sides, faces, (door.sill, head))
            _oriented_box(
                self.frames, origin, along, out, (outside, door.width - outside), faces,
                (head, min(top + self._TRIM, height)),
            )
            if leaves:
                _add_leaf(
                    self.leaves, self.handles, origin + out * (thickness / 2), along, out,
                    door.width, door.sill, head,
                )

    def objects(self, ctx: moderngl.Context) -> List[SceneObject]:
        parts = (
            ("door frames", self.frames, DOOR_FRAME_COLOR, 0.6),
            ("doors", self.leaves, DOOR_COLOR, 0.55),
            # Not metallic: with no reflections of the room, metal looks black.
            ("door handles", self.handles, DOOR_HANDLE_COLOR, 0.35),
        )
        return [
            SceneObject(
                name, builder.upload(ctx, color), glm.mat4(1.0),
                material=Material(metallic=0.0, roughness=roughness, name=name),
            )
            for name, builder, color, roughness in parts
            if builder.faces
        ]


def _add_leaf(
    leaves: QuadBuilder,
    handles: QuadBuilder,
    origin: np.ndarray,
    along: np.ndarray,
    out: np.ndarray,
    opening_width: float,
    bottom: float,
    top: float,
) -> None:
    """The leaf of an opening that starts at ``origin`` and goes along
    ``along``, inside its frame, with a handle on both sides."""
    half = DOOR_LEAF_THICKNESS / 2
    start, end = FRAME_LINING, opening_width - FRAME_LINING
    _oriented_box(leaves, origin, along, out, (start, end), (-half, half), (bottom, top))
    edge, z = end - 0.07, bottom + min(1.0, (top - bottom) / 2)
    for side in (out, -out):
        for s, t, heights in (
            ((edge - 0.025, edge + 0.025), (half, half + 0.008), (z - 0.09, z + 0.05)),
            ((edge - 0.01, edge + 0.01), (half + 0.008, half + 0.04), (z - 0.01, z + 0.01)),
            ((edge - 0.12, edge + 0.01), (half + 0.04, half + 0.058), (z - 0.01, z + 0.01)),
        ):  # plate, neck, lever
            _oriented_box(handles, origin, along, side, s, t, heights)


@dataclass(eq=False)
class _HingedDoor:
    """The moving leaf of one door between rooms."""

    index: int  # among all the doors of the interior walls
    door: InteriorDoor
    object: SceneObject

    def matrix(self, openness: float) -> glm.mat4:
        x, y, angle = self.door.pose(openness)
        return glm.translate(glm.vec3(x, y, 0.0)) * glm.rotate(angle, glm.vec3(0, 0, 1))


def _hinged_doors(ctx: moderngl.Context, room) -> List[_HingedDoor]:
    """The leaves of the doors between rooms, open towards the wall's normal
    like the editor draws them. Doors of the same size share one mesh."""
    doors: List[_HingedDoor] = []
    meshes: Dict[tuple, GpuMesh] = {}
    x_axis, y_axis = np.array((1.0, 0.0)), np.array((0.0, 1.0))
    material = Material(metallic=0.0, roughness=0.5, name="door")
    for index, door in enumerate(InteriorDoors(room).doors):
        if door.has_leaf:
            size = (round(door.width + FRAME_LINING, 3), round(door.bottom, 3), round(door.top, 3))
            if size not in meshes:
                leaf, handles = QuadBuilder(), QuadBuilder()
                _add_leaf(leaf, handles, np.zeros(2), x_axis, y_axis, *size)
                faces = leaf.faces + [
                    tuple(i + len(leaf.vertices) for i in face) for face in handles.faces
                ]
                colors = [DOOR_COLOR] * len(leaf.faces) + [DOOR_HANDLE_COLOR] * len(handles.faces)
                meshes[size] = _upload_flat(
                    ctx, np.array(leaf.vertices + handles.vertices), np.array(faces), np.array(colors)
                )
            hinged = _HingedDoor(
                index, door,
                SceneObject("inner door {}".format(index), meshes[size], glm.mat4(1.0), material=material),
            )
            hinged.object.model = hinged.matrix(1.0)
            doors.append(hinged)
    return doors


def _oriented_box(
    builder: QuadBuilder,
    origin: np.ndarray,
    along: np.ndarray,
    out: np.ndarray,
    s: Tuple[float, float],
    t: Tuple[float, float],
    z: Tuple[float, float],
) -> None:
    """Closed box between two distances ``s`` along ``along``, ``t`` along
    ``out`` (perpendicular unit vectors on the floor) and two heights ``z``."""
    if s[1] - s[0] < 1e-6 or t[1] - t[0] < 1e-6 or z[1] - z[0] < 1e-6:
        return

    def corner(i: int, j: int, k: int) -> Vec3:
        return (*(origin + along * s[i] + out * t[j]), z[k])

    ring = ((0, 0), (1, 0), (1, 1), (0, 1))
    builder.new_solid()
    for end, sign in ((0, -1.0), (1, 1.0)):
        builder.quad([corner(end, j, k) for j, k in ring], (*(along * sign), 0.0))
        builder.quad([corner(i, end, k) for i, k in ring], (*(out * sign), 0.0))
        builder.quad([corner(i, j, end) for i, j in ring], (0.0, 0.0, sign))


def _room_material(name: str) -> Material:
    """PBR material of an opaque room surface: not metal, fairly matte.

    No textures and a white base colour: the surface's colour is in the
    mesh's per-vertex ``colors`` (``WALL_COLOR``, ``FLOOR_COLOR``...).
    """
    return Material(metallic=0.0, roughness=ROOM_ROUGHNESS, name=name)


def _wall_blocks(
    builder: QuadBuilder,
    glass: QuadBuilder,
    a, b, c, d,
    across: Tuple[float, float],
    openings: Sequence,
    height: float,
) -> None:
    """Add one wall, cut around its openings, as closed blocks.

    Args:
        a, b: Ends of one face of the wall (the one the openings are
            measured along).
        c, d: Ends of the other face (they may differ from ``a``/``b`` +
            ``across`` at mitred corners).
        across: Vector from the first face to the second one.
        openings: ``Opening`` objects of this wall (``start``/``end`` along
            ``a`` -> ``b``, ``sill``/``top`` above the floor).
    """
    a, b, c, d = (np.asarray(p, dtype=np.float64) for p in (a, b, c, d))
    length = float(np.linalg.norm(b - a))
    if length < 1e-9:
        return
    along = (b - a) / length
    across = np.asarray(across, dtype=np.float64)

    def section(s: float):
        """Both faces of the wall at distance ``s``: (first face, second face)."""
        if s <= 1e-9:
            return a, c
        if s >= length - 1e-9:
            return b, d
        point = a + along * s
        return point, point + across

    def block(s0: float, s1: float, z0: float, z1: float) -> None:
        if s1 - s0 < 1e-6 or z1 - z0 < 1e-6:
            return
        (p0, q0), (p1, q1) = section(s0), section(s1)
        builder.new_solid()
        out_first = (*(-across), 0.0)      # away from the second face
        out_second = (*across, 0.0)
        builder.quad([(*p0, z0), (*p1, z0), (*p1, z1), (*p0, z1)], out_first)
        builder.quad([(*q0, z0), (*q1, z0), (*q1, z1), (*q0, z1)], out_second)
        builder.quad([(*p0, z0), (*q0, z0), (*q0, z1), (*p0, z1)], (*(-along), 0.0))
        builder.quad([(*p1, z0), (*q1, z0), (*q1, z1), (*p1, z1)], (*along, 0.0))
        builder.quad([(*p0, z0), (*p1, z0), (*q1, z0), (*q0, z0)], (0.0, 0.0, -1.0))
        builder.quad([(*p0, z1), (*p1, z1), (*q1, z1), (*q0, z1)], (0.0, 0.0, 1.0))

    cursor = 0.0
    for opening in sorted(openings, key=lambda o: o.start):
        start = min(max(opening.start, cursor), length)
        end = min(max(opening.end, start), length)
        sill = min(max(opening.sill, 0.0), height)
        top = min(max(opening.top, sill), height)
        block(cursor, start, 0.0, height)     # solid wall before the hole
        block(start, end, 0.0, sill)          # under a window
        block(start, end, top, height)        # above the hole (lintel)
        if opening.kind != "door" and top - sill > 1e-6 and end - start > 1e-6:
            # The pane, half-way through the wall: drawn, casts no shadow.
            p0 = a + along * start + across / 2
            p1 = a + along * end + across / 2
            glass.quad([(*p0, sill), (*p1, sill), (*p1, top), (*p0, top)], (*(-across), 0.0))
        cursor = max(cursor, end)
    block(cursor, length, 0.0, height)
