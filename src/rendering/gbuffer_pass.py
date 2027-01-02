"""G-buffer pass of the render pipeline (``pipeline.RenderPipeline``).

Draws the scene once from the camera into a :class:`rendering.gbuffer.GBuffer`
(colour, normal, position and material per pixel) and returns it. Later
passes (PBR shading) light it; until they exist, the pipeline shows one of
its attachments (``rendering.gbuffer.GBufferDebugView``).

The geometry is the shadow pass's :class:`rendering.gpu_scene.GpuScene`
(``ShadowMapPass.scene_for``), so what is lit is exactly what casts the
shadows. What is drawn:

* every room object with an opaque ``material`` (walls, floor, ceiling);
  window glass (a BLEND material) is left out: translucency cannot go into
  a G-buffer, so it is for a forward pass;
* the furniture: its full-detail glTF meshes with their PBR materials and
  textures (``GpuScene.detailed_parts``); glass parts are left out. If a
  model's file cannot be read, its simplified catalogue mesh (flat colours)
  is drawn instead, with :data:`FALLBACK_FURNITURE_MATERIAL`;
* the luminaires' models. The parts that shine (bulb, lamp shade) are written
  as emissive (``material.a = 1``, see ``pbr_pass``) in the light's colour
  while the light is on; switched off they are ordinary surfaces.
"""

from typing import Any, Dict, Optional, Tuple

import moderngl
import numpy as np

from .gbuffer import GBuffer, load_shader
from .gpu_scene import GpuMesh, GpuScene, SceneObject, column_major
from .material import Material
from .pipeline import RenderPass
from .shading_glsl import GLSL_SRGB
from .shadow_pass import ShadowMapPass
from .textures import TextureCache

if __package__ and __package__.startswith("src."):
    from ..scene.luminaires import light_color
else:
    from scene.luminaires import light_color

# For furniture drawn with its simplified mesh (its glTF file could not be
# read): not metal, somewhat matte; the colour is the mesh's face colours.
FALLBACK_FURNITURE_MATERIAL = Material(metallic=0.0, roughness=0.6, name="furniture")
GLOW_WHITENESS = 0.7  # a lit lamp looks whiter than the light it gives
GLOW_BOOST = 1.35  # so that a lamp shade is not darker than a well-lit wall
NO_GLOW = (0.0, 0.0, 0.0)


class _Area:
    """Width and height, as ``FirstPersonCamera.projection_matrix`` expects
    from a ``pygame.Rect`` (so this module does not need pygame)."""

    def __init__(self, size: Tuple[int, int]) -> None:
        self.width, self.height = size


class GBufferPass(RenderPass):
    """Fills the G-buffer from ``frame.camera``; returns the :class:`GBuffer`.

    Attributes:
        gbuffer: The render targets (None until the first run).
        error: Why the pass could not start (e.g. a shader that does not
            compile), or None. While set, the pass hands ``previous`` on.
    """

    name = "G-buffer (deferred)"
    implemented = True
    # The pipeline panel shows the debug view's mode on this pass's row.
    has_debug_view = True

    def __init__(self, shadow_pass: ShadowMapPass) -> None:
        super().__init__()
        self.shadow_pass = shadow_pass
        self.ctx: Optional[moderngl.Context] = None
        self.program: Optional[moderngl.Program] = None
        self.textures: Optional[TextureCache] = None
        self.gbuffer: Optional[GBuffer] = None
        self.error: Optional[str] = None
        # Camera of the last fill (projection @ view, maths layout), so later
        # passes that draw geometry over the image use exactly the same one.
        self.view_proj: Optional[np.ndarray] = None
        self._vaos: Dict[Tuple[int, int], moderngl.VertexArray] = {}
        self._scene: Optional[GpuScene] = None  # the scene the VAOs belong to

    def run(self, frame: Any, previous: Any) -> Any:
        ctx = getattr(frame, "context", None)
        width, height = frame.size
        if ctx is None or width <= 0 or height <= 0:
            return previous
        if self.program is None:
            try:
                self._prepare(ctx)
            except Exception as error:  # noqa: BLE001 - shown in the panel
                self.error = str(error)
                return previous
        projection = frame.camera.projection_matrix(_Area((width, height)))
        if projection is None:
            return previous

        scene = self.shadow_pass.scene_for(frame)
        if scene is not self._scene:  # another room: old vertex arrays are stale
            self._release_vaos()
            self._scene = scene

        gbuffer = self.gbuffer
        gbuffer.ensure_size((width, height))
        gbuffer.near, gbuffer.far = _near_far(projection)
        gbuffer.use()  # also sets the viewport to the whole G-buffer
        # The interface and other passes leave state behind: reset it.
        ctx.scissor = None
        ctx.polygon_offset = (0.0, 0.0)
        ctx.disable(moderngl.BLEND)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.front_face = "ccw"
        ctx.cull_face = "back"
        gbuffer.clear()

        self.view_proj = projection @ frame.camera.view_matrix()
        self.program["u_view_proj"].write(column_major(self.view_proj))
        eye = self.program.get("u_eye", None)
        if eye is not None:
            eye.value = tuple(float(v) for v in frame.camera.eye)
        # Room: closed solids, so the faces turned away can be skipped.
        for obj in scene.room_objects:
            # Translucent ones (window glass) cannot go into a G-buffer.
            if obj.material is not None and not obj.material.is_blend:
                self._draw(
                    obj.model, obj.mesh, obj.mesh.shadow_indices, obj.material,
                    cull=obj.mesh.closed,
                )
        for obj in scene.furniture_objects:
            parts = scene.detailed_parts(obj.catalog_model)
            if parts is None:  # no detailed mesh: the simplified one
                self._draw(
                    obj.model, obj.mesh, obj.mesh.shadow_indices,
                    FALLBACK_FURNITURE_MATERIAL, cull=obj.mesh.closed,
                )
                continue
            for mesh, material in parts:
                # glTF: single-sided faces may be culled, double-sided not.
                self._draw(
                    obj.model, mesh, mesh.indices, material,
                    cull=not material.double_sided,
                )
        for obj in scene.luminaire_objects:
            self._draw(
                obj.model, obj.mesh, obj.mesh.indices, obj.material,
                cull=not obj.material.double_sided, glow=glow_color(obj),
            )

        ctx.disable(moderngl.CULL_FACE)
        # Wait for the GPU, so the time the pipeline measures is the real
        # drawing time and not only the time to send the commands.
        ctx.finish()
        return gbuffer

    def release(self) -> None:
        self._release_vaos()
        for item in (self.gbuffer, self.textures):
            if item is not None:
                item.release()
        if self.program is not None:
            self.program.release()
        self.gbuffer = self.textures = self.program = None

    # --- Helpers -------------------------------------------------------------

    def _prepare(self, ctx: moderngl.Context) -> None:
        """Compile the program and create the targets (first run)."""
        self.ctx = ctx
        self.program = ctx.program(
            vertex_shader=load_shader("gbuffer.vert"),
            # GLSL has no #include: the shared pieces are pasted in front.
            fragment_shader="#version 330 core\n"
            + GLSL_SRGB
            + load_shader("material.glsl")
            + load_shader("gbuffer.frag"),
        )
        self.textures = TextureCache(ctx)
        self.gbuffer = GBuffer(ctx)
        self.error = None

    def _draw(
        self,
        model_matrix: Any,
        mesh: GpuMesh,
        indices: Optional[moderngl.Buffer],
        material: Material,
        cull: bool,
        glow: Tuple[float, float, float] = NO_GLOW,
    ) -> None:
        """Draw ``mesh`` (its ``indices`` triangles) placed by ``model_matrix``
        (a ``glm.mat4``) with ``material``; ``glow``: see :func:`glow_color`."""
        if indices is None:
            return
        if cull:
            self.ctx.enable(moderngl.CULL_FACE)
        else:  # open meshes and double-sided materials: both faces count
            self.ctx.disable(moderngl.CULL_FACE)
        self.program["u_model"].write(model_matrix)
        self.program["u_glow"].value = glow
        material.bind(self.program, self.textures)
        self._vao(mesh, indices).render(moderngl.TRIANGLES)

    def _vao(self, mesh: GpuMesh, indices: moderngl.Buffer) -> moderngl.VertexArray:
        """One vertex array per (mesh, index buffer), made on first use.

        Meshes without texture coordinates (the room) leave ``in_uv``
        unbound: the shader then reads (0, 0).
        """
        key = (id(mesh), id(indices))
        vao = self._vaos.get(key)
        if vao is None:
            vao = mesh_vertex_array(self.ctx, self.program, mesh, indices)
            self._vaos[key] = vao
        return vao

    def _release_vaos(self) -> None:
        for vao in self._vaos.values():
            vao.release()
        self._vaos.clear()


def glow_color(obj: SceneObject) -> Tuple[float, float, float]:
    """Linear colour a part of a lamp shines with: the light's, closer to
    white. Black if it does not shine or the light is off."""
    if obj.glow <= 0.0 or not obj.source.on:
        return NO_GLOW
    return tuple(
        (c + (1.0 - c) * GLOW_WHITENESS) * obj.glow * GLOW_BOOST
        for c in light_color(obj.source.kelvin)
    )


def mesh_vertex_array(
    ctx: moderngl.Context,
    program: moderngl.Program,
    mesh: GpuMesh,
    indices: moderngl.Buffer,
) -> moderngl.VertexArray:
    """Vertex array of ``mesh`` (its ``indices`` triangles) for a program with
    ``gbuffer.vert``'s inputs. Meshes without texture coordinates (the room)
    leave ``in_uv`` unbound: the shader then reads (0, 0)."""
    content = [
        (mesh.positions, "3f", "in_position"),
        (mesh.normals, "3f", "in_normal"),
        (mesh.colors, "3f", "in_color"),
    ]
    if mesh.uvs is not None:
        content.append((mesh.uvs, "2f", "in_uv"))
    return ctx.vertex_array(program, content, index_buffer=indices, index_element_size=4)


def _near_far(projection: np.ndarray) -> Tuple[float, float]:
    """Near and far planes of an OpenGL perspective matrix (maths layout).

    ``glm.perspective`` puts ``-(f+n)/(f-n)`` in row 2, column 2 and
    ``-2fn/(f-n)`` in row 2, column 3; solving for ``n`` and ``f``.
    """
    a, b = float(projection[2, 2]), float(projection[2, 3])
    return b / (a - 1.0), b / (a + 1.0)
