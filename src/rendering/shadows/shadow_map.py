"""Shadow map of ONE spot light: a depth texture plus the framebuffer that
renders into it ("the depth photograph taken from the lamp").

Guide for this file: docs/sombras/01_etapa1.md (passos 7 and 8).
"""

from typing import Dict, Iterable, Tuple

import glm
import moderngl

from ._resources import load_shader
from .casters import ShadowCaster
from .lights import SpotLight, spot_texel_size, spot_view_projection

DEFAULT_RESOLUTION = 1024  # texels per side (00_teoria.md, section 6)


class SpotShadowMap:
    """Depth texture + framebuffer for one spot light.

    Attributes:
        depth_texture: The shadow map itself. Other passes read it.
        light_view_projection: The world -> light clip matrix used in the last
            :meth:`render`. The lighting pass needs exactly the same matrix to
            find where a point falls in the map.
    """

    def __init__(
        self, ctx: moderngl.Context, resolution: int = DEFAULT_RESOLUTION
    ) -> None:
        self.ctx = ctx
        self.resolution = resolution
        # Given: compile the depth-pass shaders (shaders/depth.vert/.frag).
        self.program = ctx.program(
            vertex_shader=load_shader("depth.vert"),
            fragment_shader=load_shader("depth.frag"),
        )
        self.depth_texture, self.framebuffer = self._create_framebuffer()
        self.light_view_projection = glm.mat4(1.0)
        self.texel_size = 0.0
        self.cull_front_faces = True
        # One VertexArray per (positions, indices) pair, created on first use
        # (see _depth_vao).
        self._vaos: Dict[tuple, moderngl.VertexArray] = {}

    def _create_framebuffer(self) -> Tuple[moderngl.Texture, moderngl.Framebuffer]:
        """Create the square depth texture and a depth-only framebuffer.

        Kept in its own method so that adding colour attachments later (e.g.
        reflective shadow maps) is a local change."""
        size = (self.resolution, self.resolution)
        depth_texture = self.ctx.depth_texture(size)
        depth_texture.compare_func = ""
        depth_texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
        depth_texture.repeat_x = False
        depth_texture.repeat_y = False
        framebuffer = self.ctx.framebuffer(depth_attachment=depth_texture)
        return depth_texture, framebuffer

    def render(self, light: SpotLight, casters: Iterable[ShadowCaster]) -> None:
        """Draw every caster's depth, seen from ``light``, into the texture."""
        self.light_view_projection = spot_view_projection(light)
        self.texel_size = spot_texel_size(light, self.resolution)
        self.framebuffer.use()
        self.framebuffer.clear(depth=1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.program['u_light_vp'].write(self.light_view_projection)

        for caster in casters:
            self._set_culling(caster)
            self.program['u_model'].write(caster.model)
            self._depth_vao(caster).render(moderngl.TRIANGLES)
        self.ctx.enable(moderngl.CULL_FACE)
        self.ctx.cull_face = 'back'


    def _set_culling(self, caster: ShadowCaster) -> None:
        """Closed solids: draw only their back faces (no self-shadowing).
        Open meshes (single panels) would lose faces that way: draw both sides."""
        if self.cull_front_faces and getattr(caster, "cull_front_faces", True):
            self.ctx.enable(moderngl.CULL_FACE)
            self.ctx.cull_face = 'front'
        else:
            self.ctx.disable(moderngl.CULL_FACE)

    def _depth_vao(self, caster: ShadowCaster) -> moderngl.VertexArray:
        """Given: the VertexArray that feeds ``caster`` to the depth program.

        A VertexArray ties buffers to a program's inputs, so it is created
        once per pair of buffers and cached. The key is the buffers
        themselves, not the caster: casters that share a mesh (5 copies of
        the same chair) share one VAO, and a deleted piece of furniture
        cannot hand its cache entry to a new one (Python reuses id() values,
        so keying by id(caster) could return a stale VAO).
        """
        key = (caster.positions, caster.indices)
        vao = self._vaos.get(key)
        if vao is None:
            vao = self.ctx.vertex_array(
                self.program,
                [(caster.positions, "3f", "in_position")],
                index_buffer=caster.indices,
                index_element_size=4,
            )
            self._vaos[key] = vao
        return vao

    def release(self) -> None:
        """Given: free the GPU objects (call when the light is removed)."""
        for vao in self._vaos.values():
            vao.release()
        self._vaos.clear()
        self.framebuffer.release()
        self.depth_texture.release()
        self.program.release()
