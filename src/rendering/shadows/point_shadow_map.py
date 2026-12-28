"""Shadow map of ONE point light: six 90-degree depth images packed in a single
depth texture (a 3x2 atlas), storing the distance to the light.

Guide for this file: docs/sombras/04_etapa4.md.
"""

from typing import Iterable, List, Tuple

import glm
import moderngl

from ._resources import load_shader
from .caster_drawer import CasterDrawer
from .casters import ShadowCaster
from .lights import (
    SHADOW_NEAR_M,
    PointLight,
    atlas_viewport,
    cube_face_view_projections,
    point_face_fov,
    point_texel_size,
)

DEFAULT_FACE_SIZE = 512  # texels per face side -> atlas of 1536 x 1024


class PointShadowMap:
    """Depth atlas + framebuffer for one point light.

    Attributes:
        depth_texture: The 3x2 atlas. Texels hold distance / far.
        face_view_projections: The six world -> clip matrices of the last
            :meth:`render`, in CUBE_FACES order.
        light_position, far: Light position and range of the last render.
        texel_size: Texel size in metres, 1 m away along a face's axis.
    """

    def __init__(
        self, ctx: moderngl.Context, face_size: int = DEFAULT_FACE_SIZE
    ) -> None:
        self.ctx = ctx
        self.face_size = face_size
        self.program = ctx.program(
            vertex_shader=load_shader("point_depth.vert"),
            fragment_shader=load_shader("point_depth.frag"),
        )
        self.depth_texture, self.framebuffer = self._create_framebuffer()
        self.drawer = CasterDrawer(ctx, self.program)
        self.face_view_projections: List[glm.mat4] = [glm.mat4(1.0)] * 6
        self.light_position = glm.vec3(0.0)
        self.far = 1.0
        self.texel_size = 0.0
        self.cull_front_faces = True

    def _create_framebuffer(self) -> Tuple[moderngl.Texture, moderngl.Framebuffer]:
        """One depth texture, 3 faces wide and 2 faces tall."""
        size = (3 * self.face_size, 2 * self.face_size)
        depth_texture = self.ctx.depth_texture(size)
        depth_texture.compare_func = "<="
        depth_texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        depth_texture.repeat_x = False
        depth_texture.repeat_y = False
        framebuffer = self.ctx.framebuffer(depth_attachment=depth_texture)
        return depth_texture, framebuffer

    def render(self, light: PointLight, casters: Iterable[ShadowCaster]) -> None:
        """Draw the distance to every caster, in all directions, into the atlas."""
        casters = list(casters)  # drawn six times
        self.light_position = glm.vec3(light.position)
        self.far = light.range_m
        self.texel_size = point_texel_size(self.face_size)
        self.face_view_projections = cube_face_view_projections(
            self.light_position,
            point_face_fov(self.face_size),
            SHADOW_NEAR_M,
            self.far,
        )

        self.framebuffer.use()
        # Clear the whole atlas, not just the tile used last time.
        self.framebuffer.viewport = (0, 0, *self.depth_texture.size)
        self.framebuffer.clear(depth=1.0)
        self.program['u_light_pos'].write(self.light_position)
        self.program['u_far'].value = self.far

        for face, matrix in enumerate(self.face_view_projections):
            self.framebuffer.viewport = atlas_viewport(face, self.face_size)
            self.program['u_light_vp'].write(matrix)
            self.drawer.draw(casters, self.cull_front_faces)

    def release(self) -> None:
        """Free the GPU objects (call when the light is removed)."""
        self.drawer.release()
        self.framebuffer.release()
        self.depth_texture.release()
        self.program.release()
