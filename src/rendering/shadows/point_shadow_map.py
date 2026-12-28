"""Shadow map of ONE point light: six 90-degree depth images packed in a single
depth texture (a 3x2 atlas), storing the distance to the light.

Guide for this file: docs/sombras/04_etapa4.md.
"""

from typing import Iterable, List, Optional

import glm
import moderngl

from ._resources import load_shader
from .atlas import ShadowTile, depth_target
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


def point_drawer(ctx: moderngl.Context) -> CasterDrawer:
    """The depth program of the point maps, with its VertexArrays."""
    program = ctx.program(
        vertex_shader=load_shader("point_depth.vert"),
        fragment_shader=load_shader("point_depth.frag"),
    )
    return CasterDrawer(ctx, program)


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
        self,
        ctx: moderngl.Context,
        face_size: int = DEFAULT_FACE_SIZE,
        tile: Optional[ShadowTile] = None,
        drawer: Optional[CasterDrawer] = None,
    ) -> None:
        """``tile`` and ``drawer``: as in ``SpotShadowMap``."""
        self.ctx = ctx
        self.face_size = face_size
        self._owns_target, self._owns_drawer = tile is None, drawer is None
        if tile is None:
            tile = ShadowTile(*depth_target(ctx, (3 * face_size, 2 * face_size)), (0, 0))
        self.depth_texture, self.framebuffer, self.origin = tile
        self.drawer = point_drawer(ctx) if drawer is None else drawer
        self.program = self.drawer.program
        self.face_view_projections: List[glm.mat4] = [glm.mat4(1.0)] * 6
        self.light_position = glm.vec3(0.0)
        self.far = 1.0
        self.texel_size = 0.0
        self.cull_front_faces = True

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
        # Clear the six faces, not just the one drawn last.
        left, bottom = self.origin
        self.framebuffer.clear(
            depth=1.0, viewport=(left, bottom, 3 * self.face_size, 2 * self.face_size)
        )
        self.program['u_light_pos'].write(self.light_position)
        self.program['u_far'].value = self.far

        for face, matrix in enumerate(self.face_view_projections):
            x, y, width, height = atlas_viewport(face, self.face_size)
            self.framebuffer.viewport = (left + x, bottom + y, width, height)
            self.program['u_light_vp'].write(matrix)
            self.drawer.draw(casters, self.cull_front_faces)

    def release(self) -> None:
        """Free the GPU objects (call when the light is removed)."""
        if self._owns_drawer:
            self.drawer.release()
            self.program.release()
        if self._owns_target:
            self.framebuffer.release()
            self.depth_texture.release()
