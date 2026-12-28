"""Shadow map of ONE spot light: a depth texture plus the framebuffer that
renders into it ("the depth photograph taken from the lamp").

Guide for this file: docs/sombras/01_etapa1.md (passos 7 and 8).
"""

from typing import Iterable, Optional

import glm
import moderngl

from ._resources import load_shader
from .atlas import ShadowTile, depth_target
from .caster_drawer import CasterDrawer
from .casters import ShadowCaster
from .lights import SpotLight, spot_texel_size, spot_view_projection

DEFAULT_RESOLUTION = 1024  # texels per side (00_teoria.md, section 6)


def spot_drawer(ctx: moderngl.Context) -> CasterDrawer:
    """The depth program of the spot maps, with its VertexArrays."""
    program = ctx.program(
        vertex_shader=load_shader("depth.vert"),
        fragment_shader=load_shader("depth.frag"),
    )
    return CasterDrawer(ctx, program)


class SpotShadowMap:
    """Depth texture + framebuffer for one spot light.

    Attributes:
        depth_texture: The shadow map itself. Other passes read it.
        light_view_projection: The world -> light clip matrix used in the last
            :meth:`render`. The lighting pass needs exactly the same matrix to
            find where a point falls in the map.
    """

    def __init__(
        self,
        ctx: moderngl.Context,
        resolution: int = DEFAULT_RESOLUTION,
        tile: Optional[ShadowTile] = None,
        drawer: Optional[CasterDrawer] = None,
    ) -> None:
        """``tile`` and ``drawer`` are the caller's when it shares them among
        several maps; without them the map makes (and releases) its own."""
        self.ctx = ctx
        self.resolution = resolution
        self._owns_target, self._owns_drawer = tile is None, drawer is None
        if tile is None:
            tile = ShadowTile(*depth_target(ctx, (resolution, resolution)), (0, 0))
        self.depth_texture, self.framebuffer, self.origin = tile
        self.drawer = spot_drawer(ctx) if drawer is None else drawer
        self.program = self.drawer.program
        self.light_view_projection = glm.mat4(1.0)
        self.light_position = glm.vec3(0.0)
        self.texel_size = 0.0
        self.cull_front_faces = True

    def render(self, light: SpotLight, casters: Iterable[ShadowCaster]) -> None:
        """Draw every caster's depth, seen from ``light``, into the texture."""
        self.light_view_projection = spot_view_projection(light)
        self.light_position = glm.vec3(light.position)
        self.texel_size = spot_texel_size(light, self.resolution)
        viewport = (*self.origin, self.resolution, self.resolution)
        self.framebuffer.use()
        self.framebuffer.viewport = viewport
        self.framebuffer.clear(depth=1.0, viewport=viewport)
        self.program['u_light_vp'].write(self.light_view_projection)
        self.drawer.draw(casters, self.cull_front_faces)

    def release(self) -> None:
        """Given: free the GPU objects (call when the light is removed)."""
        if self._owns_drawer:
            self.drawer.release()
            self.program.release()
        if self._owns_target:
            self.framebuffer.release()
            self.depth_texture.release()
