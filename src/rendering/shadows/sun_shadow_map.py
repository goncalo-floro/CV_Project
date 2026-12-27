"""Shadow map of the sun: the spot's map with parallel rays.

Only the camera changes (orthographic instead of perspective); the depth
texture, the shaders and the sampling are the spot light's.
"""

from typing import Iterable

import moderngl

from .casters import ShadowCaster
from .lights import SunLight, sun_texel_size, sun_view_projection
from .shadow_map import SpotShadowMap

# One map covers the whole house, so it needs more texels than a lamp's.
SUN_RESOLUTION = 4096


class SunShadowMap(SpotShadowMap):
    """Depth texture + framebuffer for the sun."""

    def __init__(self, ctx: moderngl.Context, resolution: int = SUN_RESOLUTION) -> None:
        super().__init__(ctx, resolution)
        # Lamps are inside the room, the sun is outside: with the front
        # faces culled, the map would hold the *inner* face of the walls and
        # the bias would let a line of light through along the skirting.
        self.cull_front_faces = False

    def render(self, light: SunLight, casters: Iterable[ShadowCaster]) -> None:
        self.light_view_projection = sun_view_projection(light)
        self.texel_size = sun_texel_size(light, self.resolution)
        self.framebuffer.use()
        self.framebuffer.clear(depth=1.0)
        self.program["u_light_vp"].write(self.light_view_projection)
        self.drawer.draw(casters, self.cull_front_faces)
