"""Debug view of the G-buffer: one attachment as a picture.

Until the PBR pass exists, the pipeline's image is one of the G-buffer's
attachments, chosen with the ``G`` key (see ``RenderPipeline``):

============== ===========================================================
mode           picture
============== ===========================================================
Albedo         base colour (linear, encoded to sRGB for the screen)
Normal         world-space normal as colour: x red, y green, z (up) blue
Posição        world position, one colour band per metre (``fract``)
Profundidade   distance to the camera: white near, black at
               :data:`DEPTH_RANGE_M` and beyond
Material       metallic in red, roughness in green, occlusion in blue
============== ===========================================================

Pixels with no geometry show :data:`BACKGROUND`. The result is a
``moderngl.Texture`` (opaque RGBA8), which the window shows as it shows any
pipeline image (``GLRenderer.draw_texture``).
"""

from typing import List, Optional, Tuple

import moderngl
import numpy as np

from ._resources import load_shader
from .targets import GBuffer

MODES: List[str] = ["Albedo", "Normal", "Posição", "Profundidade", "Material"]
DEPTH_RANGE_M = 12.0  # depth view: metres from white (eye) to black
# Same colour as the 3D view's background (ui.gl_view.VIEW_BACKGROUND),
# as 0-255 sRGB; turned into linear for the shader.
BACKGROUND = (33, 38, 48)


def _srgb_to_linear(rgb: Tuple[int, int, int]) -> Tuple[float, float, float]:
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return tuple(float(v) for v in linear)


class GBufferDebugView:
    """Draws one attachment of a :class:`GBuffer` into its own texture."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self.program = ctx.program(
            vertex_shader=load_shader("fullscreen.vert"),
            fragment_shader=load_shader("gbuffer_debug.frag"),
        )
        # fullscreen.vert makes its triangle from gl_VertexID: no buffers.
        self._triangle = ctx.vertex_array(self.program, [])
        self.texture: Optional[moderngl.Texture] = None
        self._framebuffer: Optional[moderngl.Framebuffer] = None
        self.program["u_background"].value = _srgb_to_linear(BACKGROUND)
        self.program["u_depth_range"].value = DEPTH_RANGE_M

    def render(self, gbuffer: GBuffer, mode: int) -> moderngl.Texture:
        """The picture of attachment ``MODES[mode]`` of ``gbuffer``."""
        ctx = self.ctx
        self._ensure_size(gbuffer.size)
        self._framebuffer.use()
        ctx.viewport = (0, 0, *gbuffer.size)
        ctx.scissor = None
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)

        for name, unit in gbuffer.bind_textures(0).items():
            self.program["u_" + name].value = unit
        self.program["u_mode"].value = int(mode) % len(MODES)
        self.program["u_near"].value = float(gbuffer.near)
        self.program["u_far"].value = float(gbuffer.far)
        self._triangle.render(moderngl.TRIANGLES, vertices=3)
        return self.texture

    def release(self) -> None:
        for item in (self._framebuffer, self.texture, self._triangle, self.program):
            if item is not None:
                item.release()
        self._framebuffer = self.texture = None

    def _ensure_size(self, size: Tuple[int, int]) -> None:
        if self.texture is not None and self.texture.size == tuple(size):
            return
        for item in (self._framebuffer, self.texture):
            if item is not None:
                item.release()
        self.texture = self.ctx.texture(size, 4)  # RGBA8 (normalised)
        self._framebuffer = self.ctx.framebuffer(color_attachments=[self.texture])
