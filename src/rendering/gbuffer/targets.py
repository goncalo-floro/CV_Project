"""The G-buffer's render targets: four colour textures and a depth texture.

A G-buffer ("geometry buffer") stores, for every pixel of the view, what
the lighting will need instead of a final colour:

============ ========= ===================================================
attachment   format    content
============ ========= ===================================================
``albedo``   RGBA8     rgb = base colour (linear), a = 1 where there is
                       geometry (0 = background)
``normal``   RGBA16F   xyz = world-space normal (normal map applied)
``position`` RGBA32F   xyz = world position in metres (16F is too coarse
                       at the 200 m far plane)
``material`` RGBA8     r = metallic, g = roughness, b = occlusion
``depth``    depth 24  hardware depth (for the PBR, shadow and lux passes)
============ ========= ===================================================

The colour attachments are written by ``shaders/gbuffer.frag`` at
``layout(location = 0..3)``, in the order of :data:`ATTACHMENTS`.
"""

from typing import Dict, List, Optional, Tuple

import moderngl

# (name, components, dtype), in fragment-shader output order.
# moderngl dtypes: "f1" is normalised RGBA8 (0..1 stored in a byte), the
# format meant here; "u1" would be RGBA8UI, an *integer* format that float
# shader outputs cannot be written to (the result is undefined).
ATTACHMENTS: Tuple[Tuple[str, int, str], ...] = (
    ("albedo", 4, "f1"),
    ("normal", 4, "f2"),
    ("position", 4, "f4"),
    ("material", 4, "f1"),
)


class GBuffer:
    """Owns the G-buffer textures and their framebuffer.

    The textures are created by :meth:`ensure_size` (first call) and
    recreated only when the view's size changes (the window is resizable).

    Attributes:
        albedo, normal, position, material: The colour textures (see the
            module docstring), ``None`` until the first ``ensure_size``.
        depth: The depth texture.
        framebuffer: Draws into all of them at once.
        near, far: Camera planes of the last fill (to linearise ``depth``).
    """

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self.size: Tuple[int, int] = (0, 0)
        self.albedo: Optional[moderngl.Texture] = None
        self.normal: Optional[moderngl.Texture] = None
        self.position: Optional[moderngl.Texture] = None
        self.material: Optional[moderngl.Texture] = None
        self.depth: Optional[moderngl.Texture] = None
        self.framebuffer: Optional[moderngl.Framebuffer] = None
        # Near / far planes of the camera that last filled the buffer, so
        # readers can turn ``depth`` back into metres (set by the pass).
        self.near: float = 0.05
        self.far: float = 200.0

    @property
    def colors(self) -> List[moderngl.Texture]:
        """The colour textures, in attachment order."""
        return [getattr(self, name) for name, _, _ in ATTACHMENTS]

    def ensure_size(self, size: Tuple[int, int]) -> bool:
        """Make the textures ``size`` pixels; returns True if they were
        (re)created (their old content is then gone)."""
        size = (max(1, int(size[0])), max(1, int(size[1])))
        if self.framebuffer is not None and size == self.size:
            return False
        self.release()
        for name, components, dtype in ATTACHMENTS:
            texture = self.ctx.texture(size, components, dtype=dtype)
            # One G-buffer texel per screen pixel: no filtering, no wrapping.
            texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
            texture.repeat_x = texture.repeat_y = False
            setattr(self, name, texture)
        self.depth = self.ctx.depth_texture(size)
        self.depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.depth.repeat_x = self.depth.repeat_y = False
        # Plain sampler2D reads (the depth value), not shadow comparisons.
        self.depth.compare_func = ""
        self.framebuffer = self.ctx.framebuffer(
            color_attachments=self.colors, depth_attachment=self.depth
        )
        self.size = size
        return True

    def use(self) -> None:
        """Draw into the G-buffer from now on (whole texture as viewport)."""
        self.framebuffer.use()
        self.ctx.viewport = (0, 0, *self.size)

    def clear(self) -> None:
        """Everything to 0 (albedo alpha 0 = background), depth to 1 (far)."""
        self.framebuffer.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)

    def bind_textures(self, start_unit: int = 0) -> Dict[str, int]:
        """Bind albedo, normal, position, material and depth to consecutive
        texture units from ``start_unit``; returns ``{name: unit}``."""
        units = {}
        names = [name for name, _, _ in ATTACHMENTS] + ["depth"]
        for offset, name in enumerate(names):
            unit = start_unit + offset
            getattr(self, name).use(location=unit)
            units[name] = unit
        return units

    def release(self) -> None:
        if self.framebuffer is not None:
            self.framebuffer.release()
        for name in [name for name, _, _ in ATTACHMENTS] + ["depth"]:
            texture = getattr(self, name)
            if texture is not None:
                texture.release()
            setattr(self, name, None)
        self.framebuffer = None
        self.size = (0, 0)
