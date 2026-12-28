"""One big depth texture shared by the shadow maps of every light of a kind.

A shader can only read a few textures (16 are guaranteed), so with one per
light most lights of a house would have no shadows. Here each light has a
tile of the same texture instead, and a shader needs a single sampler.
"""

from typing import NamedTuple, Optional, Tuple

import moderngl

ATLAS_COLUMNS = 4  # tiles per row; the same number in shadow_system.glsl


class ShadowTile(NamedTuple):
    """Where one shadow map is drawn: a rectangle of a depth texture whose
    lower left corner is ``origin`` (texels)."""

    texture: moderngl.Texture
    framebuffer: moderngl.Framebuffer
    origin: Tuple[int, int]


def depth_target(
    ctx: moderngl.Context, size: Tuple[int, int]
) -> Tuple[moderngl.Texture, moderngl.Framebuffer]:
    """A depth texture for shadow comparisons and a framebuffer to draw it."""
    texture = ctx.depth_texture(size)
    texture.compare_func = "<="
    texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
    texture.repeat_x = False
    texture.repeat_y = False
    return texture, ctx.framebuffer(depth_attachment=texture)


class ShadowAtlas:
    """The shared texture, with as many rows of tiles as the lights need."""

    def __init__(self, ctx: moderngl.Context, tile_size: Tuple[int, int]) -> None:
        self.ctx = ctx
        self.tile_size = tile_size
        self.rows = 0
        self.texture: Optional[moderngl.Texture] = None
        self.framebuffer: Optional[moderngl.Framebuffer] = None

    def ensure(self, count: int) -> bool:
        """Make room for ``count`` tiles. True if the texture is a new one
        (then every tile has to be drawn again)."""
        rows = -(-count // ATLAS_COLUMNS)
        if rows <= self.rows:
            return False
        self.release()
        width, height = self.tile_size
        self.texture, self.framebuffer = depth_target(
            self.ctx, (ATLAS_COLUMNS * width, rows * height)
        )
        self.rows = rows
        return True

    def tile(self, index: int) -> ShadowTile:
        row, column = divmod(index, ATLAS_COLUMNS)
        origin = (column * self.tile_size[0], row * self.tile_size[1])
        return ShadowTile(self.texture, self.framebuffer, origin)

    def release(self) -> None:
        if self.texture is not None:
            self.framebuffer.release()
            self.texture.release()
        self.texture = self.framebuffer = None
        self.rows = 0
