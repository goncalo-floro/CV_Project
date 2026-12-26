"""Upload of PIL images (glTF textures) to the GPU, with caching.

Textures are plain RGBA8 with mipmaps, trilinear filtering and REPEAT
wrapping (glTF UVs may leave 0..1). Colour textures stay sRGB-encoded in
memory: the G-buffer shader converts the base colour to linear itself
(exact sRGB curve, as ``gpu_scene._srgb_to_linear``), so no sRGB texture
format is needed.

Orientation: trimesh flips V when loading glTF (``v = 1 - v_gltf``), so
image row 0 (the top) is at ``v = 1`` (see ``scene.catalog._face_colors``).
OpenGL puts the first uploaded row at ``v = 0``, hence images are flipped
vertically before upload.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Tuple

if TYPE_CHECKING:
    import moderngl
    from PIL import Image

MAX_ANISOTROPY = 8.0


class TextureCache:
    """GPU textures of PIL images, uploaded once per image object.

    The cache keys on ``id(image)`` and keeps a reference to the image, so
    the id cannot be reused by another object while the entry exists.
    """

    def __init__(self, ctx: "moderngl.Context") -> None:
        self.ctx = ctx
        self._cache: Dict[Tuple[int, bool], Tuple["Image.Image", "moderngl.Texture"]] = {}
        # 1x1 fallbacks for materials without a texture.
        self.white = self._solid((255, 255, 255, 255))  # base colour, MR, occlusion
        self.flat_normal = self._solid((128, 128, 255, 255))  # tangent-space +Z

    def from_pil(self, image: "Image.Image", srgb: bool = False) -> "moderngl.Texture":
        """The texture of ``image`` (uploaded on first use).

        ``srgb`` says whether the image holds colour (sRGB) or data
        (normals, metallic-roughness); the decode is done in the shader,
        the flag only keeps the two uses apart in the cache.
        """
        key = (id(image), srgb)
        entry = self._cache.get(key)
        if entry is not None:
            return entry[1]

        from PIL import Image as PILImage

        rgba = image.convert("RGBA").transpose(PILImage.Transpose.FLIP_TOP_BOTTOM)
        texture = self.ctx.texture(rgba.size, 4, rgba.tobytes())
        texture.repeat_x = texture.repeat_y = True
        texture.build_mipmaps()
        texture.filter = (self.ctx.LINEAR_MIPMAP_LINEAR, self.ctx.LINEAR)
        texture.anisotropy = MAX_ANISOTROPY
        self._cache[key] = (image, texture)
        return texture

    def _solid(self, rgba: Tuple[int, int, int, int]) -> "moderngl.Texture":
        texture = self.ctx.texture((1, 1), 4, bytes(rgba))
        texture.filter = (self.ctx.NEAREST, self.ctx.NEAREST)
        return texture

    def __len__(self) -> int:
        return len(self._cache)

    def release(self) -> None:
        for _, texture in self._cache.values():
            texture.release()
        self._cache.clear()
        self.white.release()
        self.flat_normal.release()
