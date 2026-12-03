"""PBR material (glTF metallic-roughness) as seen by the G-buffer shader.

A :class:`Material` holds the factors and the (optional) textures of one
glTF material, or of a flat-coloured room surface. :meth:`Material.bind`
sets the shader uniforms and binds the textures to fixed units:

==== ===================== ============================================
unit uniform               content (missing texture -> default)
==== ===================== ============================================
0    ``u_base_color_tex``  sRGB base colour, alpha (white)
1    ``u_mr_tex``          G = roughness, B = metallic (white)
2    ``u_normal_tex``      tangent-space normal map (flat +Z)
3    ``u_occlusion_tex``   R = ambient occlusion (white)
==== ===================== ============================================

Scalar uniforms: ``u_base_color_factor`` (vec4, linear), ``u_metallic``,
``u_roughness``, ``u_normal_scale``, ``u_occlusion_strength`` and
``u_alpha_cutoff`` (fragments with alpha below it are discarded; 0 keeps
everything).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Tuple

if TYPE_CHECKING:
    import moderngl
    from PIL import Image

    from src.rendering.textures import TextureCache

# Texture units used by the G-buffer program.
UNIT_BASE_COLOR = 0
UNIT_METALLIC_ROUGHNESS = 1
UNIT_NORMAL = 2
UNIT_OCCLUSION = 3

OPAQUE, MASK, BLEND = "OPAQUE", "MASK", "BLEND"
DEFAULT_ALPHA_CUTOFF = 0.5  # glTF default for MASK


@dataclass
class Material:
    base_color_factor: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    metallic: float = 1.0  # glTF defaults: metallicFactor = roughnessFactor = 1
    roughness: float = 1.0
    alpha_mode: str = OPAQUE
    alpha_cutoff: float = DEFAULT_ALPHA_CUTOFF  # only used with MASK
    double_sided: bool = False
    normal_scale: float = 1.0
    occlusion_strength: float = 1.0
    base_color_tex: Optional["Image.Image"] = None
    mr_tex: Optional["Image.Image"] = None
    normal_tex: Optional["Image.Image"] = None
    occlusion_tex: Optional["Image.Image"] = None
    name: str = ""

    @property
    def is_blend(self) -> bool:
        """Translucent: cannot go into the G-buffer (needs a forward pass)."""
        return self.alpha_mode == BLEND

    @property
    def effective_alpha_cutoff(self) -> float:
        return self.alpha_cutoff if self.alpha_mode == MASK else 0.0

    @classmethod
    def flat(
        cls,
        rgb: Tuple[int, int, int],
        roughness: float = 0.85,
        metallic: float = 0.0,
        double_sided: bool = False,
        name: str = "",
    ) -> "Material":
        """Untextured material of an sRGB 0-255 colour (room surfaces).

        The factor is converted to linear here, since only texture samples
        are decoded in the shader.
        """
        linear = tuple(srgb_to_linear(c / 255.0) for c in rgb)
        return cls(
            base_color_factor=(*linear, 1.0),
            metallic=metallic,
            roughness=roughness,
            double_sided=double_sided,
            name=name,
        )

    @classmethod
    def from_trimesh(cls, material: Any) -> "Material":
        """Material from a trimesh ``PBRMaterial`` (or a simple one / None).

        Trimesh keeps ``baseColorFactor`` as 0-255 integers and leaves
        absent glTF fields as ``None``, which map to the glTF defaults. The
        texture images are kept as PIL images; they are uploaded on
        :meth:`bind` through the :class:`TextureCache`. Trimesh drops
        ``normalTexture.scale`` / ``occlusionTexture.strength``, so those
        keep the glTF default 1.
        """
        if material is None:
            return cls()
        factor = getattr(material, "baseColorFactor", None)
        if factor is not None:
            # glTF's factor is already linear; trimesh only rescaled it.
            base = tuple(float(c) / 255.0 for c in factor)
            if len(base) == 3:
                base = (*base, 1.0)
        else:
            base = (1.0, 1.0, 1.0, 1.0)

        def scalar(name: str, default: float) -> float:
            value = getattr(material, name, None)
            return default if value is None else float(value)

        alpha_mode = getattr(material, "alphaMode", None) or OPAQUE
        return cls(
            base_color_factor=base,  # type: ignore[arg-type]
            metallic=scalar("metallicFactor", 1.0),
            roughness=scalar("roughnessFactor", 1.0),
            alpha_mode=str(alpha_mode).upper(),
            alpha_cutoff=scalar("alphaCutoff", DEFAULT_ALPHA_CUTOFF),
            double_sided=bool(getattr(material, "doubleSided", False)),
            base_color_tex=_image(material, "baseColorTexture"),
            mr_tex=_image(material, "metallicRoughnessTexture"),
            normal_tex=_image(material, "normalTexture"),
            occlusion_tex=_image(material, "occlusionTexture"),
            name=str(getattr(material, "name", "") or ""),
        )

    def bind(self, program: "moderngl.Program", textures: "TextureCache") -> None:
        """Set this material's uniforms on ``program`` and bind its textures.

        Uniforms the program does not use are skipped, so debug or
        simplified shaders can share the call.
        """
        _set(program, "u_base_color_factor", tuple(self.base_color_factor))
        _set(program, "u_metallic", float(self.metallic))
        _set(program, "u_roughness", float(self.roughness))
        _set(program, "u_alpha_cutoff", float(self.effective_alpha_cutoff))
        _set(program, "u_normal_scale", float(self.normal_scale))
        _set(program, "u_occlusion_strength", float(self.occlusion_strength))

        slots = (
            ("u_base_color_tex", UNIT_BASE_COLOR, self.base_color_tex, True, textures.white),
            ("u_mr_tex", UNIT_METALLIC_ROUGHNESS, self.mr_tex, False, textures.white),
            ("u_normal_tex", UNIT_NORMAL, self.normal_tex, False, textures.flat_normal),
            ("u_occlusion_tex", UNIT_OCCLUSION, self.occlusion_tex, False, textures.white),
        )
        for uniform, unit, image, srgb, fallback in slots:
            texture = fallback if image is None else textures.from_pil(image, srgb)
            texture.use(location=unit)
            _set(program, uniform, unit)


def srgb_to_linear(c: float) -> float:
    """Same approximation as the shader (gamma 2.2)."""
    return float(c) ** 2.2


def _set(program: "moderngl.Program", name: str, value: Any) -> None:
    if name in program:
        program[name].value = value


def _image(material: Any, attribute: str) -> Optional["Image.Image"]:
    image = getattr(material, attribute, None)
    # trimesh gives PIL images; anything else (e.g. arrays) is ignored.
    return image if hasattr(image, "convert") else None
