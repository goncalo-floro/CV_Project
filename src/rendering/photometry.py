"""Photometry of the luminaires: what the lighting shaders need per light.

``frame.lights`` holds ``shadows.SpotLight`` / ``shadows.PointLight``
objects described like real lamps (lumens, Kelvin, cone angles). The
shaders want, per light, the luminous intensity in candela, the cosines of
the cone and a linear RGB colour. Both the PBR shading and the lux map must
use the *same* numbers (the lux map has to agree with the image), so the
conversion lives here, in one place.

Units:
  - flux: lumen (lm), the light the lamp emits in total;
  - intensity: candela (cd = lm / sr), light per direction;
  - illuminance at a point (computed in the shaders):
    ``E = I * cos(incidence) / d^2`` in lux (lm / m^2).

The light is spread uniformly: over the whole sphere for a point light
(4 pi sr), over the cone of half-angle ``outer`` for a spot
(2 pi (1 - cos outer) sr). The smooth edge between ``inner`` and ``outer``
is left to the shaders (``smoothstep``).
"""

from dataclasses import dataclass
from math import cos, pi, radians
from typing import Any, Tuple

if __package__ and __package__.startswith("src."):
    from ..scene.luminaires import light_color
else:
    from scene.luminaires import light_color

Vec3 = Tuple[float, float, float]

# Direction stored for point lights (unused by the shaders, but the uniform
# arrays need a value).
_NO_DIRECTION: Vec3 = (0.0, 0.0, -1.0)


@dataclass(frozen=True)
class LightParams:
    """One light, ready for the shaders.

    Attributes:
        is_point: True for a point light, False for a spot.
        position: World position, metres.
        direction: Unit vector the spot points to (``_NO_DIRECTION`` for
            point lights).
        cos_inner: Cosine of the half-angle of the fully lit core (spots;
            -1 for point lights).
        cos_outer: Cosine of the half-angle where the light ends (spots;
            -1 for point lights).
        intensity_cd: Luminous intensity, candela.
        color: Linear RGB of the colour temperature, brightest channel = 1.
    """

    is_point: bool
    position: Vec3
    direction: Vec3
    cos_inner: float
    cos_outer: float
    intensity_cd: float
    color: Vec3


def is_spot(light: Any) -> bool:
    """Spots have a direction; point lights do not (same test as ShadowSystem)."""
    return hasattr(light, "direction")


def luminous_intensity(light: Any) -> float:
    """Candela of a light from its lumens, spread uniformly over its solid angle."""
    if is_spot(light):
        solid_angle = 2 * pi * (1 - cos(radians(light.outer_angle_deg)))
    else:
        solid_angle = 4 * pi
    return light.flux_lm / solid_angle


def light_params(light: Any) -> LightParams:
    """Everything the shaders need about one ``SpotLight`` / ``PointLight``."""
    position = tuple(float(v) for v in light.position)
    if is_spot(light):
        dx, dy, dz = (float(v) for v in light.direction)
        length = max((dx * dx + dy * dy + dz * dz) ** 0.5, 1e-12)
        direction = (dx / length, dy / length, dz / length)
        cos_inner = cos(radians(light.inner_angle_deg))
        cos_outer = cos(radians(light.outer_angle_deg))
    else:
        direction, cos_inner, cos_outer = _NO_DIRECTION, -1.0, -1.0
    return LightParams(
        is_point=not is_spot(light),
        position=position,
        direction=direction,
        cos_inner=cos_inner,
        cos_outer=cos_outer,
        intensity_cd=luminous_intensity(light),
        color=tuple(light_color(light.kelvin)),
    )
