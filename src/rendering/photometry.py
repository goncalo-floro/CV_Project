"""Light units shared by the PBR shading and the lux map.

Lumens are spread uniformly over the light's solid angle: 4 pi sr for a
point light, 2 pi (1 - cos outer) sr for a spot. The shaders then compute
the illuminance as ``E = I * cos(incidence) / d^2`` (lux).
"""

from dataclasses import dataclass
from math import cos, pi, radians
from typing import Any, Tuple

if __package__ and __package__.startswith("src."):
    from ..scene.luminaires import light_color
else:
    from scene.luminaires import light_color

Vec3 = Tuple[float, float, float]

_NO_DIRECTION: Vec3 = (0.0, 0.0, -1.0)


@dataclass(frozen=True)
class LightParams:
    """One light as the shaders want it (cone cosines are -1 for point lights)."""

    is_point: bool
    position: Vec3
    direction: Vec3
    cos_inner: float
    cos_outer: float
    intensity_cd: float
    color: Vec3  # linear RGB, brightest channel = 1


def is_spot(light: Any) -> bool:
    return hasattr(light, "direction")


def luminous_intensity(light: Any) -> float:
    """Candela from lumens."""
    if is_spot(light):
        solid_angle = 2 * pi * (1 - cos(radians(light.outer_angle_deg)))
    else:
        solid_angle = 4 * pi
    return light.flux_lm / solid_angle


def light_params(light: Any) -> LightParams:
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
