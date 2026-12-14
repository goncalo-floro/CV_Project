"""Photometry shared by the image and the lux map, so they never disagree:
intensity (cd) of each light and the GLSL ``direct_illuminance`` (lux)."""

from math import cos, pi, radians
from typing import Any, Optional, Sequence

import numpy as np

if __package__ and __package__.startswith("src."):
    from ..scene.luminaires import light_color
else:
    from scene.luminaires import light_color


def point_intensity_cd(flux_lm: float) -> float:
    return flux_lm / (4 * pi)


def downward_intensity_cd(flux_lm: float) -> float:
    """Lambertian, I = I0 cos(a): I0 = flux / pi."""
    return flux_lm / pi


def spot_intensity_cd(flux_lm: float, inner_angle_deg: float, outer_angle_deg: float) -> float:
    """Counts the smoothstep edge, so the spot emits exactly ``flux_lm``."""
    cos_inner = cos(radians(min(inner_angle_deg, outer_angle_deg)))
    cos_outer = cos(radians(outer_angle_deg))
    solid_angle = 2 * pi * (1 - (cos_inner + cos_outer) / 2)
    return flux_lm / max(solid_angle, 1e-9)


def light_rgb(kelvin: float) -> tuple:
    """Luminance 1: lumens set the brightness, Kelvin only the tint."""
    r, g, b = light_color(kelvin)
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return (r / y, g / y, b / y)


def is_spot(light: Any) -> bool:
    return hasattr(light, "direction")


# Needs shadows.glsl_system_library() and MAX_LIGHTS before it.
GLSL_DIRECT_LIGHT = """
uniform int u_light_count;
uniform int u_is_point[MAX_LIGHTS];
uniform int u_downward[MAX_LIGHTS];     // point on the ceiling: lower hemisphere only
uniform int u_slot[MAX_LIGHTS];         // -1 = no shadow
uniform vec3 u_pos[MAX_LIGHTS];
uniform vec3 u_dir[MAX_LIGHTS];
uniform float u_cos_inner[MAX_LIGHTS];
uniform float u_cos_outer[MAX_LIGHTS];
uniform float u_intensity[MAX_LIGHTS];  // candela
uniform vec3 u_light_rgb[MAX_LIGHTS];

// E = I cos(a) / d^2 * beam * visibility (lux).
float direct_illuminance(int i, vec3 P, vec3 N) {
    vec3 to_light = u_pos[i] - P;
    float dist2 = max(dot(to_light, to_light), 1e-4);
    vec3 L = to_light * inversesqrt(dist2);
    float E = u_intensity[i] * max(dot(N, L), 0.0) / dist2;
    if (E <= 0.0) {
        return 0.0;
    }
    if (u_is_point[i] == 1) {
        if (u_downward[i] == 1) {
            E *= max(L.z, 0.0);  // cos of the angle from straight down
        }
        return E * point_visibility(u_slot[i], P, N);
    }
    E *= smoothstep(u_cos_outer[i], u_cos_inner[i], dot(-L, u_dir[i]));
    return E * spot_visibility(u_slot[i], P, N);
}
"""


def set_light_uniforms(program: Any, lights: Sequence[Any], system: Optional[Any]) -> None:
    """Fill :data:`GLSL_DIRECT_LIGHT`'s uniforms (``system`` None: no shadows)."""
    rows = []
    for index, light in enumerate(lights):
        downward = 0
        if is_spot(light):
            outer = cos(radians(light.outer_angle_deg))
            inner = cos(radians(min(light.inner_angle_deg, light.outer_angle_deg)))
            direction = np.asarray(tuple(light.direction), dtype=np.float64)
            direction /= max(np.linalg.norm(direction), 1e-12)
            intensity = spot_intensity_cd(
                light.flux_lm, light.inner_angle_deg, light.outer_angle_deg
            )
            is_point = 0
        else:
            outer, inner, direction = -1.0, -1.0, np.array((0.0, 0.0, -1.0))
            downward = 1 if getattr(light, "downward", False) else 0
            intensity = (
                downward_intensity_cd(light.flux_lm)
                if downward
                else point_intensity_cd(light.flux_lm)
            )
            is_point = 1
        slot = system.slot_of(index) if system is not None else -1
        rows.append(
            (
                is_point,
                slot,
                tuple(float(v) for v in light.position),
                tuple(float(v) for v in direction),
                inner,
                outer,
                intensity,
                light_rgb(light.kelvin),
                downward,
            )
        )
    _set(program, "u_light_count", len(rows))
    if not rows:
        return
    names = (
        "u_is_point", "u_slot", "u_pos", "u_dir",
        "u_cos_inner", "u_cos_outer", "u_intensity", "u_light_rgb", "u_downward",
    )
    for column, name in enumerate(names):
        uniform = program.get(name, None)
        if uniform is None:
            continue  # unused, removed by the compiler
        values = [row[column] for row in rows]
        values += [values[-1]] * (uniform.array_length - len(values))
        uniform.value = values


def _set(program: Any, name: str, value: Any) -> None:
    uniform = program.get(name, None)
    if uniform is not None:
        uniform.value = value
