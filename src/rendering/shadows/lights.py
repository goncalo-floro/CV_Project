"""Light sources and the camera matrices used to render their shadow maps.

Pure maths (PyGLM only), no OpenGL: everything here can be unit-tested
without a GPU (tests/test_shadow_lights.py).

World convention: metres, X/Y on the floor, Z up.
Guide for this file: docs/sombras/01_etapa1.md
"""

from dataclasses import dataclass

import glm

# Near plane of every shadow camera, in metres. As large as possible because
# perspective depth precision is concentrated near it (00_teoria.md, section 6).
SHADOW_NEAR_M = 0.05

WORLD_UP = glm.vec3(0.0, 0.0, 1.0)
FALLBACK_UP = glm.vec3(0.0, 1.0, 0.0)
PARALLEL_LIMIT = 0.99


@dataclass(frozen=True)
class SpotLight:
    """A cone of light (downlight, spotlight).

    The fields are the module's public contract (the prototype and, later,
    the rest of the pipeline create SpotLights), so they are fixed.

    Attributes:
        position: Where the light is, in metres.
        direction: Where it points. Any non-zero length; normalise before use.
        inner_angle_deg: Half-angle of the fully lit core of the cone.
        outer_angle_deg: Half-angle where the light ends (edge of the cone).
        flux_lm: Luminous flux in lumens (used by shading / lux, not shadows).
        kelvin: Colour temperature (used by shading, not shadows).
        range_m: How far the shadow camera sees (its far plane), in metres.
    """

    position: glm.vec3
    direction: glm.vec3
    inner_angle_deg: float = 25.0
    outer_angle_deg: float = 40.0
    flux_lm: float = 800.0
    kelvin: float = 3000.0
    range_m: float = 10.0

    def __post_init__(self) -> None:
        """Reject lights that cannot produce a valid shadow camera."""
        if glm.length(glm.vec3(self.direction)) < 1e-6:
            raise ValueError("SpotLight.direction must not be zero")
        if not (0 < self.inner_angle_deg <= self.outer_angle_deg < 90):
            raise ValueError("Invalid light angles.")

        if self.range_m <= SHADOW_NEAR_M:
            raise ValueError("Light range must be greater than shadow near plane.")


def spot_view_matrix(light: SpotLight) -> glm.mat4:
    """World -> light space: a camera placed at the light, looking along it."""
    eye = glm.vec3(light.position)
    forward = glm.normalize(glm.vec3(light.direction))
    up = WORLD_UP if abs(glm.dot(forward, WORLD_UP)) < PARALLEL_LIMIT else FALLBACK_UP
    return glm.lookAt(eye, eye + forward, up)


def spot_projection_matrix(
    light: SpotLight, near: float = SHADOW_NEAR_M
) -> glm.mat4:
    """Light space -> clip space: a perspective frustum that contains the cone."""
    fov = glm.radians(light.outer_angle_deg * 2)
    return glm.perspective(fov, 1.0, near, light.range_m)


def spot_view_projection(
    light: SpotLight, near: float = SHADOW_NEAR_M
) -> glm.mat4:
    """The single matrix the shaders use: world -> light clip space."""
    return spot_projection_matrix(light, near) * spot_view_matrix(light)

def spot_texel_size(light: SpotLight, resolution: int) -> float:
    """The size of one texel in metres at the light's far plane.

    This is used to decide whether a shadow map is detailed enough for a
    given light. The far plane is the worst case because it is the largest
    area projected onto the same number of texels."""
    return 2 * glm.tan(glm.radians(light.outer_angle_deg)) / resolution