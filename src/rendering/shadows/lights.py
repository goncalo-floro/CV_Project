"""Light sources and the camera matrices used to render their shadow maps.

Pure maths (PyGLM only), no OpenGL: everything here can be unit-tested
without a GPU (tests/test_shadow_lights.py).

World convention: metres, X/Y on the floor, Z up.
Guide for this file: docs/sombras/01_etapa1.md
"""

from dataclasses import dataclass
from math import atan
from typing import Any, List, Optional, Tuple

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
        source: The lamp it comes from: casters with the same ``source`` do
            not block it (see casters.py). None: everything does.
    """

    position: glm.vec3
    direction: glm.vec3
    inner_angle_deg: float = 25.0
    outer_angle_deg: float = 40.0
    flux_lm: float = 800.0
    kelvin: float = 3000.0
    range_m: float = 10.0
    source: Optional[Any] = None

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
    """The size of one texel in metres, 1 m away from the light.

    The shaders multiply it by the point's distance, because a texel covers
    more surface the further it is from the light."""
    return 2 * glm.tan(glm.radians(light.outer_angle_deg)) / resolution

# --- Point light ------------------------------------------------------------

# Extra texels around each 90-degree face, so the PCF kernel (up to 3 texels,
# plus the hardware 2x2) never reads the neighbouring tile of the atlas.
POINT_GUARD_TEXELS = 4

# The six cameras of a point light: (forward, up). The order is part of the
# contract with point_face() in shadow_sampling.glsl: +X -X +Y -Y +Z -Z.
CUBE_FACES = (
    ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
)


@dataclass(frozen=True)
class PointLight:
    """A light that shines in every direction (a bare bulb, a floor lamp).

    Attributes:
        position: Where the light is, in metres.
        flux_lm: Luminous flux in lumens (used by shading / lux, not shadows).
        kelvin: Colour temperature (used by shading, not shadows).
        range_m: How far the shadow cameras see, in metres.
        dome: Ceiling light: shines mostly downwards and a little onto the
            ceiling around it (shading / lux only).
        source: As in :class:`SpotLight`.
    """

    position: glm.vec3
    flux_lm: float = 800.0
    kelvin: float = 3000.0
    range_m: float = 10.0
    dome: bool = False
    source: Optional[Any] = None

    def __post_init__(self) -> None:
        if self.range_m <= SHADOW_NEAR_M:
            raise ValueError("Light range must be greater than shadow near plane.")


def point_face_half_tan(face_size: int) -> float:
    """tan(fov / 2) of a face camera: a bit more than tan(45) = 1, so that
    the 90-degree region leaves POINT_GUARD_TEXELS free on each side."""
    return face_size / (face_size - 2 * POINT_GUARD_TEXELS)


def point_face_fov(face_size: int) -> float:
    """Field of view of a face camera, in radians (slightly above 90 deg)."""
    return 2.0 * atan(point_face_half_tan(face_size))


def point_texel_size(face_size: int) -> float:
    """The size of one texel in metres, 1 m away along the face's axis."""
    return 2.0 * point_face_half_tan(face_size) / face_size


def cube_face_view_projections(
    position: glm.vec3, fov: float, near: float, far: float
) -> List[glm.mat4]:
    """World -> clip matrices of the six cameras placed at ``position``.

    Nothing here is specific to shadows: the same six cameras can capture a
    reflection probe later."""
    eye = glm.vec3(position)
    projection = glm.perspective(fov, 1.0, near, far)
    return [
        projection * glm.lookAt(eye, eye + glm.vec3(*forward), glm.vec3(*up))
        for forward, up in CUBE_FACES
    ]


def atlas_viewport(face: int, face_size: int) -> Tuple[int, int, int, int]:
    """The tile of ``face`` in the 3x2 atlas, as (x, y, width, height)."""
    column, row = face % 3, face // 3
    return (column * face_size, row * face_size, face_size, face_size)


# --- Sun --------------------------------------------------------------------


@dataclass(frozen=True)
class SunLight:
    """Parallel light from very far away.

    Attributes:
        direction: Where the light goes (from the sun to the house).
        center: Centre of the sphere the shadow map must cover, in metres.
        radius: Radius of that sphere, in metres.
        illuminance_lx: Lux on a surface facing the sun. There is no flux nor
            distance: the sun is equally strong everywhere in the house.
        kelvin: Colour temperature.
    """

    direction: glm.vec3
    center: glm.vec3
    radius: float
    illuminance_lx: float = 100_000.0
    kelvin: float = 5500.0

    def __post_init__(self) -> None:
        if glm.length(glm.vec3(self.direction)) < 1e-6:
            raise ValueError("SunLight.direction must not be zero")
        if self.radius <= 0:
            raise ValueError("SunLight.radius must be positive")


def sun_view_projection(light: SunLight) -> glm.mat4:
    """World -> clip: a box around the sphere, seen along the sun's rays."""
    forward = glm.normalize(glm.vec3(light.direction))
    up = WORLD_UP if abs(glm.dot(forward, WORLD_UP)) < PARALLEL_LIMIT else FALLBACK_UP
    center, r = glm.vec3(light.center), light.radius
    view = glm.lookAt(center - forward * r, center, up)
    return glm.ortho(-r, r, -r, r, 0.0, 2.0 * r) * view


def sun_texel_size(light: SunLight, resolution: int) -> float:
    """The size of one texel in metres, the same at any distance.

    ``spot_shadow`` in the shader multiplies it by ``clip.w``, which is the
    distance in a perspective projection and 1 in an orthographic one."""
    return 2.0 * light.radius / resolution
