"""Daylight: the sun and the sky as the renderer uses them.

Turns ``scene.sun.SunSettings`` into a :class:`Daylight`, which
``Frame.daylight`` carries to the passes:

* the sun: a directional light with its own shadow map (``shadows.SunLight``);
* the light the sky and the sun leave *inside* the room, as one average
  value, exactly like the lamps' reflected light (``indirect_light``);
* the colour of the sky seen through the windows.

Clear sky, no clouds and no neighbouring buildings. Glass is taken as
perfectly clear, as in the shadow maps. Doc: docs/sol/README.md.
"""

from dataclasses import dataclass
from math import exp, radians, sin, sqrt
from typing import Any, Optional, Tuple

import glm
import numpy as np

from .indirect_light import FLOOR_REFLECTANCE, room_surfaces
from .shadows import SunLight

if __package__ and __package__.startswith("src."):
    from ..scene.sun import TWILIGHT_DEG
else:
    from scene.sun import TWILIGHT_DEG

# Clear-sky model of the IES (Illuminating Engineering Society).
SUN_OUTSIDE_ATMOSPHERE_LX = 127_500.0
ATMOSPHERE_EXTINCTION = 0.21
SKY_AT_HORIZON_LX = 800.0
SKY_RANGE_LX = 15_500.0
GROUND_REFLECTANCE = 0.2
# A real night indoors is black on a screen; this keeps the shapes visible.
# It is a viewing aid, not a measurement, and any lamp replaces it.
NIGHT_VISION_LX = 8.0
# Lamps give a room some 100 lx, the sun thousands. The eye adapts; the
# image does it by lowering the exposure as daylight grows past REFERENCE.
# Less than 1 = not completely, so noon still looks brighter than dawn.
ADAPTATION_REFERENCE_LX = 60.0
ADAPTATION_STRENGTH = 0.85

# Sky colour (sRGB) by the sun's altitude in degrees.
_SKY_ALTITUDES = (-12.0, -4.0, 1.0, 12.0, 40.0)
_SKY_COLORS = np.array(
    (
        (0.02, 0.03, 0.07),
        (0.16, 0.19, 0.36),
        (0.93, 0.62, 0.42),
        (0.68, 0.81, 0.93),
        (0.47, 0.70, 0.93),
    )
)


@dataclass(frozen=True)
class Daylight:
    """The daylight of one frame.

    Attributes:
        sun: The directional light, or ``None`` when it is below the horizon.
        indoor_lx: Average daylight inside, without the direct sun patches.
        sky_color: sRGB, what is seen through the openings.
        sky_share: How much of the light on open ground comes from the sky,
            0 to 1; the rest is the direct sun, which the house can block.
    """

    sun: Optional[SunLight]
    indoor_lx: float
    sky_color: Tuple[float, float, float]
    sky_share: float = 1.0

    @property
    def exposure_scale(self) -> float:
        """The eye adapting to daylight (1 = no change, as at night)."""
        excess = max(self.indoor_lx / ADAPTATION_REFERENCE_LX, 1.0)
        return excess**-ADAPTATION_STRENGTH


def sun_illuminance_lx(altitude_deg: float) -> float:
    """Direct sun on a surface facing it. The lower the sun, the more air
    the light crosses and the weaker it gets."""
    if altitude_deg <= 0:
        return 0.0
    return SUN_OUTSIDE_ATMOSPHERE_LX * exp(-ATMOSPHERE_EXTINCTION / sin(radians(altitude_deg)))


def sky_illuminance_lx(altitude_deg: float) -> float:
    """Light of the whole sky (without the sun) on open ground."""
    if altitude_deg > 0:
        return SKY_AT_HORIZON_LX + SKY_RANGE_LX * sqrt(sin(radians(altitude_deg)))
    # Twilight: fades to nothing at -6 degrees.
    return SKY_AT_HORIZON_LX * max(0.0, 1.0 - altitude_deg / TWILIGHT_DEG)


def sun_kelvin(altitude_deg: float) -> float:
    """Orange at the horizon, nearly white when high."""
    return 2000.0 + 3500.0 * (1.0 - exp(-max(altitude_deg, 0.0) / 10.0))


def indoor_daylight_lx(room: Any, direction: Tuple[float, float, float], altitude_deg: float) -> float:
    """Average daylight inside, with the same integrating sphere as
    ``indirect_light.ambient_lux``: flux in / (area * (1 - reflectance)).

    The sky's light counts from the moment it comes in; the sun's only after
    its first bounce (on the floor), because the direct part is drawn by the
    shaders with the shadow map.
    """
    sun_lx, sky_lx = sun_illuminance_lx(altitude_deg), sky_illuminance_lx(altitude_deg)
    ground_lx = sky_lx + sun_lx * max(direction[2], 0.0)
    # A window sees half of the sky and half of the ground.
    facade_lx = 0.5 * sky_lx + 0.5 * GROUND_REFLECTANCE * ground_lx
    normals = room.interior_normals
    flux = 0.0
    for opening in room.openings:
        nx, ny = normals[opening.wall_index]
        facing = max(-(nx * direction[0] + ny * direction[1]), 0.0)
        flux += opening.width * opening.height * (
            facade_lx + sun_lx * facing * FLOOR_REFLECTANCE
        )
    area, reflectance = room_surfaces(room)
    return float(flux / (area * (1 - reflectance)))


def daylight_for(settings: Any, room: Any) -> Daylight:
    """The daylight of ``room`` with these ``SunSettings``."""
    direction, altitude = settings.direction, settings.altitude_deg
    sun = None
    if altitude > 0:
        # The sphere around the whole house, so the shadow map holds all of it.
        low, high = room.outer_array.min(axis=0), room.outer_array.max(axis=0)
        size = glm.vec3(high[0] - low[0], high[1] - low[1], room.wall_height)
        sun = SunLight(
            direction=-glm.vec3(*direction),
            center=glm.vec3(low[0], low[1], 0.0) + size / 2,
            radius=glm.length(size) / 2 + 0.2,
            illuminance_lx=sun_illuminance_lx(altitude),
            kelvin=sun_kelvin(altitude),
        )
    sky = tuple(
        float(np.interp(altitude, _SKY_ALTITUDES, _SKY_COLORS[:, channel])) for channel in range(3)
    )
    sky_share = 1.0
    if sun is not None:
        sky_lx = sky_illuminance_lx(altitude)
        sky_share = sky_lx / (sky_lx + sun.illuminance_lx * direction[2])
    return Daylight(sun, indoor_daylight_lx(room, direction, altitude), sky, sky_share)
