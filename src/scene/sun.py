"""Where the sun is, from the hour and two angles chosen by the user.

Like ``scene.luminaires``, this module only describes the light: it knows
nothing about rendering (``rendering.daylight`` turns it into lux and a
shadow map).

There are no months nor places: the same date gives different suns around
the world, so the user sets directly what matters to the house, the side
the sun is on at noon and how high it gets. A low sun is a winter (or a
place far from the equator), a high one a summer. During the day it goes
around that noon point, 15 degrees per hour: it rises at 6:00, is highest
at 12:00 and sets at 18:00 (solar time), moving clockwise seen from above,
as in the northern hemisphere.
"""

from dataclasses import dataclass
from math import asin, cos, degrees, radians, sin
from typing import Tuple

TWILIGHT_DEG = -6.0  # below this the sky no longer lights anything (civil twilight)
INCLINATION_LIMITS = (5.0, 90.0)
SUNRISE_HOUR, SUNSET_HOUR = 6, 18
# A quarter of an hour: daylight fades so fast at sunset that whole hours
# would jump over it. (Also exact in binary, so the steps never drift.)
HOUR_STEP = 0.25

Vec3 = Tuple[float, float, float]


@dataclass
class SunSettings:
    """What the user chooses.

    Attributes:
        hour: Solar time, 0 to 24 (18.25 = 18:15; first person, Q / E).
        side: Where the noon sun is, seen from the house: angle on the plan
            in radians, counter-clockwise from +X (like the player's yaw).
        inclination_deg: Height of the noon sun above the horizon.
    """

    hour: float = 12.0
    side: float = radians(-90)  # the bottom of the plan
    inclination_deg: float = 50.0

    def step_hour(self, steps: int) -> None:
        """Move ``steps`` quarters of an hour, going around at midnight."""
        self.hour = (self.hour + steps * HOUR_STEP) % 24

    @property
    def clock(self) -> str:
        """The hour as written on a digital clock, e.g. ``"18:15"``."""
        minutes = round(self.hour * 60)
        return "{:02d}:{:02d}".format(minutes // 60 % 24, minutes % 60)

    def set_inclination(self, value: float) -> None:
        low, high = INCLINATION_LIMITS
        self.inclination_deg = min(high, max(low, value))

    def direction_at(self, hour: float) -> Vec3:
        """Unit vector from the house towards the sun (Z up; negative z =
        below the horizon)."""
        turned = radians(15.0 * (hour - 12))
        height = radians(self.inclination_deg)
        # The path is a circle through the noon point and the sunset point
        # (on the horizon, 90 degrees clockwise from noon).
        noon = (cos(self.side) * cos(height), sin(self.side) * cos(height), sin(height))
        sunset = (sin(self.side), -cos(self.side), 0.0)
        # Rounded so that 6:00 and 18:00 are exactly on the horizon.
        return tuple(round(n * cos(turned) + s * sin(turned), 12) for n, s in zip(noon, sunset))

    @property
    def direction(self) -> Vec3:
        return self.direction_at(self.hour)

    @property
    def altitude_deg(self) -> float:
        """Height above the horizon now (negative at night)."""
        return degrees(asin(max(-1.0, min(1.0, self.direction[2]))))

    @property
    def sky_state(self) -> str:
        altitude = self.altitude_deg
        if altitude > 0:
            return "dia"
        return "crepúsculo" if altitude > TWILIGHT_DEG else "noite"
