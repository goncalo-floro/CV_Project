"""The room's luminaires as the lights the renderer uses.

``scene.luminaires`` describes what the user placed (a light on the
ceiling, on the floor or on a piece of furniture, with lumens and Kelvin);
it knows nothing about rendering. This module turns each of them into the
shadow module's ``SpotLight`` / ``PointLight``, which is what
``Frame.lights`` carries to the passes (shadow maps, provisional image,
later the PBR and the lux map).

Kept on the rendering side so that the scene does not depend on the
renderer.
"""

from math import sqrt
from typing import Any, List, Optional, Sequence, Union

import glm

from .shadows import MAX_POINT_SHADOWS, MAX_SPOT_SHADOWS, PointLight, SpotLight

DOWN = glm.vec3(0.0, 0.0, -1.0)  # where every spot points, for now
LIGHT_RANGE_M = 12.0  # without a room
RANGE_MARGIN_M = 0.5
# A ceiling light shines from the middle of its diffuser, 6 cm below the
# ceiling, not from where it is fixed: from there it also reaches the ceiling
# (and the ceiling stays beyond the shadow cameras' near plane).
DOME_DROP_M = 0.04


def light_range(room: Optional[Any]) -> float:
    """The room's diagonal: past its range, light goes through walls."""
    if room is None:
        return LIGHT_RANGE_M
    min_x, min_y, max_x, max_y = room.bounds
    return sqrt((max_x - min_x) ** 2 + (max_y - min_y) ** 2 + room.wall_height**2) + RANGE_MARGIN_M


def shadow_light(light: Any, range_m: float = LIGHT_RANGE_M) -> Union[SpotLight, PointLight]:
    """One ``scene.luminaires.PlacedLight`` as a renderer light."""
    position = glm.vec3(*light.position)
    if light.kind == "spot":
        return SpotLight(
            position=position,
            direction=DOWN,
            inner_angle_deg=light.inner_angle_deg,
            outer_angle_deg=light.outer_angle_deg,
            flux_lm=light.flux_lm,
            kelvin=light.kelvin,
            range_m=range_m,
            source=light,
        )
    dome = light.mount == "ceiling"
    if dome:
        position.z -= DOME_DROP_M
    return PointLight(
        position=position,
        flux_lm=light.flux_lm,
        kelvin=light.kelvin,
        range_m=range_m,
        dome=dome,
        source=light,
    )


def shadow_lights(
    lights: Sequence[Any], room: Optional[Any] = None
) -> List[Union[SpotLight, PointLight]]:
    """The placed lights that are switched on, in the same order."""
    range_m = light_range(room)
    return [shadow_light(light, range_m) for light in lights if light.on]


def has_shadow(lights: Sequence[Any], light: Any) -> bool:
    """Whether ``light`` gets a shadow map: ``ShadowSystem`` gives one to the
    first ``MAX_SPOT_SHADOWS`` spots and the first ``MAX_POINT_SHADOWS``
    point lights, in the order of ``lights``; the others light the room
    without shadows. Lights that are off do not count."""
    same_kind = [other for other in lights if other.on and other.kind == light.kind]
    if light not in same_kind:
        return False
    limit = MAX_SPOT_SHADOWS if light.kind == "spot" else MAX_POINT_SHADOWS
    return same_kind.index(light) < limit
