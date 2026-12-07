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

from typing import Any, List, Sequence, Union

import glm

from .shadows import MAX_POINT_SHADOWS, MAX_SPOT_SHADOWS, PointLight, SpotLight

DOWN = glm.vec3(0.0, 0.0, -1.0)  # where every spot points, for now
LIGHT_RANGE_M = 12.0  # how far a light's shadow camera sees


def shadow_light(light: Any) -> Union[SpotLight, PointLight]:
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
            range_m=LIGHT_RANGE_M,
        )
    return PointLight(
        position=position, flux_lm=light.flux_lm, kelvin=light.kelvin, range_m=LIGHT_RANGE_M
    )


def shadow_lights(lights: Sequence[Any]) -> List[Union[SpotLight, PointLight]]:
    """Every placed light, in the same order (so ``maps[i]`` is light ``i``)."""
    return [shadow_light(light) for light in lights]


def has_shadow(lights: Sequence[Any], light: Any) -> bool:
    """Whether ``light`` gets a shadow map: ``ShadowSystem`` gives one to the
    first ``MAX_SPOT_SHADOWS`` spots and the first ``MAX_POINT_SHADOWS``
    point lights, in the order of ``lights``; the others light the room
    without shadows."""
    same_kind = [other for other in lights if other.kind == light.kind]
    if light not in same_kind:
        return False
    limit = MAX_SPOT_SHADOWS if light.kind == "spot" else MAX_POINT_SHADOWS
    return same_kind.index(light) < limit
