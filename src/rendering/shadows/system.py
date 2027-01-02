"""ShadowSystem: the one object the rest of the pipeline talks to.

It owns one shadow map per light, redraws only the maps that changed and
hands everything to a shader with :meth:`ShadowSystem.bind`.

Guide for this file: docs/sombras/05_etapa5.md.
"""

import struct
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional, Sequence

import moderngl

from .casters import ShadowCaster
from .point_shadow_map import DEFAULT_FACE_SIZE, PointShadowMap
from .lights import SunLight
from .shadow_map import DEFAULT_RESOLUTION, SpotShadowMap
from .sun_shadow_map import SunShadowMap

# GLSL arrays have a fixed size: these must match shaders/shadow_system.glsl.
MAX_SPOT_SHADOWS = 4
MAX_POINT_SHADOWS = 2
# Shadow maps use texture units 8..14 (the sun's is the last); the low ones stay free for the caller
# (G-buffer, material textures).
FIRST_TEXTURE_UNIT = 8


def shadow_key(light: Any) -> tuple:
    """Everything about a light that changes its shadow map.

    Flux and colour temperature are left out on purpose: dimming a lamp does
    not move its shadows. Values are copied into tuples, so changing a
    ``glm.vec3`` in place is noticed too."""
    if isinstance(light, SunLight):
        return ("SunLight", tuple(light.direction), tuple(light.center), light.radius)
    key = (type(light).__name__, tuple(light.position), light.range_m)
    if hasattr(light, "direction"):
        key += (tuple(light.direction), light.outer_angle_deg)
    return key


@dataclass
class _Slot:
    """One shadow map and what it was last drawn with."""

    shadow_map: Any
    light: Any = None
    key: Optional[tuple] = None


class ShadowSystem:
    """Shadow maps for all the lights of a room.

    Attributes:
        maps: ``maps[i]`` is the shadow map of ``lights[i]`` of the last
            :meth:`update`, or None if that light is over the limit.
        rendered_last_update: How many maps the last update had to redraw.
    """

    def __init__(
        self,
        ctx: moderngl.Context,
        resolution: int = DEFAULT_RESOLUTION,
        face_size: int = DEFAULT_FACE_SIZE,
    ) -> None:
        self.ctx = ctx
        self.resolution = resolution
        self.face_size = face_size
        self.maps: List[Any] = []
        self.rendered_last_update = 0
        self._spots: List[_Slot] = []
        self._points: List[_Slot] = []
        self._suns: List[_Slot] = []  # one, or none at night
        self._slot_of_light: List[int] = []
        # Bound to the unused sampler units, so every sampler has a valid map.
        self._empty = ctx.depth_texture((1, 1))
        self._empty.compare_func = "<="

    def update(
        self,
        lights: Sequence[Any],
        casters: Iterable[ShadowCaster],
        casters_version: Optional[int] = None,
        sun: Optional[SunLight] = None,
    ) -> int:
        """Bring the shadow maps up to date.

        Args:
            lights: ``SpotLight`` and ``PointLight`` objects, in any order.
            casters: Everything that blocks light.
            casters_version: A number that changes whenever the casters change
                (``GpuScene.version``). None means "unknown": redraw all.
            sun: The sun, kept apart from ``lights`` (it has no position and
                no entry in ``maps``). None at night.

        Returns:
            The number of maps that were redrawn.
        """
        lights = list(lights)
        casters = list(casters)
        spots = [light for light in lights if hasattr(light, "direction")]
        points = [light for light in lights if not hasattr(light, "direction")]

        previous_target = self.ctx.fbo
        self.rendered_last_update = self._update_slots(
            self._spots,
            spots[:MAX_SPOT_SHADOWS],
            lambda: SpotShadowMap(self.ctx, self.resolution),
            casters,
            casters_version,
        ) + self._update_slots(
            self._points,
            points[:MAX_POINT_SHADOWS],
            lambda: PointShadowMap(self.ctx, self.face_size),
            casters,
            casters_version,
        ) + self._update_slots(
            self._suns,
            [sun] if sun is not None else [],
            lambda: SunShadowMap(self.ctx),
            casters,
            casters_version,
        )
        # Give the caller its framebuffer back (unless there was none, as in
        # a headless context, or it has been released since).
        if previous_target is not None and not isinstance(
            previous_target.mglo, moderngl.InvalidObject
        ):
            previous_target.use()

        self.maps, self._slot_of_light = [], []
        next_spot, next_point = 0, 0
        for light in lights:
            if hasattr(light, "direction"):
                bank, slot = self._spots, next_spot
                next_spot += 1
            else:
                bank, slot = self._points, next_point
                next_point += 1
            if slot < len(bank):
                self._slot_of_light.append(slot)
                self.maps.append(bank[slot].shadow_map)
            else:
                self._slot_of_light.append(-1)  # over the limit: no shadow
                self.maps.append(None)
        return self.rendered_last_update

    def slot_of(self, light_index: int) -> int:
        """The number the shader needs for ``lights[light_index]``: its
        position among the spots (or among the points), or -1 for no shadow."""
        return self._slot_of_light[light_index]

    def invalidate(self) -> None:
        """Redraw every map on the next update (e.g. a setting changed)."""
        for slot in self._spots + self._points + self._suns:
            slot.key = None

    def bind(self, program: moderngl.Program, pcf_radius: int = 1) -> None:
        """Attach the maps and set the uniforms of shadow_system.glsl."""
        _set(program, "u_shadow_pcf_radius", pcf_radius)
        _set(program, "u_spot_shadow_count", len(self._spots))
        _set(program, "u_point_shadow_count", len(self._points))

        spot_units = self._bind_textures(self._spots, MAX_SPOT_SHADOWS, FIRST_TEXTURE_UNIT)
        point_units = self._bind_textures(
            self._points, MAX_POINT_SHADOWS, FIRST_TEXTURE_UNIT + MAX_SPOT_SHADOWS
        )
        _set_samplers(program, "u_spot_maps", spot_units)
        _set_samplers(program, "u_point_maps", point_units)

        spots = [slot.shadow_map for slot in self._spots]
        _write_array(program, "u_spot_vp", [m.light_view_projection.to_bytes() for m in spots])
        _write_array(program, "u_spot_pos", [s.light.position.to_bytes() for s in self._spots])
        _write_array(program, "u_spot_texel", [struct.pack("f", m.texel_size) for m in spots])

        points = [slot.shadow_map for slot in self._points]
        for index, shadow_map in enumerate(points):
            matrices = [m.to_bytes() for m in shadow_map.face_view_projections]
            _write_array(program, "u_point_face_vp{}".format(index), matrices)
        _write_array(program, "u_point_pos", [m.light_position.to_bytes() for m in points])
        _write_array(program, "u_point_far", [struct.pack("f", m.far) for m in points])
        _write_array(program, "u_point_texel", [struct.pack("f", m.texel_size) for m in points])

        _set(program, "u_sun_shadow_count", len(self._suns))
        sun_unit = FIRST_TEXTURE_UNIT + MAX_SPOT_SHADOWS + MAX_POINT_SHADOWS
        _set_samplers(program, "u_sun_map", self._bind_textures(self._suns, 1, sun_unit))
        suns = [slot.shadow_map for slot in self._suns]
        _write_array(program, "u_sun_vp", [m.light_view_projection.to_bytes() for m in suns])
        _write_array(program, "u_sun_texel", [struct.pack("f", m.texel_size) for m in suns])

    def release(self) -> None:
        """Free every GPU object."""
        for slot in self._spots + self._points + self._suns:
            slot.shadow_map.release()
        self._spots.clear()
        self._points.clear()
        self._suns.clear()
        self.maps, self._slot_of_light = [], []
        self._empty.release()

    def _update_slots(
        self,
        bank: List[_Slot],
        lights: Sequence[Any],
        new_map: Callable[[], Any],
        casters: List[ShadowCaster],
        casters_version: Optional[int],
    ) -> int:
        """One slot per light; redraw those whose light or casters changed."""
        while len(bank) > len(lights):
            bank.pop().shadow_map.release()
        while len(bank) < len(lights):
            bank.append(_Slot(new_map()))

        rendered = 0
        for slot, light in zip(bank, lights):
            key = None
            if casters_version is not None:
                key = (shadow_key(light), casters_version)
            if key is None or key != slot.key:
                slot.shadow_map.render(light, _casters_for(light, casters))
                slot.key = key
                rendered += 1
            slot.light = light
        return rendered

    def _bind_textures(self, bank: List[_Slot], count: int, first_unit: int) -> List[int]:
        """Put each map (or the empty one) on its texture unit."""
        units = list(range(first_unit, first_unit + count))
        for index, unit in enumerate(units):
            if index < len(bank):
                bank[index].shadow_map.depth_texture.use(location=unit)
            else:
                self._empty.use(location=unit)
        return units


def _casters_for(light: Any, casters: List[ShadowCaster]) -> List[ShadowCaster]:
    """``casters`` without the lamp the light is in."""
    source = getattr(light, "source", None)
    if source is None:
        return casters
    return [caster for caster in casters if getattr(caster, "source", None) is not source]


# The GLSL compiler deletes uniforms the shader does not use, so every setter
# first checks that the uniform exists.

def _set(program: moderngl.Program, name: str, value: int) -> None:
    uniform = program.get(name, None)
    if uniform is not None:
        uniform.value = value


def _set_samplers(program: moderngl.Program, name: str, units: List[int]) -> None:
    uniform = program.get(name, None)
    if uniform is not None:
        length = uniform.array_length
        uniform.value = units[:length] if length > 1 else units[0]


def _write_array(program: moderngl.Program, name: str, items: List[bytes]) -> None:
    """Write the first entries of a uniform array; the rest become zero."""
    uniform = program.get(name, None)
    if uniform is None or not items:
        return
    length = uniform.array_length
    data = b"".join(items[:length])
    uniform.write(data.ljust(len(items[0]) * length, b"\0"))
