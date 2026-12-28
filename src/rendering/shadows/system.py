"""ShadowSystem: the one object the rest of the pipeline talks to.

It owns one shadow map per light (tiles of two atlases), redraws only the maps that changed and
hands everything to a shader with :meth:`ShadowSystem.bind`.

Guide for this file: docs/sombras/05_etapa5.md.
"""

import struct
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional, Sequence

import moderngl

from .atlas import ShadowAtlas
from .caster_drawer import CasterDrawer
from .casters import ShadowCaster
from .point_shadow_map import DEFAULT_FACE_SIZE, PointShadowMap, point_drawer
from .lights import SunLight, point_face_half_tan
from .shadow_map import DEFAULT_RESOLUTION, SpotShadowMap, spot_drawer
from .sun_shadow_map import SunShadowMap

# GLSL arrays have a fixed size: these must match shaders/shadow_system.glsl.
MAX_SPOT_SHADOWS = 16
MAX_POINT_SHADOWS = 16
# Shadow maps use texture units 8..10 (spots, points, sun); the others stay free for the caller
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


@dataclass(eq=False)
class _Slot:
    """One shadow map and what it was last drawn with."""

    shadow_map: Any
    key: Optional[tuple] = None  # shadow_key of the light; None: nothing yet
    version: Optional[int] = None  # of the casters
    drawn: int = 0  # number of the update that drew it

    def draw(self, light: Any, casters: List[ShadowCaster], version: Optional[int], now: int) -> None:
        self.shadow_map.render(light, casters)
        self.key, self.version, self.drawn = shadow_key(light), version, now


class _Bank:
    """The shadow maps of one kind of light, all in one :class:`ShadowAtlas`.

    A light keeps its slot while it stays where it is, so switching another
    one on or off does not redraw every map.
    """

    def __init__(self, limit: int, atlas: ShadowAtlas, drawer: CasterDrawer, new_map: Callable) -> None:
        self.limit = limit
        self.atlas = atlas
        self.drawer = drawer
        self.slots: List[_Slot] = []
        self._new_map = new_map  # (tile, drawer) -> shadow map

    def assign(self, lights: Sequence[Any]) -> List[int]:
        """The slot of each light, or -1 for those over the limit."""
        lights = lights[: self.limit]
        if self.atlas.ensure(len(lights)):  # a new, empty texture
            self.slots = []
        while len(self.slots) < len(lights):
            tile = self.atlas.tile(len(self.slots))
            self.slots.append(_Slot(self._new_map(tile, self.drawer)))

        free = dict(enumerate(self.slots))
        found: List[Optional[int]] = []
        for light in lights:
            key = shadow_key(light)
            index = next((i for i, slot in free.items() if slot.key == key), None)
            free.pop(index, None)
            found.append(index)
        # The others take the slots that are left, unused or oldest first.
        left = iter(sorted(free, key=lambda i: free[i].drawn))
        return [next(left) if index is None else index for index in found]

    def release(self) -> None:
        self.slots = []
        self.atlas.release()
        self.drawer.release()
        self.drawer.program.release()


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
        self._spots = _Bank(
            MAX_SPOT_SHADOWS,
            ShadowAtlas(ctx, (resolution, resolution)),
            spot_drawer(ctx),
            lambda tile, drawer: SpotShadowMap(ctx, resolution, tile, drawer),
        )
        self._points = _Bank(
            MAX_POINT_SHADOWS,
            ShadowAtlas(ctx, (3 * face_size, 2 * face_size)),
            point_drawer(ctx),
            lambda tile, drawer: PointShadowMap(ctx, face_size, tile, drawer),
        )
        self._sun: Optional[_Slot] = None  # made on the first day
        self._sun_up = False
        self._slot_of_light: List[int] = []
        self._updates = 0
        # Bound to the unused sampler units, so every sampler has a valid map.
        self._empty = ctx.depth_texture((1, 1))
        self._empty.compare_func = "<="

    def update(
        self,
        lights: Sequence[Any],
        casters: Iterable[ShadowCaster],
        casters_version: Optional[int] = None,
        sun: Optional[SunLight] = None,
        max_redraws: Optional[int] = None,
    ) -> int:
        """Bring the shadow maps up to date.

        Args:
            lights: ``SpotLight`` and ``PointLight`` objects, in any order.
            casters: Everything that blocks light.
            casters_version: A number that changes whenever the casters change
                (``GpuScene.version``). None means "unknown": redraw all.
            sun: The sun, kept apart from ``lights`` (it has no position and
                no entry in ``maps``). None at night.
            max_redraws: When only the casters changed, redraw at most this
                many lamps' maps, the oldest first; the others wait for the
                next updates (a door that moves must not stop the image).
                A light that is new or has moved is never left waiting.

        Returns:
            The number of maps that were redrawn.
        """
        lights = list(lights)
        casters = list(casters)
        previous_target = self.ctx.fbo
        self._updates += 1

        # The slot of every light; same order as ``lights``.
        self._slot_of_light = [-1] * len(lights)
        self.maps = [None] * len(lights)
        now, later = [], []  # (slot, light) to draw
        for bank, is_spot in ((self._spots, True), (self._points, False)):
            mine = [i for i, light in enumerate(lights) if hasattr(light, "direction") == is_spot]
            for i, index in zip(mine, bank.assign([lights[i] for i in mine])):
                slot = bank.slots[index]
                self._slot_of_light[i], self.maps[i] = index, slot.shadow_map
                if slot.key != shadow_key(lights[i]):
                    now.append((slot, lights[i]))
                elif casters_version is None or slot.version != casters_version:
                    later.append((slot, lights[i]))
        if max_redraws is not None:
            later.sort(key=lambda job: job[0].drawn)
            later = later[: max(0, max_redraws - len(now))]
        self._sun_up = sun is not None
        if sun is not None:
            if self._sun is None:
                self._sun = _Slot(SunShadowMap(self.ctx))
            if (
                casters_version is None
                or self._sun.version != casters_version
                or self._sun.key != shadow_key(sun)
            ):
                now.append((self._sun, sun))
        for slot, light in now + later:
            slot.draw(light, casters, casters_version, self._updates)
        self.rendered_last_update = len(now) + len(later)

        # Give the caller its framebuffer back (unless there was none, as in
        # a headless context, or it has been released since).
        if previous_target is not None and not isinstance(
            previous_target.mglo, moderngl.InvalidObject
        ):
            previous_target.use()
        return self.rendered_last_update

    def slot_of(self, light_index: int) -> int:
        """The number the shader needs for ``lights[light_index]``: its
        position among the spots (or among the points), or -1 for no shadow."""
        return self._slot_of_light[light_index]

    def invalidate(self) -> None:
        """Redraw every map on the next update (e.g. another room)."""
        for bank in (self._spots, self._points):
            for slot in bank.slots:
                slot.key = None
            bank.drawer.release()  # the VertexArrays of the old casters
        if self._sun is not None:
            self._sun.key = None
            self._sun.shadow_map.drawer.release()

    def bind(self, program: moderngl.Program, pcf_radius: int = 1) -> None:
        """Attach the maps and set the uniforms of shadow_system.glsl."""
        _set(program, "u_shadow_pcf_radius", pcf_radius)
        # A slot that no light uses may have never been drawn.
        spots = [slot.shadow_map for slot in self._spots.slots]
        points = [slot.shadow_map for slot in self._points.slots]
        suns = [self._sun.shadow_map] if self._sun_up else []
        for offset, (name, texture) in enumerate(
            (
                ("u_spot_maps", self._spots.atlas.texture),
                ("u_point_maps", self._points.atlas.texture),
                ("u_sun_map", suns[0].depth_texture if suns else None),
            )
        ):
            unit = FIRST_TEXTURE_UNIT + offset
            (self._empty if texture is None else texture).use(location=unit)
            _set(program, name, unit)

        _set(program, "u_spot_shadow_count", len(spots))
        _set(program, "u_spot_map_size", self.resolution)
        _write_array(program, "u_spot_vp", [m.light_view_projection.to_bytes() for m in spots])
        _write_array(program, "u_spot_pos", [m.light_position.to_bytes() for m in spots])
        _write_array(program, "u_spot_texel", [struct.pack("f", m.texel_size) for m in spots])

        _set(program, "u_point_shadow_count", len(points))
        _set(program, "u_point_face_size", self.face_size)
        _set(program, "u_point_half_tan", point_face_half_tan(self.face_size))
        _write_array(program, "u_point_pos", [m.light_position.to_bytes() for m in points])
        _write_array(program, "u_point_far", [struct.pack("f", m.far) for m in points])
        _write_array(program, "u_point_texel", [struct.pack("f", m.texel_size) for m in points])

        _set(program, "u_sun_shadow_count", len(suns))
        _write_array(program, "u_sun_vp", [m.light_view_projection.to_bytes() for m in suns])
        _write_array(program, "u_sun_texel", [struct.pack("f", m.texel_size) for m in suns])

    def release(self) -> None:
        """Free every GPU object."""
        self._spots.release()
        self._points.release()
        if self._sun is not None:
            self._sun.shadow_map.release()
            self._sun = None
        self._sun_up = False
        self.maps, self._slot_of_light = [], []
        self._empty.release()


# The GLSL compiler deletes uniforms the shader does not use, so every setter
# first checks that the uniform exists.

def _set(program: moderngl.Program, name: str, value: float) -> None:
    uniform = program.get(name, None)
    if uniform is not None:
        uniform.value = value


def _write_array(program: moderngl.Program, name: str, items: List[bytes]) -> None:
    """Write the first entries of a uniform array; the rest become zero."""
    uniform = program.get(name, None)
    if uniform is None or not items:
        return
    length = uniform.array_length
    data = b"".join(items[:length])
    uniform.write(data.ljust(len(items[0]) * length, b"\0"))
