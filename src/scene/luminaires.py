"""Luminaires: lights the user places in the room, separate from furniture.

A light is a point with photometric data: luminous flux in lumens, colour
temperature in Kelvin and, for spots, the cone angles. Its 3D model
(``scene.luminaire_models``) is only looked at and never blocks light.
It can be placed in three ways (its *mount*):

* ``ceiling``: just under the ceiling, wherever the furniture is;
* ``floor``: a point at some height above the floor (a floor lamp), with a
  small foot on the floor that furniture and the person cannot cover;
* ``furniture``: attached to a piece of furniture (its *host*): a table
  lamp on a table. Its position is kept in the host's own frame, so it
  follows the piece when it is moved or rotated, and goes away with it.

Placement rules (:func:`can_place_light`): every light must be inside the
room and away from the walls; a floor light's foot also keeps clear of
doors, furniture, the person and other feet; an attached light must stand
over its host. :func:`drop_light` decides the mount from where the light
is dropped (a non-ceiling light dropped on a piece is attached to it).

The light is not part of the furniture model on purpose: any light can be
put on any piece. Later, a lamp model from the catalogue will simply
create a light attached to itself at its bulb (a "socket").

The cards of the sidebar (:class:`LightPreset`) are listed in
``models/luminaires.json``.

World convention: metres, Z up, floor at z = 0.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import atan2, cos, log, sin
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np

from .catalog import MODELS_DIR, CatalogError
from .furniture import (
    PlacedFurniture,
    _door_swing_areas,
    _point_box_distance,
    _point_polygon_distance,
    _point_segment_distance,
    point_in_polygon,
)
from .luminaire_models import head_bounds

if TYPE_CHECKING:
    from .furniture import FurnitureLayout


LUMINAIRES_PATH = MODELS_DIR / "luminaires.json"

SPOT = "spot"  # a cone pointing down
POINT = "point"  # light in every direction
CEILING = "ceiling"
FLOOR = "floor"
FURNITURE = "furniture"  # attached to a piece of furniture (its host)

CEILING_GAP = 0.02  # metres between the ceiling and a ceiling light
FOOT_RADIUS = 0.15  # metres: the floor a floor lamp takes up
MARKER_HALF = 0.08  # half the size of the box used to pick a light

# (minimum, maximum, step) of what the user can change with the +/- buttons.
FLUX_LIMITS = (50.0, 5000.0, 100.0)  # lumens
KELVIN_LIMITS = (2200.0, 6500.0, 250.0)  # warm white .. cool daylight
FLOOR_HEIGHT_LIMITS = (0.3, 2.4, 0.1)  # metres above the floor
FURNITURE_HEIGHT_LIMITS = (0.1, 1.0, 0.1)  # metres above the host's top
DEFAULT_FURNITURE_HEIGHT = 0.4

FLUX, KELVIN, HEIGHT = "flux", "kelvin", "height"  # names for PlacedLight.adjust


@dataclass(frozen=True)
class LightPreset:
    """One card of the sidebar: a kind of light with its default values.

    Attributes:
        id: Unique identifier.
        name: Name shown in the sidebar (Portuguese).
        kind: :data:`SPOT` or :data:`POINT`.
        mount: :data:`CEILING` or :data:`FLOOR` (a floor light dropped on a
            piece of furniture is attached to it instead).
        flux_lm: Luminous flux, lumens.
        kelvin: Colour temperature.
        inner_angle_deg, outer_angle_deg: Spot cone half-angles (fully lit
            core, edge of the light).
        height_m: Height above the floor of a floor light.
        furniture_height_m: Height above a host's top when attached.
        model: 3D model file, relative to ``models/`` (None = no model).
        radius_m: Radius of a ceiling light's model, kept clear of walls
            and of other ceiling lights.
    """

    id: str
    name: str
    kind: str
    mount: str
    flux_lm: float
    kelvin: float
    inner_angle_deg: float = 25.0
    outer_angle_deg: float = 40.0
    height_m: float = 1.5
    furniture_height_m: float = DEFAULT_FURNITURE_HEIGHT
    model: Optional[str] = None
    radius_m: float = MARKER_HALF

    def __post_init__(self) -> None:
        if self.kind not in (SPOT, POINT):
            raise ValueError("tipo '{}' desconhecido (spot ou point)".format(self.kind))
        if self.mount not in (CEILING, FLOOR):
            raise ValueError("montagem '{}' desconhecida (ceiling ou floor)".format(self.mount))
        if not FLUX_LIMITS[0] <= self.flux_lm <= FLUX_LIMITS[1]:
            raise ValueError("fluxo fora de {:.0f}..{:.0f} lm".format(*FLUX_LIMITS[:2]))
        if not KELVIN_LIMITS[0] <= self.kelvin <= KELVIN_LIMITS[1]:
            raise ValueError("temperatura fora de {:.0f}..{:.0f} K".format(*KELVIN_LIMITS[:2]))
        if self.kind == SPOT and not 0 < self.inner_angle_deg <= self.outer_angle_deg < 90:
            raise ValueError("ângulos do spot inválidos (0 < interior <= exterior < 90)")
        if not FLOOR_HEIGHT_LIMITS[0] <= self.height_m <= FLOOR_HEIGHT_LIMITS[1]:
            raise ValueError("altura fora de {}..{} m".format(*FLOOR_HEIGHT_LIMITS[:2]))


@dataclass(eq=False)
class PlacedLight:
    """One light in the room.

    ``x``, ``y`` and ``height_m`` mean different things per mount, so use
    :attr:`position` for the light's place in the world:

    * ceiling / floor: ``x``, ``y`` on the floor, ``height_m`` above it;
    * furniture: ``x``, ``y`` in the host's frame (its centre, unrotated),
      ``height_m`` above the host's top.

    Build it with :meth:`on_ceiling`, :meth:`on_floor` or :meth:`on_furniture`.
    """

    preset: LightPreset
    mount: str
    x: float
    y: float
    height_m: float
    flux_lm: float
    kelvin: float
    host: Optional["PlacedFurniture"] = field(default=None, repr=False)
    # Turn of the lamp around the light, chosen by the user (radians, in the
    # host's frame when there is one); None = automatic (see model_rotation).
    rotation: Optional[float] = None
    on: bool = True  # the light switch

    # --- Construction ------------------------------------------------------

    @classmethod
    def on_ceiling(
        cls, preset: LightPreset, x: float, y: float, ceiling_height: float
    ) -> "PlacedLight":
        """Under the ceiling (``ceiling_height`` = the room's wall height)."""
        return cls(
            preset, CEILING, x, y, ceiling_height - CEILING_GAP, preset.flux_lm, preset.kelvin
        )

    @classmethod
    def on_floor(cls, preset: LightPreset, x: float, y: float) -> "PlacedLight":
        """Standing on the floor, ``preset.height_m`` high."""
        return cls(preset, FLOOR, x, y, preset.height_m, preset.flux_lm, preset.kelvin)

    @classmethod
    def on_furniture(
        cls, preset: LightPreset, host: "PlacedFurniture", x: float, y: float
    ) -> "PlacedLight":
        """Attached to ``host`` above the world point ``(x, y)``."""
        local_x, local_y = _to_local(host, x, y)
        return cls(
            preset,
            FURNITURE,
            local_x,
            local_y,
            preset.furniture_height_m,
            preset.flux_lm,
            preset.kelvin,
            host,
        )

    # --- Where it is -------------------------------------------------------

    @property
    def kind(self) -> str:
        return self.preset.kind

    @property
    def inner_angle_deg(self) -> float:
        return self.preset.inner_angle_deg

    @property
    def outer_angle_deg(self) -> float:
        return self.preset.outer_angle_deg

    @property
    def position(self) -> Tuple[float, float, float]:
        """Where the light is in the world, in metres.

        Attached lights: rotate the local point with the host and move it
        to the host's place (the same transform as the host's vertices,
        ``PlacedFurniture.world_vertices``), on top of the host."""
        if self.host is None:
            return (self.x, self.y, self.height_m)
        host = self.host
        c, s = cos(host.rotation), sin(host.rotation)
        return (
            host.x + c * self.x - s * self.y,
            host.y + s * self.x + c * self.y,
            host.model.size[2] + self.height_m,
        )

    @property
    def can_turn(self) -> bool:
        """Ceiling lights are round: turning them changes nothing."""
        return self.mount != CEILING

    @property
    def model_rotation(self) -> float:
        """World angle of the 3D model. Its stand is on the -X side, so by
        default a lamp on furniture stands towards the host's centre and
        its light can reach the very edge. The light itself does not move."""
        if self.host is None:
            return self.rotation or 0.0
        local = self.rotation
        if local is None:
            local = atan2(self.y, self.x)
        return self.host.rotation + local

    def turn(self, angle: float) -> bool:
        """Turn the lamp around its light; returns whether it can turn."""
        if not self.can_turn:
            return False
        host_rotation = self.host.rotation if self.host is not None else 0.0
        self.rotation = self.model_rotation - host_rotation + angle
        return True

    @property
    def floor_point(self) -> Tuple[float, float, float]:
        """What the light stands on: the floor under it, or the host's top."""
        x, y, _ = self.position
        base = self.host.model.size[2] if self.host is not None else 0.0
        return (x, y, base)

    def foot(self) -> Optional[Tuple[float, float, float]]:
        """The floor a floor light takes up, ``(x, y, radius)``; ``None``
        for the other mounts (they take no floor)."""
        if self.mount != FLOOR:
            return None
        return (self.x, self.y, FOOT_RADIUS)

    def box_corners(self) -> List[Tuple[float, float, float]]:
        """A small box around the light (bottom 4 corners, then top 4), the
        same shape ``PlacedFurniture.box_corners`` gives, so the editor
        picks and highlights lights like furniture. It grows to hold the
        lamp shade of the light's 3D model."""
        low = np.subtract(self.position, MARKER_HALF)
        high = np.add(self.position, MARKER_HALF)
        bounds = head_bounds(self)
        if bounds is not None:
            low, high = np.minimum(low, bounds[0]), np.maximum(high, bounds[1])
        (x0, y0, z0), (x1, y1, z1) = low.tolist(), high.tolist()
        ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        return [(px, py, z0) for px, py in ring] + [(px, py, z1) for px, py in ring]

    # --- Editing -----------------------------------------------------------

    def adjust(self, what: str, steps: int) -> bool:
        """Change :data:`FLUX`, :data:`KELVIN` or :data:`HEIGHT` by ``steps``
        steps, within the limits. Ceiling lights have no height to change.
        Returns whether the value changed."""
        if what == FLUX:
            limits, attribute = FLUX_LIMITS, "flux_lm"
        elif what == KELVIN:
            limits, attribute = KELVIN_LIMITS, "kelvin"
        elif what == HEIGHT and self.mount == FLOOR:
            limits, attribute = FLOOR_HEIGHT_LIMITS, "height_m"
        elif what == HEIGHT and self.mount == FURNITURE:
            limits, attribute = FURNITURE_HEIGHT_LIMITS, "height_m"
        else:
            return False
        low, high, step = limits
        old = getattr(self, attribute)
        new = round(min(max(old + steps * step, low), high), 6)
        setattr(self, attribute, new)
        return new != old


    def toggle(self) -> None:
        """The light switch: on <-> off (flux and colour are kept)."""
        self.on = not self.on

    def take_place(self, other: "PlacedLight") -> None:
        """Move to where ``other`` is (mount, position, height, host),
        keeping this light's flux and colour. Used to drop a moved light."""
        self.mount, self.x, self.y = other.mount, other.x, other.y
        self.height_m, self.host = other.height_m, other.host
        self.rotation = other.rotation


# --- Placement ---------------------------------------------------------------


def host_at(layout: "FurnitureLayout", x: float, y: float) -> Optional[PlacedFurniture]:
    """The piece of furniture whose footprint covers the floor point ``(x, y)``."""
    point = np.array((x, y))
    return next(
        (item for item in reversed(layout.items) if point_in_polygon(point, item.footprint())),
        None,
    )


def drop_light(
    layout: "FurnitureLayout",
    preset: LightPreset,
    x: float,
    y: float,
    like: Optional[PlacedLight] = None,
) -> PlacedLight:
    """The light ``preset`` would become if dropped at ``(x, y)``.

    Ceiling presets hang from the ceiling whatever is below. The others
    are attached to the piece under the point, or stand on the floor.
    ``like``: a light being moved; its flux and colour are kept, and its
    height and turn too when the mount does not change.
    """
    if preset.mount == CEILING:
        light = PlacedLight.on_ceiling(preset, x, y, layout.room.wall_height)
    else:
        host = host_at(layout, x, y)
        if host is not None:
            light = PlacedLight.on_furniture(preset, host, x, y)
        else:
            light = PlacedLight.on_floor(preset, x, y)
    if like is not None:
        light.flux_lm, light.kelvin, light.on = like.flux_lm, like.kelvin, like.on
        if like.mount == light.mount and like.mount != CEILING:
            light.height_m = like.height_m
            light.rotation = like.rotation
    return light


def can_place_light(
    layout: "FurnitureLayout", light: PlacedLight, ignore: Optional[PlacedLight] = None
) -> bool:
    """Whether ``light`` may stay where it is.

    ``ignore`` is the light being moved, left out of the tests (it must
    not collide with its own old place).
    """
    x, y, z = light.position
    point = np.array((x, y))
    room = layout.room
    others = [other for other in layout.lights if other is not ignore]

    # Two markers must not overlap, whatever their mounts.
    for other in others:
        if np.linalg.norm(np.subtract(other.position, (x, y, z))) < 2 * MARKER_HALF:
            return False
        if light.mount == other.mount == CEILING and (
            np.hypot(other.x - x, other.y - y) < light.preset.radius_m + other.preset.radius_m
        ):
            return False  # their models would overlap

    if light.mount == FURNITURE:
        host = light.host
        return host is not None and point_in_polygon(point, host.footprint())

    clearance = FOOT_RADIUS if light.mount == FLOOR else max(MARKER_HALF, light.preset.radius_m)
    outline = np.asarray(room.vertices, dtype=np.float64)
    if not point_in_polygon(point, outline):
        return False
    for a, b in zip(outline, np.roll(outline, -1, axis=0)):
        if _point_segment_distance(point, a, b) < clearance:
            return False
    for wall in room.interior_walls:  # a partition reaches the ceiling
        if _point_polygon_distance(point, wall.footprint()) < clearance:
            return False
    if light.mount == CEILING:
        return True

    # Floor light: its foot keeps clear of doors, furniture, the person and
    # the other feet.
    if any(_point_polygon_distance(point, area) < clearance for area in _door_swing_areas(room)):
        return False
    if any(_point_box_distance(point, item) < clearance for item in layout.items):
        return False
    player = layout.player
    if np.hypot(player.x - x, player.y - y) < player.radius + clearance:
        return False
    for other in others:
        foot = other.foot()
        if foot is not None and np.hypot(foot[0] - x, foot[1] - y) < foot[2] + clearance:
            return False
    return True


def _to_local(host: "PlacedFurniture", x: float, y: float) -> Tuple[float, float]:
    """World floor point -> the host's frame (undo its move, then its rotation)."""
    dx, dy = x - host.x, y - host.y
    c, s = cos(host.rotation), sin(host.rotation)
    return (c * dx + s * dy, -s * dx + c * dy)


def load_light_presets(path: Path = LUMINAIRES_PATH) -> Tuple[List[LightPreset], List[str]]:
    """Read the sidebar's light cards.

    An invalid entry is skipped and explained in the returned warnings.

    Raises:
        CatalogError: If the file itself is missing or not valid JSON.
    """
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))["items"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise CatalogError(
            "Não foi possível ler as luminárias {}: {}".format(path.name, error)
        ) from error

    presets: List[LightPreset] = []
    warnings: List[str] = []
    for entry in entries:
        name = entry.get("name") or entry.get("id") or "?"
        try:
            presets.append(
                LightPreset(
                    id=str(entry.get("id", name)),
                    name=str(name),
                    **{
                        key: entry[key]
                        for key in (
                            "kind",
                            "mount",
                            "flux_lm",
                            "kelvin",
                            "inner_angle_deg",
                            "outer_angle_deg",
                            "height_m",
                            "furniture_height_m",
                            "model",
                            "radius_m",
                        )
                        if key in entry
                    },
                )
            )
        except (TypeError, ValueError) as error:
            warnings.append("Luminária '{}' ignorada: {}".format(name, error))
    return presets, warnings


def light_color(kelvin: float) -> Tuple[float, float, float]:
    """Approximate linear RGB of a colour temperature, brightest channel = 1.

    Curve fit of black-body colours (T. Helland), good from 1000 to 40000 K;
    enough for the editor's markers and the provisional image."""
    t = min(max(kelvin, 1000.0), 40000.0) / 100.0
    if t <= 66:
        r = 255.0
        g = 99.4708025861 * log(t) - 161.1195681661
        b = 0.0 if t <= 19 else 138.5177312231 * log(t - 10) - 305.0447927307
    else:
        r = 329.698727446 * (t - 60) ** -0.1332047592
        g = 288.1221695283 * (t - 60) ** -0.0755148492
        b = 255.0
    srgb = [min(max(c, 0.0), 255.0) / 255.0 for c in (r, g, b)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    peak = max(linear) or 1.0
    return (linear[0] / peak, linear[1] / peak, linear[2] / peak)
