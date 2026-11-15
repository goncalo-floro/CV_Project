"""Read DXF room walls, doors and windows (via ezdxf) into a room plan.

Drawing conventions (``LINE`` or ``LWPOLYLINE`` entities, no arcs):

* ``WALLS`` layer: the closed floor outline, i.e. the interior faces of the
  walls. An optional thickness (group code 39) gives the wall height;
  otherwise 2.70 m is used. It can be one closed polyline or loose lines.
* ``WINDOWS`` / ``DOORS`` layers: one segment per opening, drawn on top of
  the wall that holds it. The elevation is the sill height above the floor
  and the thickness (group code 39) is the opening height, so the opening
  looks right when the drawing is viewed in 3D in CAD. Segments drawn flat
  on the floor without a thickness use the defaults: doors 0.00-2.10 m,
  windows 0.90-2.10 m.

The wall thickness grows outwards from the outline. It is read from the
header variable ``$USERR1`` (AutoCAD's ``USERR1`` command, in drawing
units) and defaults to 0.20 m.

Everything is converted to metres using the drawing units (``$INSUNITS``).
"""

from math import isfinite
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Union

import ezdxf
from ezdxf import units as dxf_units
from ezdxf.entities import DXFGraphic
from ezdxf.math import Vec3

from .errors import RoomInputError
from .geometry import OpeningDraft, build_room_plan
from .models import (
    DEFAULT_DOOR_HEIGHT,
    DEFAULT_WALL_HEIGHT,
    DEFAULT_WALL_THICKNESS,
    DEFAULT_WINDOW_HEIGHT,
    DEFAULT_WINDOW_SILL,
    DOOR,
    WINDOW,
    Point,
    RoomPlan,
    Wall,
)


_DISTANCE_TOLERANCE = 1e-6
_WALL = "wall"
_THICKNESS_VARIABLE = "$USERR1"
_SUPPORTED_ENTITIES = ("LINE", "LWPOLYLINE")


class _Segment(NamedTuple):
    """A straight piece of an entity, already converted to metres."""

    start: Point
    end: Point
    elevation: float
    thickness: Optional[float]


def load_dxf(
    path: Union[str, Path],
    wall_layer: str = "WALLS",
    window_layer: str = "WINDOWS",
    door_layer: str = "DOORS",
    wall_thickness: Optional[float] = None,
) -> RoomPlan:
    """Load a closed wall outline plus its doors and windows, in metres.

    ``wall_thickness`` (metres) overrides the thickness stored in the file.
    """
    roles: Dict[str, str] = {}
    for role, layer, argument in (
        (_WALL, wall_layer, "wall_layer"),
        (WINDOW, window_layer, "window_layer"),
        (DOOR, door_layer, "door_layer"),
    ):
        key = layer.strip().casefold()
        if not key:
            raise ValueError("{} must not be empty".format(argument))
        if key in roles:
            raise ValueError("wall, window and door layers must be different")
        roles[key] = role

    try:
        document = ezdxf.readfile(Path(path))
    except ezdxf.DXFError as error:
        raise RoomInputError("Invalid DXF file: {}".format(error)) from error

    unit_scale = _unit_scale(document)

    # Problems with single entities are reported and the entity is skipped,
    # so the rest of the drawing still loads.
    warnings: List[str] = []
    walls: List[Wall] = []
    wall_heights: List[float] = []
    elevation: Optional[float] = None
    mixed_elevations = False
    opening_segments = []
    for entity in document.modelspace():
        layer = entity.dxf.get("layer", "0")
        role = roles.get(layer.strip().casefold())
        if role is None:
            continue

        try:
            segments = _entity_segments(entity, layer, unit_scale)
        except RoomInputError as problem:
            warnings.append(
                "{} The entity (handle {}) was ignored.".format(
                    problem, entity.dxf.get("handle", "?")
                )
            )
            continue

        for segment in segments:
            if role == _WALL:
                if elevation is None:
                    elevation = segment.elevation
                elif abs(segment.elevation - elevation) > _DISTANCE_TOLERANCE:
                    mixed_elevations = True
                walls.append(Wall(segment.start, segment.end))
                if segment.thickness is not None:
                    wall_heights.append(segment.thickness)
            else:
                opening_segments.append((role, segment))

    if not walls or elevation is None:
        raise RoomInputError(
            "No usable LINE or LWPOLYLINE entities were found on the {!r} "
            "layer.{}".format(wall_layer, _details(warnings))
        )
    if mixed_elevations:
        warnings.append(
            "The walls are drawn at different elevations; they were all "
            "placed on the floor at the elevation of the first wall "
            "({:.2f} m).".format(elevation)
        )

    wall_height = DEFAULT_WALL_HEIGHT
    if wall_heights:
        wall_height = max(wall_heights)
        if min(wall_heights) < wall_height - _DISTANCE_TOLERANCE:
            warnings.append(
                "The walls have different heights (from {:.2f} m to {:.2f} m); "
                "the tallest one was used for every wall.".format(
                    min(wall_heights), wall_height
                )
            )

    if wall_thickness is None:
        wall_thickness = _read_wall_thickness(document, unit_scale, warnings)

    openings = [
        _opening_draft(role, segment, elevation)
        for role, segment in opening_segments
    ]
    try:
        return build_room_plan(
            walls, openings, wall_height, wall_thickness, warnings
        )
    except RoomInputError as error:
        # Skipped entities are often the reason the outline does not close.
        raise RoomInputError(str(error) + _details(warnings)) from error


def _details(warnings: List[str]) -> str:
    if not warnings:
        return ""
    return " Also: " + " ".join(warnings)


def _unit_scale(document: "ezdxf.document.Drawing") -> float:
    """Factor converting drawing units to metres."""
    if "$INSUNITS" not in document.header:
        raise RoomInputError(
            "DXF $INSUNITS is missing; set the drawing units before importing."
        )
    try:
        return dxf_units.conversion_factor(int(document.header["$INSUNITS"]), dxf_units.M)
    except (TypeError, ValueError) as error:
        raise RoomInputError(
            "DXF $INSUNITS must specify a length unit (millimetres, "
            "centimetres, metres, inches, feet, ...), not 'unitless'."
        ) from error


def _entity_segments(
    entity: DXFGraphic, layer: str, unit_scale: float
) -> List[_Segment]:
    kind = entity.dxftype()
    if kind not in _SUPPORTED_ENTITIES:
        raise RoomInputError(
            "Unsupported DXF entity {!r} on the {!r} layer; only LINE and "
            "LWPOLYLINE entities are supported.".format(kind, layer)
        )

    extrusion = Vec3(entity.dxf.get("extrusion", (0, 0, 1))).normalize()
    if abs(abs(extrusion.z) - 1.0) > 1e-9:
        raise RoomInputError(
            "{} entities on the {!r} layer must be drawn in plan "
            "(the XY plane).".format(kind, layer)
        )
    # A thickness extrudes along the extrusion vector, which may point down.
    thickness = entity.dxf.get("thickness", 0.0) * extrusion.z * unit_scale
    if thickness < -_DISTANCE_TOLERANCE:
        raise RoomInputError(
            "{} thickness (group code 39) on the {!r} layer must not be "
            "negative.".format(kind, layer)
        )
    height = thickness if thickness > _DISTANCE_TOLERANCE else None

    if kind == "LINE":
        points = [Vec3(entity.dxf.start), Vec3(entity.dxf.end)]
        pairs = [(points[0], points[1])]
    else:
        if any(abs(bulge) > 1e-12 for *_, bulge in entity.get_points("xyb")):
            raise RoomInputError(
                "LWPOLYLINE arcs (bulges) on the {!r} layer are not "
                "supported; use straight segments.".format(layer)
            )
        points = list(entity.vertices_in_wcs())
        pairs = list(zip(points, points[1:]))
        if entity.closed and len(points) > 2:
            pairs.append((points[-1], points[0]))

    segments = []
    for start, end in pairs:
        if abs(start.z - end.z) > _DISTANCE_TOLERANCE / unit_scale:
            raise RoomInputError(
                "{} entities must lie in the XY plane.".format(kind)
            )
        start, end = start * unit_scale, end * unit_scale
        if not all(isfinite(value) for value in (*start, *end)):
            raise RoomInputError("DXF coordinates must be finite numbers.")
        # Polylines often repeat their first vertex to close themselves.
        if kind == "LWPOLYLINE" and start.isclose(end, abs_tol=_DISTANCE_TOLERANCE):
            continue
        segments.append(
            _Segment((start.x, start.y), (end.x, end.y), start.z, height)
        )
    return segments


def _read_wall_thickness(
    document: "ezdxf.document.Drawing", unit_scale: float, warnings: List[str]
) -> float:
    value = document.header.get(_THICKNESS_VARIABLE)
    if value is None:
        return DEFAULT_WALL_THICKNESS
    try:
        thickness = float(value) * unit_scale
    except (TypeError, ValueError):
        thickness = float("nan")
    if not isfinite(thickness) or thickness < 0:
        warnings.append(
            "DXF {} (wall thickness) is {!r}, which is not a valid thickness; "
            "{:.2f} m was used.".format(
                _THICKNESS_VARIABLE, value, DEFAULT_WALL_THICKNESS
            )
        )
        return DEFAULT_WALL_THICKNESS
    # AutoCAD stores 0.0 when USERR1 was never set.
    return thickness if thickness > _DISTANCE_TOLERANCE else DEFAULT_WALL_THICKNESS


def _opening_draft(
    kind: str, segment: _Segment, floor_elevation: float
) -> OpeningDraft:
    if kind == DOOR:
        default_sill, default_height = 0.0, DEFAULT_DOOR_HEIGHT
    else:
        default_sill, default_height = DEFAULT_WINDOW_SILL, DEFAULT_WINDOW_HEIGHT

    relative_elevation = segment.elevation - floor_elevation
    explicit = (
        segment.thickness is not None
        or abs(relative_elevation) > _DISTANCE_TOLERANCE
    )
    return OpeningDraft(
        kind=kind,
        start=segment.start,
        end=segment.end,
        sill=relative_elevation if explicit else default_sill,
        height=(
            segment.thickness if segment.thickness is not None else default_height
        ),
    )
