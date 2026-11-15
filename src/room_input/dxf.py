"""Read DXF room walls, doors and windows and assemble a room plan.

Drawing conventions (all entities are ``LINE``):

* ``WALLS`` layer: the closed floor outline. An optional thickness
  (group code 39) gives the wall height; otherwise 2.70 m is used.
* ``WINDOWS`` / ``DOORS`` layers: one line per opening, drawn on top of the
  wall that holds it. The line elevation (group code 30) is the sill height
  above the floor and its thickness (group code 39) is the opening height,
  so the opening looks right when the drawing is viewed in 3D in CAD.
  Lines drawn flat on the floor without a thickness use the defaults:
  doors 0.00-2.10 m, windows 0.90-2.10 m.

The ``WALLS`` lines are the interior faces of the walls; the wall
thickness grows outwards. It is read from the header variable ``$USERR1``
(AutoCAD's ``USERR1`` command, in drawing units) and defaults to 0.20 m.
"""

from math import isfinite
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Union

from .dxf_format import parse_dxf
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


_UNIT_TO_METERS = {
    1: 0.0254,
    2: 0.3048,
    3: 1609.344,
    4: 0.001,
    5: 0.01,
    6: 1.0,
    7: 1000.0,
}
_DISTANCE_TOLERANCE = 1e-6
_WALL = "wall"
_THICKNESS_VARIABLE = "$USERR1"


class _Line(NamedTuple):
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
    """Load a closed perimeter of LINE entities, plus its doors and windows.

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

    source = Path(path)
    text = source.read_text(encoding="utf-8-sig")
    units, variables, entities = parse_dxf(text)
    unit_scale = _UNIT_TO_METERS.get(units)
    if unit_scale is None:
        raise RoomInputError(
            "DXF $INSUNITS must specify inches, feet, miles, millimetres, "
            "centimetres, metres, or kilometres."
        )

    walls: List[Wall] = []
    wall_heights: List[float] = []
    elevation: Optional[float] = None
    opening_lines = []
    for entity_type, attributes in entities:
        layer = attributes.get(8, "0")
        role = roles.get(layer.casefold())
        if role is None:
            continue
        if entity_type != "LINE":
            raise RoomInputError(
                "Unsupported DXF entity {!r} on the {!r} layer; "
                "only LINE entities are supported.".format(entity_type, layer)
            )

        line = _read_line(attributes, unit_scale)
        if role == _WALL:
            if elevation is None:
                elevation = line.elevation
            elif abs(line.elevation - elevation) > _DISTANCE_TOLERANCE:
                raise RoomInputError(
                    "All wall LINE entities must share one elevation."
                )
            walls.append(Wall(line.start, line.end))
            if line.thickness is not None:
                wall_heights.append(line.thickness)
        else:
            opening_lines.append((role, line))

    if not walls or elevation is None:
        raise RoomInputError(
            "No LINE entities were found on the {!r} layer.".format(wall_layer)
        )

    wall_height = DEFAULT_WALL_HEIGHT
    if wall_heights:
        wall_height = wall_heights[0]
        if any(
            abs(height - wall_height) > _DISTANCE_TOLERANCE
            for height in wall_heights
        ):
            raise RoomInputError(
                "All walls must share one height (LINE thickness, group code 39)."
            )

    if wall_thickness is None:
        wall_thickness = _read_wall_thickness(variables, unit_scale)

    openings = [
        _opening_draft(role, line, elevation) for role, line in opening_lines
    ]
    return build_room_plan(walls, openings, wall_height, wall_thickness)


def _read_wall_thickness(variables: Dict[str, str], unit_scale: float) -> float:
    value = variables.get(_THICKNESS_VARIABLE)
    if value is None:
        return DEFAULT_WALL_THICKNESS
    try:
        thickness = float(value) * unit_scale
    except ValueError as error:
        raise RoomInputError(
            "DXF {} (wall thickness) is not a number.".format(_THICKNESS_VARIABLE)
        ) from error
    if not isfinite(thickness) or thickness < 0:
        raise RoomInputError(
            "DXF {} (wall thickness) must not be negative.".format(
                _THICKNESS_VARIABLE
            )
        )
    # AutoCAD stores 0.0 when USERR1 was never set.
    return thickness if thickness > _DISTANCE_TOLERANCE else DEFAULT_WALL_THICKNESS


def _read_line(attributes: Dict[int, str], unit_scale: float) -> _Line:
    start = (
        _read_coordinate(attributes, 10) * unit_scale,
        _read_coordinate(attributes, 20) * unit_scale,
    )
    end = (
        _read_coordinate(attributes, 11) * unit_scale,
        _read_coordinate(attributes, 21) * unit_scale,
    )
    z1 = _read_coordinate(attributes, 30, default=0.0) * unit_scale
    z2 = _read_coordinate(attributes, 31, default=0.0) * unit_scale
    if abs(z1 - z2) > _DISTANCE_TOLERANCE:
        raise RoomInputError("LINE entities must lie in the XY plane.")
    if not all(isfinite(value) for value in (*start, *end, z1)):
        raise RoomInputError("Converted coordinates must be finite numbers.")

    thickness = _read_coordinate(attributes, 39, default=0.0) * unit_scale
    if thickness < 0:
        raise RoomInputError(
            "LINE thickness (group code 39) must not be negative."
        )
    return _Line(
        start,
        end,
        z1,
        thickness if thickness > _DISTANCE_TOLERANCE else None,
    )


def _opening_draft(kind: str, line: _Line, floor_elevation: float) -> OpeningDraft:
    if kind == DOOR:
        default_sill, default_height = 0.0, DEFAULT_DOOR_HEIGHT
    else:
        default_sill, default_height = DEFAULT_WINDOW_SILL, DEFAULT_WINDOW_HEIGHT

    relative_elevation = line.elevation - floor_elevation
    explicit = (
        line.thickness is not None
        or abs(relative_elevation) > _DISTANCE_TOLERANCE
    )
    return OpeningDraft(
        kind=kind,
        start=line.start,
        end=line.end,
        sill=relative_elevation if explicit else default_sill,
        height=line.thickness if line.thickness is not None else default_height,
    )


def _read_coordinate(
    attributes: Dict[int, str], code: int, default: Optional[float] = None
) -> float:
    value = attributes.get(code)
    if value is None:
        if default is not None:
            return default
        raise RoomInputError(
            "DXF LINE is missing coordinate group code {}.".format(code)
        )
    try:
        coordinate = float(value)
    except ValueError as error:
        raise RoomInputError(
            "DXF group code {} is not a number.".format(code)
        ) from error
    if not isfinite(coordinate):
        raise RoomInputError("DXF coordinates must be finite numbers.")
    return coordinate
