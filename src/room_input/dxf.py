"""Read DXF room walls and assemble a room plan."""

from math import isfinite
from pathlib import Path
from typing import Dict, Optional, Union

from .dxf_format import DxfEntity, parse_dxf
from .errors import RoomInputError
from .geometry import build_room_plan
from .models import RoomPlan, Wall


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


def load_dxf(path: Union[str, Path], wall_layer: str = "WALLS") -> RoomPlan:
    """Load a closed perimeter of LINE entities from a DXF layer."""
    if not wall_layer.strip():
        raise ValueError("wall_layer must not be empty")

    source = Path(path)
    text = source.read_text(encoding="utf-8-sig")
    units, entities = parse_dxf(text)
    unit_scale = _UNIT_TO_METERS.get(units)
    if unit_scale is None:
        raise RoomInputError(
            "DXF $INSUNITS must specify inches, feet, miles, millimetres, "
            "centimetres, metres, or kilometres."
        )

    walls = []
    elevation = None
    for entity_type, attributes in entities:
        if attributes.get(8, "0").casefold() != wall_layer.strip().casefold():
            continue
        if entity_type != "LINE":
            raise RoomInputError(
                "Unsupported DXF entity {!r} on the {!r} layer; "
                "only LINE entities are supported.".format(entity_type, wall_layer)
            )

        start = (
            _read_coordinate(attributes, 10),
            _read_coordinate(attributes, 20),
        )
        end = (
            _read_coordinate(attributes, 11),
            _read_coordinate(attributes, 21),
        )
        z1 = _read_coordinate(attributes, 30, default=0.0) * unit_scale
        z2 = _read_coordinate(attributes, 31, default=0.0) * unit_scale
        if abs(z1 - z2) > _DISTANCE_TOLERANCE:
            raise RoomInputError("Wall LINE entities must lie in the XY plane.")
        if elevation is None:
            elevation = z1
        elif abs(z1 - elevation) > _DISTANCE_TOLERANCE:
            raise RoomInputError("All wall LINE entities must share one elevation.")

        wall = Wall(
            (start[0] * unit_scale, start[1] * unit_scale),
            (end[0] * unit_scale, end[1] * unit_scale),
        )
        if not all(
            isfinite(coordinate)
            for point in (wall.start, wall.end)
            for coordinate in point
        ):
            raise RoomInputError("Converted wall coordinates must be finite numbers.")
        walls.append(wall)

    if not walls:
        raise RoomInputError(
            "No LINE entities were found on the {!r} layer.".format(wall_layer)
        )
    return build_room_plan(walls)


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
            "DXF coordinate group code {} is not a number.".format(code)
        ) from error
    if not isfinite(coordinate):
        raise RoomInputError("DXF coordinates must be finite numbers.")
    return coordinate
