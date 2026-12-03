"""Read DXF room walls, doors and windows (via ezdxf) into a room plan.

Drawing conventions (``LINE`` or ``LWPOLYLINE`` entities, no arcs):

* ``WALLS`` layer: the closed floor outline, i.e. the interior faces of the
  walls. An optional thickness (group code 39) gives the wall height;
  otherwise 2.70 m is used. It can be one closed polyline or loose lines.
* ``INTERIOR_WALLS`` layer (optional): the partitions between rooms, one
  segment per straight piece of wall, drawn along its *centre line*. The
  thickness is the polyline's constant width (``LWPOLYLINE`` group code
  43, i.e. the polyline is drawn as thick as the wall); for ``LINE``
  entities and polylines without a width it comes from the header
  variable ``$USERR2`` (drawing units), or 0.10 m when that is not set.
  They are as tall as the outer walls.
* ``WINDOWS`` / ``DOORS`` layers: one segment per opening, drawn on top of
  the wall that holds it (an outer wall, or the centre line of an interior
  wall). The elevation is the sill height above the floor
  and the thickness (group code 39) is the opening height, so the opening
  looks right when the drawing is viewed in 3D in CAD. Segments drawn flat
  on the floor without a thickness use the defaults: doors 0.00-2.10 m,
  windows 0.90-2.10 m.

The wall thickness grows outwards from the outline. It is read from the
header variable ``$USERR1`` (AutoCAD's ``USERR1`` command, in drawing
units) and defaults to 0.20 m.

Everything is converted to metres using the drawing units (``$INSUNITS``).

How the import works (:func:`load_dxf`):

1. Every entity of the model space is classified by its layer (wall,
   window, door or ignored).
2. Each entity is broken into straight :class:`_Segment` pieces, already
   converted to metres (:func:`_entity_segments`).
3. Wall segments become :class:`Wall` objects, interior wall segments
   :class:`InteriorWall` objects; door / window segments become
   :class:`OpeningDraft` objects (:func:`_opening_draft`).
4. :func:`build_room_plan` (in ``geometry.py``) orders and validates the
   walls and places every opening on its wall.

Errors in a single entity only produce a warning and that entity is
skipped; only problems that leave no usable room raise
:class:`RoomInputError`.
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
    DEFAULT_INTERIOR_WALL_THICKNESS,
    DEFAULT_WALL_HEIGHT,
    DEFAULT_WALL_THICKNESS,
    DEFAULT_WINDOW_HEIGHT,
    DEFAULT_WINDOW_SILL,
    DOOR,
    WINDOW,
    InteriorWall,
    Point,
    RoomPlan,
    Wall,
)


# Two lengths closer than this (in metres) are considered equal.
_DISTANCE_TOLERANCE = 1e-6
# Role of the wall layer (doors and windows use DOOR / WINDOW from models).
_WALL = "wall"
_INTERIOR_WALL = "interior wall"
# DXF header variable that stores the wall thickness (in drawing units).
_THICKNESS_VARIABLE = "$USERR1"
# DXF header variable with the default interior wall thickness (drawing units).
_INTERIOR_THICKNESS_VARIABLE = "$USERR2"
# DXF entity types this reader understands; anything else is skipped.
_SUPPORTED_ENTITIES = ("LINE", "LWPOLYLINE")


class _Segment(NamedTuple):
    """A straight piece of an entity, already converted to metres.

    Attributes:
        start, end: The two ends of the segment on the floor plane (x, y).
        elevation: Height (z) at which the segment was drawn.
        thickness: Extrusion height (DXF group code 39), or ``None`` when
            the entity has no thickness.
    """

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
    interior_wall_layer: str = "INTERIOR_WALLS",
) -> RoomPlan:
    """Load a closed wall outline plus its doors and windows, in metres.

    ``wall_thickness`` (metres) overrides the thickness stored in the file.

    Args:
        path: Path of the ``.dxf`` file.
        wall_layer, window_layer, door_layer, interior_wall_layer: Names
            of the layers that hold each kind of element (compared ignoring case and surrounding
            spaces). They must be different from each other.
        wall_thickness: Optional thickness in metres; when ``None`` it is
            read from ``$USERR1`` (see :func:`_read_wall_thickness`).

    Returns:
        The validated :class:`RoomPlan`, whose ``warnings`` list every
        element that was ignored or corrected.

    Raises:
        ValueError: If the layer names are empty or repeated.
        RoomInputError: If the file is not valid DXF, has no units, or its
            walls do not form a closed, simple outline.
        OSError: If the file cannot be read.
    """
    # Map each (normalised) layer name to the role of its entities, so the
    # loop below can classify an entity with a single dictionary lookup.
    roles: Dict[str, str] = {}
    for role, layer, argument in (
        (_WALL, wall_layer, "wall_layer"),
        (WINDOW, window_layer, "window_layer"),
        (DOOR, door_layer, "door_layer"),
        (_INTERIOR_WALL, interior_wall_layer, "interior_wall_layer"),
    ):
        key = layer.strip().casefold()
        if not key:
            raise ValueError("{} must not be empty".format(argument))
        if key in roles:
            raise ValueError(
                "wall, interior wall, window and door layers must be different"
            )
        roles[key] = role

    try:
        document = ezdxf.readfile(Path(path))
    except ezdxf.DXFError as error:
        raise RoomInputError("Invalid DXF file: {}".format(error)) from error

    # Multiplying any drawing coordinate by this gives metres.
    unit_scale = _unit_scale(document)

    # Problems with single entities are reported and the entity is skipped,
    # so the rest of the drawing still loads.
    warnings: List[str] = []
    walls: List[Wall] = []
    wall_heights: List[float] = []  # thickness of every wall segment that has one
    elevation: Optional[float] = None  # floor level = elevation of the first wall
    mixed_elevations = False
    opening_segments = []  # (role, segment) pairs, turned into drafts later
    # (segment, width in metres or None) of every interior wall piece.
    partition_segments = []
    for entity in document.modelspace():
        layer = entity.dxf.get("layer", "0")
        role = roles.get(layer.strip().casefold())
        if role is None:
            continue  # layer not used by this reader (annotations, furniture, ...)

        try:
            segments = _entity_segments(entity, layer, unit_scale)
        except RoomInputError as problem:
            warnings.append(
                "{} The entity (handle {}) was ignored.".format(
                    problem, entity.dxf.get("handle", "?")
                )
            )
            continue

        if role == _INTERIOR_WALL:
            width = None
            if entity.dxftype() == "LWPOLYLINE":
                width = entity.dxf.get("const_width", 0.0) * unit_scale
            partition_segments.extend(
                (segment, width if width and width > _DISTANCE_TOLERANCE else None)
                for segment in segments
            )
            continue

        for segment in segments:
            if role == _WALL:
                # All walls should share the same floor level; remember the
                # first one and flag (but accept) any that differ.
                if elevation is None:
                    elevation = segment.elevation
                elif abs(segment.elevation - elevation) > _DISTANCE_TOLERANCE:
                    mixed_elevations = True
                walls.append(Wall(segment.start, segment.end))
                if segment.thickness is not None:
                    wall_heights.append(segment.thickness)
            else:
                # Openings need the floor elevation, which may not be known
                # yet, so they are converted after the loop.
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

    # The room has a single ceiling height: use the tallest wall drawn
    # with a thickness, or the default when none has one.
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
    default_partition = None
    if partition_segments:
        default_partition = _read_thickness(
            document,
            _INTERIOR_THICKNESS_VARIABLE,
            "interior wall thickness",
            DEFAULT_INTERIOR_WALL_THICKNESS,
            unit_scale,
            warnings,
        )
    interior_walls = [
        InteriorWall(
            segment.start,
            segment.end,
            width if width is not None else default_partition,
        )
        for segment, width in partition_segments
    ]
    try:
        return build_room_plan(
            walls, openings, wall_height, wall_thickness, warnings, interior_walls
        )
    except RoomInputError as error:
        # Skipped entities are often the reason the outline does not close.
        raise RoomInputError(str(error) + _details(warnings)) from error


def _details(warnings: List[str]) -> str:
    """Join the warnings so they can be appended to an error message."""
    if not warnings:
        return ""
    return " Also: " + " ".join(warnings)


def _unit_scale(document: "ezdxf.document.Drawing") -> float:
    """Factor converting drawing units to metres.

    ``$INSUNITS`` is the DXF header variable with the drawing units (an
    integer code: 4 = millimetres, 5 = centimetres, 6 = metres, ...).
    For example a drawing in millimetres gives 0.001.
    """
    if "$INSUNITS" not in document.header:
        raise RoomInputError(
            "DXF $INSUNITS is missing; set the drawing units before importing."
        )
    try:
        return dxf_units.conversion_factor(int(document.header["$INSUNITS"]), dxf_units.M)
    except (TypeError, ValueError) as error:
        # Code 0 ("unitless") and non-length units cannot be converted.
        raise RoomInputError(
            "DXF $INSUNITS must specify a length unit (millimetres, "
            "centimetres, metres, inches, feet, ...), not 'unitless'."
        ) from error


def _entity_segments(
    entity: DXFGraphic, layer: str, unit_scale: float
) -> List[_Segment]:
    """Break a ``LINE`` / ``LWPOLYLINE`` into straight segments in metres.

    A ``LINE`` gives one segment; a polyline gives one per pair of
    consecutive vertices (plus the closing one when it is closed).

    Raises:
        RoomInputError: If the entity cannot be used (unsupported type,
            not drawn on the XY plane, negative thickness, arcs, invalid
            coordinates). The caller turns this into a warning.
    """
    kind = entity.dxftype()
    if kind not in _SUPPORTED_ENTITIES:
        raise RoomInputError(
            "Unsupported DXF entity {!r} on the {!r} layer; only LINE and "
            "LWPOLYLINE entities are supported.".format(kind, layer)
        )

    # The extrusion vector is the normal of the plane the entity was drawn
    # on. Only entities drawn in plan (normal = +Z or -Z) make sense here.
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
    # A zero thickness means "not specified", so the defaults are used later.
    height = thickness if thickness > _DISTANCE_TOLERANCE else None

    if kind == "LINE":
        points = [Vec3(entity.dxf.start), Vec3(entity.dxf.end)]
        pairs = [(points[0], points[1])]
    else:
        # "xyb" = x, y and bulge of each vertex. A non-zero bulge means the
        # segment after that vertex is an arc, which is not supported.
        if any(abs(bulge) > 1e-12 for *_, bulge in entity.get_points("xyb")):
            raise RoomInputError(
                "LWPOLYLINE arcs (bulges) on the {!r} layer are not "
                "supported; use straight segments.".format(layer)
            )
        # Polyline vertices are stored in the entity's own coordinate
        # system (OCS); this converts them to world coordinates (WCS).
        points = list(entity.vertices_in_wcs())
        pairs = list(zip(points, points[1:]))  # consecutive vertex pairs
        if entity.closed and len(points) > 2:
            pairs.append((points[-1], points[0]))  # closing segment

    segments = []
    for start, end in pairs:
        # Both ends must be at the same height (the segment lies flat).
        if abs(start.z - end.z) > _DISTANCE_TOLERANCE / unit_scale:
            raise RoomInputError(
                "{} entities must lie in the XY plane.".format(kind)
            )
        start, end = start * unit_scale, end * unit_scale  # drawing units -> metres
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
    """Wall thickness in metres, read from the ``$USERR1`` header variable.

    Falls back to :data:`DEFAULT_WALL_THICKNESS` when the variable is
    missing or zero, and also (adding a warning) when it is invalid.
    """
    return _read_thickness(
        document,
        _THICKNESS_VARIABLE,
        "wall thickness",
        DEFAULT_WALL_THICKNESS,
        unit_scale,
        warnings,
    )


def _read_thickness(
    document: "ezdxf.document.Drawing",
    variable: str,
    meaning: str,
    default: float,
    unit_scale: float,
    warnings: List[str],
) -> float:
    """A thickness in metres stored in a header variable (drawing units).

    Falls back to ``default`` when the variable is missing or zero, and
    also (adding a warning) when it is invalid.
    """
    value = document.header.get(variable)
    if value is None:
        return default
    try:
        thickness = float(value) * unit_scale
    except (TypeError, ValueError):
        thickness = float("nan")  # handled by the validity check below
    if not isfinite(thickness) or thickness < 0:
        warnings.append(
            "DXF {} ({}) is {!r}, which is not a valid thickness; "
            "{:.2f} m was used.".format(variable, meaning, value, default)
        )
        return default
    # AutoCAD stores 0.0 when USERRn was never set.
    return thickness if thickness > _DISTANCE_TOLERANCE else default


def _opening_draft(
    kind: str, segment: _Segment, floor_elevation: float
) -> OpeningDraft:
    """Turn a door / window segment into an :class:`OpeningDraft`.

    The sill is the segment's elevation relative to the floor and the
    height is its thickness. A segment drawn flat on the floor with no
    thickness says nothing about heights, so the defaults for its kind
    are used instead.
    """
    if kind == DOOR:
        default_sill, default_height = 0.0, DEFAULT_DOOR_HEIGHT
    else:
        default_sill, default_height = DEFAULT_WINDOW_SILL, DEFAULT_WINDOW_HEIGHT

    relative_elevation = segment.elevation - floor_elevation
    # "explicit": the drawing gave a height or raised the segment off the
    # floor, so its elevation is a real sill (even if that sill is 0).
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
