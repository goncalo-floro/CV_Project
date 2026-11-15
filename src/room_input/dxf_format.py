"""Low-level parsing of ASCII DXF group-code records."""

from typing import Dict, List, Optional, Tuple

from .errors import RoomInputError


_GroupPair = Tuple[int, str]
DxfEntity = Tuple[str, Dict[int, str]]


def parse_dxf(text: str) -> Tuple[int, Dict[str, str], List[DxfEntity]]:
    """Return the drawing units, the header variables and the entities."""
    pairs = _parse_pairs(text)
    header = _get_section(pairs, "HEADER")
    units = _read_units(header)
    variables = _read_variables(header)
    entities = _iter_entities(_get_section(pairs, "ENTITIES"))
    return units, variables, entities


def _read_variables(header: List[_GroupPair]) -> Dict[str, str]:
    """Header variables with a single value, e.g. ``{"$USERR1": "250.0"}``."""
    variables: Dict[str, str] = {}
    name: Optional[str] = None
    for code, value in header:
        if code == 9:
            name = value.upper()
        elif name is not None:
            variables.setdefault(name, value)
    return variables


def _parse_pairs(text: str) -> List[_GroupPair]:
    lines = text.splitlines()
    if len(lines) % 2:
        raise RoomInputError("DXF is incomplete: group code has no value.")

    pairs = []
    for index in range(0, len(lines), 2):
        try:
            code = int(lines[index].strip())
        except ValueError as error:
            raise RoomInputError(
                "Invalid DXF group code on line {}.".format(index + 1)
            ) from error
        pairs.append((code, lines[index + 1].strip()))
    return pairs


def _get_section(pairs: List[_GroupPair], section_name: str) -> List[_GroupPair]:
    index = 0
    while index < len(pairs) - 1:
        if (
            pairs[index][0] == 0
            and pairs[index][1].upper() == "SECTION"
            and pairs[index + 1][0] == 2
            and pairs[index + 1][1].upper() == section_name
        ):
            end = index + 2
            while end < len(pairs) and pairs[end] != (0, "ENDSEC"):
                end += 1
            if end == len(pairs):
                raise RoomInputError(
                    "DXF {} section is missing ENDSEC.".format(section_name)
                )
            return pairs[index + 2 : end]
        index += 1
    raise RoomInputError("DXF is missing the {} section.".format(section_name))


def _read_units(header: List[_GroupPair]) -> int:
    for index, (code, value) in enumerate(header):
        if code == 9 and value.upper() == "$INSUNITS":
            if index + 1 >= len(header) or header[index + 1][0] != 70:
                raise RoomInputError("DXF $INSUNITS value is missing.")
            try:
                return int(header[index + 1][1])
            except ValueError as error:
                raise RoomInputError("DXF $INSUNITS must be an integer.") from error
    raise RoomInputError(
        "DXF $INSUNITS is missing; set the drawing units before importing."
    )


def _iter_entities(section: List[_GroupPair]) -> List[DxfEntity]:
    entities = []
    index = 0
    while index < len(section):
        code, entity_type = section[index]
        if code != 0:
            raise RoomInputError("Invalid record in DXF ENTITIES section.")
        index += 1
        record = []
        while index < len(section) and section[index][0] != 0:
            record.append(section[index])
            index += 1
        entities.append((entity_type.upper(), dict(record)))
    return entities
