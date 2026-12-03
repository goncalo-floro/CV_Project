"""Public API for importing room plans.

Typical use::

    from room_input import load_dxf

    room = load_dxf("files/sala_simples.dxf")
    print(room.area_m2, len(room.doors), len(room.windows))

Modules:

* ``dxf``: reads a DXF drawing (via ezdxf) and converts it to metres;
* ``geometry``: orders and validates the walls and places the openings;
* ``models``: the resulting data (:class:`Wall`, :class:`InteriorWall`,
  :class:`Opening`, :class:`RoomPlan`);
* ``errors``: :class:`RoomInputError`.
"""

from .dxf import load_dxf
from .errors import RoomInputError
from .models import DOOR, WINDOW, InteriorWall, Opening, RoomPlan, Wall

# Names exported by ``from room_input import *``.
__all__ = [
    "DOOR",
    "WINDOW",
    "InteriorWall",
    "Opening",
    "RoomInputError",
    "RoomPlan",
    "Wall",
    "load_dxf",
]
