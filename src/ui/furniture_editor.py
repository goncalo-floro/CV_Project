"""Mouse / keyboard logic for placing, selecting, moving and deleting furniture.

The editor keeps the furniture of the current room (a
:class:`FurnitureLayout`), which piece is selected, and the piece being
dragged, if any. A drag is either a *new* piece (started from a sidebar
card) or an existing piece being *moved* (started by clicking it in the
room). While dragging, the piece follows the floor point under the mouse
and is drawn red when it cannot be dropped there; dropping it on an
invalid spot cancels the drag (a moved piece goes back where it was).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import radians, tau
from typing import TYPE_CHECKING, List, Optional, Tuple

import pygame

from .camera import OrbitCamera
from .room_view import FurnitureView, item_depth, point_in_hull, screen_hull

if __package__ and __package__.startswith("src."):
    from ..scene.furniture import FurnitureLayout, PlacedFurniture
else:
    from scene.furniture import FurnitureLayout, PlacedFurniture

if TYPE_CHECKING:
    from src.room_input.models import RoomPlan
    from src.scene.catalog import FurnitureModel


ROTATION_STEP = radians(15)  # Q / E

SELECTED_COLOR = (238, 190, 92)  # yellow, same as the floor outline
VALID_COLOR = (90, 200, 120)  # green footprint: can be dropped here
INVALID_COLOR = (225, 60, 60)  # red piece and footprint: collision


@dataclass
class _Drag:
    """A piece following the mouse.

    Attributes:
        model: Model being dragged.
        item: The existing piece being moved, or ``None`` for a new one.
        x, y, rotation: Current (candidate) position.
        offset: Floor offset between the mouse and the piece centre, so a
            moved piece does not jump to put its centre under the mouse.
        visible: Whether the mouse is over the room view.
        valid: Whether the piece can be dropped at the current position.
    """

    model: FurnitureModel
    item: Optional[PlacedFurniture]
    x: float
    y: float
    rotation: float
    offset: Tuple[float, float] = (0.0, 0.0)
    visible: bool = False
    valid: bool = False


class FurnitureEditor:
    """Furniture of the current room plus the selection / drag state."""

    def __init__(self) -> None:
        self.layout: Optional[FurnitureLayout] = None
        self.selected: Optional[PlacedFurniture] = None
        self._drag: Optional[_Drag] = None

    def set_room(self, room: Optional[RoomPlan]) -> None:
        """Start an empty layout for a newly loaded room."""
        self.layout = FurnitureLayout(room) if room is not None else None
        self.selected = None
        self._drag = None

    @property
    def dragging(self) -> bool:
        return self._drag is not None

    # --- Mouse -------------------------------------------------------------

    def start_new(self, model: FurnitureModel) -> None:
        """Start dragging a new piece taken from the sidebar."""
        if self.layout is None:
            return
        self.selected = None
        self._drag = _Drag(model, None, 0.0, 0.0, 0.0)

    def press(self, pos: Tuple[int, int], camera: OrbitCamera) -> bool:
        """Left click in the room view.

        Clicking a piece selects it and starts moving it; returns ``True``.
        Clicking anywhere else clears the selection and returns ``False``
        (the click is then used to pan the view).
        """
        item = self.item_at(pos, camera)
        self.selected = item
        if item is None:
            return False
        floor = camera.screen_to_floor(pos)
        offset = (item.x - floor[0], item.y - floor[1]) if floor else (0.0, 0.0)
        self._drag = _Drag(
            item.model, item, item.x, item.y, item.rotation, offset, True, True
        )
        return True

    def move(
        self, pos: Tuple[int, int], room_area: pygame.Rect, camera: OrbitCamera
    ) -> None:
        """Mouse moved while dragging: follow the floor point under it."""
        drag = self._drag
        if drag is None:
            return
        floor = camera.screen_to_floor(pos) if room_area.collidepoint(pos) else None
        drag.visible = floor is not None
        if floor is not None:
            drag.x = floor[0] + drag.offset[0]
            drag.y = floor[1] + drag.offset[1]
        self._update_validity()

    def release(self) -> None:
        """Mouse button released: drop the piece if the spot is valid."""
        drag, self._drag = self._drag, None
        if drag is None or self.layout is None:
            return
        if not (drag.visible and drag.valid):
            return  # cancelled: a new piece is discarded, a moved one stays put
        if drag.item is None:
            item = PlacedFurniture(drag.model, drag.x, drag.y, drag.rotation)
            self.layout.add(item)
        else:
            item = drag.item
            item.x, item.y, item.rotation = drag.x, drag.y, drag.rotation
        self.selected = item

    def item_at(
        self, pos: Tuple[int, int], camera: OrbitCamera
    ) -> Optional[PlacedFurniture]:
        """Piece under the mouse: the nearest one whose box covers ``pos``."""
        if self.layout is None:
            return None
        hits = [
            item
            for item in self.layout.items
            if point_in_hull(pos, screen_hull(camera, item))
        ]
        return min(hits, key=lambda item: item_depth(camera, item), default=None)

    # --- Keyboard / sidebar buttons ----------------------------------------

    def rotate(self, steps: int) -> bool:
        """Rotate the dragged or selected piece by ``steps`` x 15 degrees.

        A dragged piece always rotates (it turns red if it no longer fits).
        A placed piece must always stay in a valid spot, so angles where it
        would collide are skipped: it jumps to the next angle, in the same
        direction, where it fits. That way it can turn the full 360 degrees
        even when some angles in between are blocked. Returns whether
        something rotated.
        """
        if self._drag is not None:
            self._drag.rotation = (self._drag.rotation + steps * ROTATION_STEP) % tau
            self._update_validity()
            return True
        item = self.selected
        if item is None or self.layout is None or steps == 0:
            return False
        full_turn = round(tau / ROTATION_STEP)
        for multiple in range(1, full_turn):
            rotation = (item.rotation + steps * multiple * ROTATION_STEP) % tau
            if self.layout.can_place(item.model, item.x, item.y, rotation, ignore=item):
                item.rotation = rotation
                return True
        return False  # no other angle fits here

    def delete_selected(self) -> bool:
        """Remove the selected piece from the room."""
        if self.selected is None or self.layout is None or self._drag is not None:
            return False
        self.layout.remove(self.selected)
        self.selected = None
        return True

    def cancel(self) -> bool:
        """Esc: cancel the drag, or else clear the selection. Returns whether
        there was anything to cancel."""
        if self._drag is not None:
            self._drag = None
            return True
        if self.selected is not None:
            self.selected = None
            return True
        return False

    # --- Drawing -----------------------------------------------------------

    def views(self) -> List[FurnitureView]:
        """What to draw: the placed pieces plus the dragged one."""
        if self.layout is None:
            return []
        drag = self._drag
        views = []
        for item in self.layout.items:
            if drag is not None and item is drag.item:
                continue  # drawn at its new position below
            if item is self.selected:
                views.append(FurnitureView(item, None, SELECTED_COLOR, SELECTED_COLOR))
            else:
                views.append(FurnitureView(item))
        if drag is not None and drag.visible:
            ghost = PlacedFurniture(drag.model, drag.x, drag.y, drag.rotation)
            if drag.valid:
                views.append(FurnitureView(ghost, None, VALID_COLOR, VALID_COLOR))
            else:
                views.append(
                    FurnitureView(ghost, INVALID_COLOR, INVALID_COLOR, INVALID_COLOR)
                )
        return views

    def _update_validity(self) -> None:
        drag = self._drag
        drag.valid = (
            drag.visible
            and self.layout is not None
            and self.layout.can_place(
                drag.model, drag.x, drag.y, drag.rotation, ignore=drag.item
            )
        )
