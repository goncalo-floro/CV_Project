"""Mouse / keyboard logic for placing, selecting, moving and deleting furniture.

The editor keeps the furniture of the current room (a
:class:`FurnitureLayout`), which piece is selected, and the piece being
dragged, if any. A drag is either a *new* piece (started from a sidebar
card) or an existing piece being *moved* (started by clicking it in the
room). While dragging, the piece follows the floor point under the mouse
and is drawn red when it cannot be dropped there; dropping it on an
invalid spot cancels the drag (a moved piece goes back where it was).

The person (the room's :class:`Player`, a yellow circle) is dragged the
same way, but it is never selected, rotated or deleted.

Lights (``scene.luminaires``) are placed, moved, selected and deleted the
same way too (a sidebar card starts a new one). Where a light is dropped
decides how it is mounted (see ``luminaires.drop_light``); a selected
light is edited with the sidebar's +/- buttons (:meth:`adjust_selected`)
and is not rotated.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import radians, tau
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

import pygame

from .camera import OrbitCamera
from .room_view import (
    FurnitureView,
    LightView,
    PlayerView,
    item_depth,
    player_hull,
    point_in_hull,
    screen_hull,
)

if __package__ and __package__.startswith("src."):
    from ..rendering.scene_lights import has_shadow
    from ..scene.furniture import FurnitureLayout, PlacedFurniture
    from ..scene.luminaires import (
        LightPreset,
        PlacedLight,
        can_place_light,
        drop_light,
        light_color,
    )
else:
    from rendering.scene_lights import has_shadow
    from scene.furniture import FurnitureLayout, PlacedFurniture
    from scene.luminaires import (
        LightPreset,
        PlacedLight,
        can_place_light,
        drop_light,
        light_color,
    )

if TYPE_CHECKING:
    from src.room_input.models import RoomPlan
    from src.scene.catalog import FurnitureModel


ROTATION_STEP = radians(15)  # Q / E
CLICK_SLOP = 4  # pixels the mouse may move in a click on a light
LIGHT_OFF_COLOR = (92, 98, 108)  # marker of a light that is switched off

SELECTED_COLOR = (238, 190, 92)  # yellow, same as the floor outline
PLAYER_COLOR = (250, 210, 60)  # the person's circle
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


@dataclass
class _LightDrag:
    """A light following the mouse (same meaning as in :class:`_Drag`).

    Attributes:
        preset: The card the light comes from.
        light: The existing light being moved, or ``None`` for a new one.
        candidate: The light as it would be dropped here (its mount comes
            from what is under the mouse); the original light itself until
            the mouse moves.
        turned: How much it was turned (Q / E) during the drag.
        pressed: Where an existing light was clicked, until the mouse moves
            away from there (then it is a drag, not a click).
        switches: The light was already selected: a click toggles it.
    """

    preset: LightPreset
    light: Optional[PlacedLight]
    x: float
    y: float
    offset: Tuple[float, float] = (0.0, 0.0)
    visible: bool = False
    valid: bool = False
    candidate: Optional[PlacedLight] = None
    turned: float = 0.0  # Q / E while dragging, radians
    pressed: Optional[Tuple[int, int]] = None
    switches: bool = False


@dataclass
class _PlayerDrag:
    """The person following the mouse (same meaning as in :class:`_Drag`)."""

    x: float
    y: float
    offset: Tuple[float, float]
    visible: bool = True
    valid: bool = True


class FurnitureEditor:
    """Furniture of the current room plus the selection / drag state."""

    def __init__(self) -> None:
        self.layout: Optional[FurnitureLayout] = None
        self.selected: Optional[Union[PlacedFurniture, PlacedLight]] = None
        self._drag: Optional[_Drag] = None
        self._player_drag: Optional[_PlayerDrag] = None
        self._light_drag: Optional[_LightDrag] = None

    def set_room(self, room: Optional[RoomPlan]) -> None:
        """Start an empty layout for a newly loaded room (the person is put
        in its starting spot, see :meth:`FurnitureLayout.spawn_player`)."""
        self.layout = FurnitureLayout(room) if room is not None else None
        self.selected = None
        self._drag = None
        self._player_drag = None
        self._light_drag = None

    @property
    def dragging(self) -> bool:
        return (
            self._drag is not None
            or self._player_drag is not None
            or self._light_drag is not None
        )

    # --- Mouse -------------------------------------------------------------

    def start_new(self, model: FurnitureModel) -> None:
        """Start dragging a new piece taken from the sidebar."""
        if self.layout is None:
            return
        self.selected = None
        self._drag = _Drag(model, None, 0.0, 0.0, 0.0)

    def start_new_light(self, preset: LightPreset) -> None:
        """Start dragging a new light taken from the sidebar."""
        if self.layout is None:
            return
        self.selected = None
        self._light_drag = _LightDrag(preset, None, 0.0, 0.0)

    def press(self, pos: Tuple[int, int], camera: OrbitCamera) -> bool:
        """Left click in the room view.

        Clicking the person starts moving it. Clicking a piece selects it
        (replacing any other selection) and starts moving it. Both return
        ``True``. Clicking anywhere else clears the selection and returns
        ``False`` (the click then pans the view).
        """
        player = self.layout.player if self.layout is not None else None
        if player is not None and point_in_hull(
            pos, player_hull(camera, player.x, player.y, player.radius)
        ):
            self.selected = None
            floor = camera.screen_to_floor(pos)
            offset = (player.x - floor[0], player.y - floor[1]) if floor else (0.0, 0.0)
            self._player_drag = _PlayerDrag(player.x, player.y, offset)
            return True
        # Lights before furniture: they are small and drawn on top.
        light = self.light_at(pos, camera)
        if light is not None:
            was_selected = light is self.selected
            self.selected = light
            x, y, _ = light.position
            floor = camera.screen_to_floor(pos)
            offset = (x - floor[0], y - floor[1]) if floor else (0.0, 0.0)
            self._light_drag = _LightDrag(
                light.preset, light, x, y, offset, True, True, light,
                pressed=pos, switches=was_selected,
            )
            return True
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
        drag = self._drag or self._player_drag or self._light_drag
        if drag is None:
            return
        if isinstance(drag, _LightDrag) and drag.pressed is not None:
            dx, dy = pos[0] - drag.pressed[0], pos[1] - drag.pressed[1]
            if max(abs(dx), abs(dy)) <= CLICK_SLOP:
                return  # still a click
            drag.pressed = None
        floor = camera.screen_to_floor(pos) if room_area.collidepoint(pos) else None
        drag.visible = floor is not None
        if floor is not None:
            drag.x = floor[0] + drag.offset[0]
            drag.y = floor[1] + drag.offset[1]
        self._update_validity()

    def cancel_drag(self) -> None:
        """Drop the piece being dragged without placing it (e.g. when the
        view switches to first person); a moved piece stays where it was."""
        self._drag = None
        self._player_drag = None
        self._light_drag = None

    def release(self) -> None:
        """Mouse button released: drop the piece if the spot is valid."""
        player_drag, self._player_drag = self._player_drag, None
        if player_drag is not None and self.layout is not None:
            if player_drag.visible and player_drag.valid:
                self.layout.player.x = player_drag.x
                self.layout.player.y = player_drag.y
            return
        light_drag, self._light_drag = self._light_drag, None
        if light_drag is not None and self.layout is not None:
            self._drop_light(light_drag)
            return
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

    def _drop_light(self, drag: _LightDrag) -> None:
        if not (drag.visible and drag.valid) or drag.candidate is None:
            return  # cancelled: a new light is discarded, a moved one stays put
        if drag.light is None:
            self.layout.add_light(drag.candidate)
            self.selected = drag.candidate
        else:
            if drag.candidate is not drag.light:
                drag.light.take_place(drag.candidate)
            elif drag.switches and drag.pressed is not None:
                drag.light.toggle()  # a click on the selected light
            self.selected = drag.light

    def light_at(
        self, pos: Tuple[int, int], camera: OrbitCamera
    ) -> Optional[PlacedLight]:
        """Light under the mouse: the nearest one whose box covers ``pos``."""
        if self.layout is None:
            return None
        hits = [
            light
            for light in self.layout.lights
            if point_in_hull(pos, screen_hull(camera, light))
        ]
        return min(hits, key=lambda light: item_depth(camera, light), default=None)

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
        if self._player_drag is not None:
            return False  # the person is turned in first person
        if self._light_drag is not None:
            self._light_drag.turned += steps * ROTATION_STEP
            self._update_validity()
            return True
        if isinstance(self.selected, PlacedLight):
            # The lamp turns around its light, inside its foot: always fits.
            return self.selected.turn(steps * ROTATION_STEP)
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
        """Remove the selected piece (and the lights on it), or the selected light."""
        if self.selected is None or self.layout is None or self.dragging:
            return False
        if isinstance(self.selected, PlacedLight):
            self.layout.remove_light(self.selected)
        else:
            self.layout.remove(self.selected)
        self.selected = None
        return True

    def toggle_selected(self) -> bool:
        """The selected light's switch; returns whether there was one."""
        if not isinstance(self.selected, PlacedLight) or self.dragging:
            return False
        self.selected.toggle()
        return True

    def adjust_selected(self, what: str, steps: int) -> bool:
        """+/- buttons: change the selected light's flux, colour or height
        (``luminaires.FLUX`` / ``KELVIN`` / ``HEIGHT``)."""
        if not isinstance(self.selected, PlacedLight) or self.dragging:
            return False
        return self.selected.adjust(what, steps)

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

    def selection_note(self) -> Optional[str]:
        """A warning about the selected light, shown under its name: the
        renderer gives shadows to a limited number of lights."""
        light = self.selected
        if not isinstance(light, PlacedLight) or self.layout is None:
            return None
        if not light.on or has_shadow(self.layout.lights, light):
            return None
        return "Sem sombra: limite de luzes deste tipo"

    def light_views(self) -> List[LightView]:
        """What to draw for the lights: the placed ones (following a piece
        of furniture while it is dragged) plus the dragged one."""
        if self.layout is None:
            return []
        drag, piece_drag = self._light_drag, self._drag
        ghost_host = None
        if piece_drag is not None and piece_drag.item is not None and piece_drag.visible:
            ghost_host = PlacedFurniture(
                piece_drag.model, piece_drag.x, piece_drag.y, piece_drag.rotation
            )
        moving = drag is not None and drag.candidate is not drag.light
        views = []
        for light in self.layout.lights:
            if moving and light is drag.light:
                continue  # drawn at its new place below
            shown = light
            if ghost_host is not None and light.host is piece_drag.item:
                shown = replace(light, host=ghost_host)
            box = SELECTED_COLOR if light is self.selected else None
            views.append(LightView(shown, light_marker_color(light), box))
        if moving and drag.visible and drag.candidate is not None:
            if drag.valid:
                views.append(
                    LightView(drag.candidate, light_marker_color(drag.candidate), VALID_COLOR)
                )
            else:
                views.append(
                    LightView(drag.candidate, INVALID_COLOR, INVALID_COLOR, INVALID_COLOR)
                )
        return views

    def player_view(self) -> Optional[PlayerView]:
        """How to draw the person: where it is (or is being dragged to)."""
        if self.layout is None:
            return None
        player = self.layout.player
        drag = self._player_drag
        if drag is None:
            return PlayerView(player.x, player.y, player.yaw, player.radius, PLAYER_COLOR)
        if not drag.visible:
            return None
        color = PLAYER_COLOR if drag.valid else INVALID_COLOR
        return PlayerView(drag.x, drag.y, player.yaw, player.radius, color)

    def _update_validity(self) -> None:
        if self._light_drag is not None:
            drag = self._light_drag
            drag.valid = False
            if drag.visible and self.layout is not None:
                drag.candidate = drop_light(
                    self.layout, drag.preset, drag.x, drag.y, like=drag.light
                )
                if drag.turned:
                    drag.candidate.turn(drag.turned)
                drag.valid = can_place_light(self.layout, drag.candidate, ignore=drag.light)
            return
        if self._player_drag is not None:
            drag = self._player_drag
            drag.valid = (
                drag.visible
                and self.layout is not None
                and self.layout.can_stand(drag.x, drag.y, self.layout.player.radius)
            )
            return
        drag = self._drag
        drag.valid = (
            drag.visible
            and self.layout is not None
            and self.layout.can_place(
                drag.model, drag.x, drag.y, drag.rotation, ignore=drag.item
            )
        )


def marker_color(kelvin: float) -> Tuple[int, int, int]:
    """Colour of a light's marker: its colour temperature, as 0-255 sRGB."""
    return tuple(int(round(255 * c ** (1 / 2.2))) for c in light_color(kelvin))


def light_marker_color(light: PlacedLight) -> Tuple[int, int, int]:
    """Colour of ``light``'s marker: its own, or grey when it is off."""
    return marker_color(light.kelvin) if light.on else LIGHT_OFF_COLOR
