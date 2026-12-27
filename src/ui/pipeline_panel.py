"""Side panel shown in first-person mode: the stages of the render pipeline.

Each pass of ``rendering.pipeline.RenderPipeline`` is listed in order with
an on / off switch (click the row to toggle it), its state ("por
implementar" for the placeholders, "desligada" when switched off) and,
once implemented, the time it took in the last frame, or its error in red
if it failed. The G-buffer row also names the attachment shown (key G).
Under a pass, each of its ``settings()`` gets a line with "-" / "+".
At the bottom, a button switches every light on / off.
Below the list, a note says what the view shows: the G-buffer debug view,
or the simple ModernGL preview when the pipeline produced no image.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, List, Optional, Sequence, Tuple

import pygame

from .sidebar import (
    CARD_COLOR,
    CARD_HOVER_COLOR,
    ON_COLOR,
    SELECTED_COLOR,
    SIDEBAR_COLOR,
    SUBTITLE_COLOR,
    TEXT_COLOR,
    draw_all_lights_button,
    draw_switch,
)

if TYPE_CHECKING:
    from src.rendering.pipeline import RenderPipeline


DISABLED_TEXT_COLOR = (120, 130, 146)
ERROR_TEXT_COLOR = (235, 110, 110)
_PADDING = 12
_ROW_HEIGHT = 46
_SWITCH_SIZE = (30, 16)
_SETTING_HEIGHT = 22
_BUTTON_SIZE = 18


class PipelinePanel:
    """Draws the list of pipeline passes and remembers where each row is."""

    def __init__(self) -> None:
        self.title_font = pygame.font.Font(None, 24)
        self.body_font = pygame.font.Font(None, 19)
        self.small_font = pygame.font.Font(None, 16)
        self._rows: List[Tuple[pygame.Rect, int]] = []  # (row, pass index)
        self._buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        self._all_lights_rect: Optional[pygame.Rect] = None

    def all_lights_button_at(self, pos: Tuple[int, int]) -> bool:
        """Whether ``pos`` is on the button that switches every light."""
        return self._all_lights_rect is not None and self._all_lights_rect.collidepoint(pos)

    def button_at(self, pos: Tuple[int, int]) -> Optional[Callable[[], None]]:
        return next((action for rect, action in self._buttons if rect.collidepoint(pos)), None)

    def pass_at(self, pos: Tuple[int, int]) -> Optional[int]:
        """Index of the pass whose row is under ``pos``, if any."""
        return next((index for rect, index in self._rows if rect.collidepoint(pos)), None)

    def draw(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        pipeline: RenderPipeline,
        lights: Sequence[Any] = (),
    ) -> None:
        """``lights``: the room's ``PlacedLight`` objects."""
        pygame.draw.rect(screen, SIDEBAR_COLOR, rect, border_radius=12)
        self._all_lights_rect = draw_all_lights_button(screen, rect, self.body_font, lights)
        left = rect.left + _PADDING
        width = rect.width - 2 * _PADDING
        screen.blit(
            self.title_font.render("Pipeline", True, TEXT_COLOR), (left, rect.top + 14)
        )

        reports = {report.name: report for report in pipeline.last_reports}
        # No hover while the mouse is captured by the first-person view.
        mouse = pygame.mouse.get_pos() if pygame.mouse.get_visible() else (-1, -1)
        top = rect.top + 42
        self._rows = []
        self._buttons = []
        for index, render_pass in enumerate(pipeline.passes):
            row = pygame.Rect(left, top, width, _ROW_HEIGHT - 6)
            self._rows.append((row, index))
            hovered = row.collidepoint(mouse)
            pygame.draw.rect(
                screen, CARD_HOVER_COLOR if hovered else CARD_COLOR, row, border_radius=6
            )
            enabled = render_pass.enabled
            screen.blit(
                self.body_font.render(
                    "{}. {}".format(index + 1, render_pass.name),
                    True,
                    TEXT_COLOR if enabled else DISABLED_TEXT_COLOR,
                ),
                (row.left + 8, row.top + 6),
            )
            if not enabled:
                state, color = "desligada", DISABLED_TEXT_COLOR
            elif not render_pass.implemented:
                state, color = "por implementar", SELECTED_COLOR
            else:
                report = reports.get(render_pass.name)
                if report is not None and report.error:
                    state, color = "erro: {}".format(report.error), ERROR_TEXT_COLOR
                else:
                    milliseconds = report.milliseconds if report else 0.0
                    state, color = "{:.1f} ms".format(milliseconds), ON_COLOR
                    if getattr(render_pass, "has_debug_view", False):
                        state += "   Vista: {}".format(pipeline.debug_mode_name)
            # Leave room for the switch on the right.
            state = self._fit(state, row.width - 16 - _SWITCH_SIZE[0] - 8)
            screen.blit(
                self.small_font.render(state, True, color), (row.left + 8, row.top + 23)
            )
            self._draw_switch(screen, row, enabled)
            top += _ROW_HEIGHT
            if enabled:
                for setting in render_pass.settings():
                    self._draw_setting(screen, left, top, width, setting, mouse)
                    top += _SETTING_HEIGHT
                if render_pass.settings():
                    top += 6

        if pipeline.last_image_is_debug_view:
            lines = (
                "Imagem atual: G-buffer ({})".format(pipeline.debug_mode_name),
                "G: mudar a vista",
            )
        elif not pipeline.last_image_is_pipeline:
            lines = ("Imagem atual: pré-visualização", "(ModernGL), sem a pipeline.")
        else:
            lines = ()
        for line in lines:
            screen.blit(self.small_font.render(line, True, SUBTITLE_COLOR), (left, top + 4))
            top += 16

    def _fit(self, text: str, width: int) -> str:
        """``text`` cut short with "…" so it fits in ``width`` pixels."""
        if self.small_font.size(text)[0] <= width:
            return text
        while text and self.small_font.size(text + "…")[0] > width:
            text = text[:-1]
        return text + "…"

    def _draw_setting(self, screen, left: int, top: int, width: int, setting, mouse) -> None:
        text = "{}: {}".format(setting.label, setting.value())
        screen.blit(self.small_font.render(text, True, SUBTITLE_COLOR), (left + 16, top + 4))
        plus = pygame.Rect(left + width - 8 - _BUTTON_SIZE, top, _BUTTON_SIZE, _BUTTON_SIZE)
        minus = plus.move(-(_BUTTON_SIZE + 4), 0)
        for rect, label, action in ((minus, "-", setting.decrease), (plus, "+", setting.increase)):
            hovered = rect.collidepoint(mouse)
            pygame.draw.rect(
                screen, CARD_HOVER_COLOR if hovered else CARD_COLOR, rect, border_radius=4
            )
            glyph = self.body_font.render(label, True, TEXT_COLOR)
            screen.blit(glyph, glyph.get_rect(center=rect.center))
            self._buttons.append((rect, action))

    def _draw_switch(self, screen: pygame.Surface, row: pygame.Rect, on: bool) -> None:
        """Small on / off switch at the right of a row (knob right = on)."""
        draw_switch(screen, row.right - 8, row.centery, on)
