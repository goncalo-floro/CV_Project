"""Side panel shown in first-person mode: the stages of the render pipeline.

Each pass of ``rendering.pipeline.RenderPipeline`` is listed in order with
an on / off switch (click the row to toggle it), its state ("por
implementar" for the placeholders, "desligada" when switched off) and,
once implemented, the time it took in the last frame, or its error in red
if it failed. The G-buffer row also names the attachment shown (key G).
Under a pass, each of its ``settings()`` gets a line with "-" / "+".
Below the list, a note says what the view shows: the G-buffer debug view,
or the simple ModernGL preview when the pipeline produced no image. When
all this does not fit, it scrolls with the mouse wheel.
At the bottom, a button switches every light on / off.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, List, Optional, Sequence, Tuple

import pygame

from . import theme
from .sidebar import draw_all_lights_button
from .theme import px

if TYPE_CHECKING:
    from src.rendering.pipeline import RenderPipeline


class PipelinePanel:
    """Draws the list of pipeline passes and remembers where each row is."""

    def __init__(self) -> None:
        self.scroll = 0  # pixels the list is scrolled down
        self._list_rect = pygame.Rect(0, 0, 0, 0)
        self._rows: List[Tuple[pygame.Rect, int]] = []  # (row, pass index)
        self._buttons: List[Tuple[pygame.Rect, Callable[[], None]]] = []
        self._all_lights_rect: Optional[pygame.Rect] = None

    def hide(self) -> None:
        """Forget the clickable areas (the panel is not on screen)."""
        self._rows = []
        self._buttons = []
        self._all_lights_rect = None

    def all_lights_button_at(self, pos: Tuple[int, int]) -> bool:
        """Whether ``pos`` is on the button that switches every light."""
        return self._all_lights_rect is not None and self._all_lights_rect.collidepoint(pos)

    def button_at(self, pos: Tuple[int, int]) -> Optional[Callable[[], None]]:
        """What the "-" / "+" button under ``pos`` does, if there is one."""
        if not self._list_rect.collidepoint(pos):
            return None
        return next((action for rect, action in self._buttons if rect.collidepoint(pos)), None)

    def pass_at(self, pos: Tuple[int, int]) -> Optional[int]:
        """Index of the pass whose row is under ``pos``, if any."""
        if not self._list_rect.collidepoint(pos):
            return None
        return next((index for rect, index in self._rows if rect.collidepoint(pos)), None)

    def scroll_by(self, steps: int) -> None:
        """Scroll the list (wheel up = positive); limited in draw()."""
        self.scroll = max(0, self.scroll - steps * px(46))

    def draw(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        pipeline: RenderPipeline,
        lights: Sequence[Any] = (),
    ) -> None:
        """``lights``: the room's ``PlacedLight`` objects."""
        theme.box(screen, rect, theme.SURFACE_COLOR, 12)
        padding = px(12)
        self._all_lights_rect = draw_all_lights_button(
            screen, rect, theme.font("body"), lights
        )
        bottom = rect.bottom - padding
        if self._all_lights_rect is not None:
            bottom = self._all_lights_rect.top - padding
        theme.text(
            screen, "Pipeline", "heading", theme.TEXT_COLOR,
            midleft=(rect.left + padding, rect.top + px(22)),
        )

        list_top = rect.top + px(42)
        area = pygame.Rect(
            rect.left + padding, list_top, rect.width - 2 * padding, max(0, bottom - list_top)
        )
        self._list_rect = area
        content = self._content_height(pipeline)
        overflow = max(0, content - area.height)
        self.scroll = max(0, min(self.scroll, overflow))
        width = area.width - (px(8) if overflow else 0)

        previous_clip = screen.get_clip()
        screen.set_clip(area.clip(previous_clip))
        self._draw_list(screen, area, width, pipeline)
        screen.set_clip(previous_clip)
        theme.scrollbar(screen, area, content, self.scroll)

    def _content_height(self, pipeline: RenderPipeline) -> int:
        """Height of everything :meth:`_draw_list` draws."""
        height = 0
        for render_pass in pipeline.passes:
            height += px(44) + px(6)
            settings = render_pass.settings() if render_pass.enabled else ()
            if settings:
                height += len(settings) * px(26) + px(6)
        return height + len(_image_note(pipeline)) * theme.font("small").get_linesize()

    def _draw_list(
        self,
        screen: pygame.Surface,
        area: pygame.Rect,
        width: int,
        pipeline: RenderPipeline,
    ) -> None:
        reports = {report.name: report for report in pipeline.last_reports}
        left, top = area.left, area.top - self.scroll
        self._rows = []
        self._buttons = []
        for index, render_pass in enumerate(pipeline.passes):
            row = pygame.Rect(left, top, width, px(44))
            self._rows.append((row, index))
            over = theme.hovered(row, area)
            theme.box(screen, row, theme.CARD_HOVER_COLOR if over else theme.CARD_COLOR, 8)
            enabled = render_pass.enabled
            if not enabled:
                state, color = "desligada", theme.DISABLED_COLOR
            elif not render_pass.implemented:
                state, color = "por implementar", theme.HIGHLIGHT_COLOR
            else:
                report = reports.get(render_pass.name)
                if report is not None and report.error:
                    state, color = "erro: {}".format(report.error), theme.ERROR_TEXT_COLOR
                else:
                    milliseconds = report.milliseconds if report else 0.0
                    state, color = "{:.1f} ms".format(milliseconds), theme.ON_COLOR
                    if getattr(render_pass, "has_debug_view", False):
                        state += "   Vista: {}".format(pipeline.debug_mode_name)
            # Leave room for the switch on the right.
            text_left = row.left + px(10)
            text_width = row.width - px(10) - px(30) - px(16)
            name = "{}. {}".format(index + 1, render_pass.name)
            theme.text(
                screen, theme.fit(name, "body", text_width), "body",
                theme.TEXT_COLOR if enabled else theme.DISABLED_COLOR,
                midleft=(text_left, row.top + px(14)),
            )
            theme.text(
                screen, theme.fit(state, "small", text_width), "small", color,
                midleft=(text_left, row.top + px(31)),
            )
            theme.switch(screen, row.right - px(8), row.centery, enabled)
            top += px(44) + px(6)

            settings = render_pass.settings() if enabled else ()
            for setting in settings:
                centre_y = top + px(11)
                minus, plus = theme.step_buttons(
                    screen, left + width - px(8), centre_y, clip=area
                )
                self._buttons += [(minus, setting.decrease), (plus, setting.increase)]
                content = "{}: {}".format(setting.label, setting.value())
                theme.text(
                    screen,
                    theme.fit(content, "small", minus.left - text_left - px(6)),
                    "small", theme.MUTED_COLOR, midleft=(text_left, centre_y),
                )
                top += px(26)
            if settings:
                top += px(6)

        for line in _image_note(pipeline):
            theme.text(
                screen, theme.fit(line, "small", width), "small", theme.MUTED_COLOR,
                topleft=(left, top),
            )
            top += theme.font("small").get_linesize()


def _image_note(pipeline: RenderPipeline) -> Tuple[str, ...]:
    """What the view shows, when it is not the pipeline's final image."""
    if pipeline.last_image_is_debug_view:
        return (
            "Imagem atual: G-buffer ({})".format(pipeline.debug_mode_name),
            "G: mudar a vista",
        )
    if not pipeline.last_image_is_pipeline:
        return ("Imagem atual: pré-visualização", "(ModernGL), sem a pipeline.")
    return ()
