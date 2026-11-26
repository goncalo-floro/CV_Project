"""Side panel shown in first-person mode: the stages of the render pipeline.

Each pass of ``rendering.pipeline.RenderPipeline`` is listed in order with
its state ("por implementar" for the placeholders) and the time it took in
the last frame. While no pass produces an image, a note says the view is
the Pygame preview.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pygame

from .sidebar import (
    CARD_COLOR,
    SELECTED_COLOR,
    SIDEBAR_COLOR,
    SUBTITLE_COLOR,
    TEXT_COLOR,
)

if TYPE_CHECKING:
    from src.rendering.pipeline import RenderPipeline


DONE_COLOR = (90, 200, 120)
_PADDING = 12
_ROW_HEIGHT = 46


class PipelinePanel:
    """Draws the list of pipeline passes."""

    def __init__(self) -> None:
        self.title_font = pygame.font.Font(None, 24)
        self.body_font = pygame.font.Font(None, 19)
        self.small_font = pygame.font.Font(None, 16)

    def draw(
        self, screen: pygame.Surface, rect: pygame.Rect, pipeline: RenderPipeline
    ) -> None:
        pygame.draw.rect(screen, SIDEBAR_COLOR, rect, border_radius=12)
        left = rect.left + _PADDING
        width = rect.width - 2 * _PADDING
        screen.blit(
            self.title_font.render("Pipeline", True, TEXT_COLOR), (left, rect.top + 14)
        )

        top = rect.top + 42
        for number, report in enumerate(pipeline.last_reports, start=1):
            row = pygame.Rect(left, top, width, _ROW_HEIGHT - 6)
            pygame.draw.rect(screen, CARD_COLOR, row, border_radius=6)
            screen.blit(
                self.body_font.render(
                    "{}. {}".format(number, report.name), True, TEXT_COLOR
                ),
                (row.left + 8, row.top + 6),
            )
            if report.implemented:
                state, color = "{:.1f} ms".format(report.milliseconds), DONE_COLOR
            else:
                state, color = "por implementar", SELECTED_COLOR
            screen.blit(
                self.small_font.render(state, True, color), (row.left + 8, row.top + 23)
            )
            top += _ROW_HEIGHT

        if not any(report.implemented for report in pipeline.last_reports):
            for line in ("Imagem atual: pré-visualização", "(Pygame), sem a pipeline."):
                screen.blit(
                    self.small_font.render(line, True, SUBTITLE_COLOR), (left, top + 4)
                )
                top += 16
