"""Legend of the lux map (colours, Em, min, max, U0, % >= 500 lx) with
- / + buttons for the work plane's height.

It adapts to the 3D view: the colour bar shrinks (labels that do not fit
are skipped), the text wraps, and when there is little height the text
goes, last lines first, so that it covers at most half of the view."""

from typing import Optional, Tuple

import pygame

from . import theme
from .theme import px

if __package__ and __package__.startswith("src."):
    from ..rendering.lux_map import LUX_BANDS, LUX_COLORS, TARGET_LX, LuxGrid
else:
    from rendering.lux_map import LUX_BANDS, LUX_COLORS, TARGET_LX, LuxGrid

SWATCH_EDGE = (78, 86, 100)  # near-black swatch on a dark box


def lux_text(value: float) -> str:
    return "{:,.0f}".format(value).replace(",", " ")


def decimal(value: float, places: int = 2) -> str:
    return "{:.{}f}".format(value, places).replace(".", ",")


class LuxLegend:
    """Draws the legend and remembers its - / + buttons."""

    def __init__(self) -> None:
        self.minus_rect: Optional[pygame.Rect] = None
        self.plus_rect: Optional[pygame.Rect] = None

    def button_at(self, pos: Tuple[int, int]) -> int:
        """-1 for the "-" button, +1 for "+", 0 elsewhere."""
        if self.minus_rect is not None and self.minus_rect.collidepoint(pos):
            return -1
        if self.plus_rect is not None and self.plus_rect.collidepoint(pos):
            return 1
        return 0

    def hide(self) -> None:
        self.minus_rect = self.plus_rect = None

    def draw(self, screen: pygame.Surface, area: pygame.Rect, grid: LuxGrid) -> None:
        """Draw in the bottom left corner of ``area``."""
        paragraphs = [
            (
                "Média {} lx · Mín {} · Máx {}".format(
                    lux_text(grid.average), lux_text(grid.minimum), lux_text(grid.maximum)
                ),
                theme.TEXT_COLOR,
            ),
            (
                "U0 = {} · ≥ {} lx em {} % da sala".format(
                    decimal(grid.uniformity),
                    lux_text(TARGET_LX),
                    lux_text(grid.share_at_target * 100),
                ),
                theme.TEXT_COLOR,
            ),
        ]
        if grid.unshadowed:
            paragraphs.append(
                (
                    "{} luz(es) sem sombra: lux a mais".format(grid.unshadowed),
                    theme.HIGHLIGHT_COLOR,
                )
            )
        paragraphs.append(
            (
                "Direta + {} lx refletidos (estimativa, ρ médio {})".format(
                    lux_text(grid.indirect), decimal(grid.reflectance)
                ),
                theme.MUTED_COLOR,
            )
        )

        padding, margin = px(12), px(12)
        width = min(px(420), area.width - 2 * margin)
        inner = width - 2 * padding
        if inner < px(120):  # no room for the title and its buttons
            self.hide()
            return
        lines = [
            (line, color)
            for content, color in paragraphs
            for line in theme.wrap(content, "small", inner)
        ]
        line_height = theme.font("small").get_linesize()
        title_height, bar_height = px(30), px(14)
        fixed = 2 * padding + title_height + bar_height + px(2) + line_height
        room_for = (area.height // 2 - fixed - px(6)) // line_height
        lines = lines[: max(0, room_for)]
        height = fixed + (px(6) + line_height * len(lines) if lines else 0)
        if height > area.height - 2 * margin:
            self.hide()
            return
        box = pygame.Rect(area.left + margin, area.bottom - margin - height, width, height)
        theme.box(screen, box, theme.OVERLAY_COLOR, 10)

        left, top = box.left + padding, box.top + padding
        centre_y = top + px(11)
        self.minus_rect, self.plus_rect = theme.step_buttons(
            screen, box.right - padding, centre_y
        )
        title = "Plano a {} m".format(decimal(grid.plane_height))
        theme.text(screen, title, "heading", theme.TEXT_COLOR, midleft=(left, centre_y))
        top += title_height

        # First band: 0 lx; second: from 1 lx up to its limit.
        labels = (
            ["0", "<{}".format(int(LUX_BANDS[1]))]
            + [str(int(limit)) for limit in LUX_BANDS[1:-1]]
            + ["≥{}".format(int(LUX_BANDS[-1]))]
        )
        count = len(LUX_COLORS)
        widest = max(theme.font("small").size(label)[0] for label in labels)
        # Label every n-th band, counted from the last one (the target).
        every = next(
            (n for n in range(1, count) if inner / count * n >= widest + px(4)), count
        )
        for index, (color, label) in enumerate(zip(LUX_COLORS, labels)):
            start = left + inner * index // count
            end = left + inner * (index + 1) // count
            swatch = pygame.Rect(start, top, max(1, end - start - 2), bar_height)
            pygame.draw.rect(screen, color, swatch)
            pygame.draw.rect(screen, SWATCH_EDGE, swatch, 1)
            if (count - 1 - index) % every == 0:
                theme.text(
                    screen, label, "small", theme.MUTED_COLOR,
                    midtop=(swatch.centerx, swatch.bottom + px(2)),
                )
        top += bar_height + px(2) + line_height + px(6)

        for line, color in lines:
            theme.text(screen, line, "small", color, topleft=(left, top))
            top += line_height
