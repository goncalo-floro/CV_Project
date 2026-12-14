"""Legend of the lux map (colours, Em, min, max, U0, % >= 500 lx) with
- / + buttons for the work plane's height."""

from typing import Optional, Tuple

import pygame

if __package__ and __package__.startswith("src."):
    from ..rendering.lux_map import LUX_BANDS, LUX_COLORS, TARGET_LX, LuxGrid
else:
    from rendering.lux_map import LUX_BANDS, LUX_COLORS, TARGET_LX, LuxGrid

BOX_COLOR = (16, 19, 26, 215)
TEXT_COLOR = (232, 236, 242)
SUBTITLE_COLOR = (165, 176, 191)
WARNING_COLOR = (238, 190, 92)
BUTTON_COLOR = (44, 51, 64)
BUTTON_HOVER_COLOR = (56, 65, 82)
SWATCH_WIDTH = 38
SWATCH_EDGE = (78, 86, 100)  # near-black swatch on a dark box
PADDING = 10


def lux_text(value: float) -> str:
    return "{:,.0f}".format(value).replace(",", " ")


def decimal(value: float, places: int = 2) -> str:
    return "{:.{}f}".format(value, places).replace(".", ",")


class LuxLegend:
    """Draws the legend and remembers its - / + buttons."""

    def __init__(self) -> None:
        self.title_font = pygame.font.Font(None, 21)
        self.body_font = pygame.font.Font(None, 18)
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
        width = SWATCH_WIDTH * len(LUX_COLORS) + 2 * PADDING
        lines = [
            (
                "Média {} lx   Mín {}   Máx {}".format(
                    lux_text(grid.average), lux_text(grid.minimum), lux_text(grid.maximum)
                ),
                TEXT_COLOR,
            ),
            (
                # Pygame's font has no subscript 0.
                "U0 = {}   ≥ {} lx em {} % da sala".format(
                    decimal(grid.uniformity),
                    lux_text(TARGET_LX),
                    lux_text(grid.share_at_target * 100),
                ),
                TEXT_COLOR,
            ),
        ]
        if grid.unshadowed:
            lines.append(
                (
                    "{} luz(es) sem sombra: lux a mais".format(grid.unshadowed),
                    WARNING_COLOR,
                )
            )
        lines.append(
            (
                "Direta + {} lx refletidos (estimativa, ρ médio {})".format(
                    lux_text(grid.indirect), decimal(grid.reflectance)
                ),
                SUBTITLE_COLOR,
            )
        )

        text_width = max(self.body_font.size(text)[0] for text, _ in lines)
        width = max(width, text_width + 2 * PADDING)
        line_height = self.body_font.get_linesize()
        height =PADDING + 24 + 16 + 16 + 6 + line_height * len(lines) + PADDING
        box = pygame.Rect(area.left + 12, area.bottom - 12 - height, width, height)
        if box.top < area.top or box.right > area.right:
            self.hide()
            return
        pygame.draw.rect(screen, BOX_COLOR, box, border_radius=8)

        top = box.top + PADDING
        title = self.title_font.render(
            "Plano a {} m".format(decimal(grid.plane_height)), True, TEXT_COLOR
        )
        screen.blit(title, (box.left + PADDING, top + 3))
        self.plus_rect = pygame.Rect(box.right - PADDING - 22, top, 22, 20)
        self.minus_rect = pygame.Rect(self.plus_rect.left - 26, top, 22, 20)
        self._button(screen, self.minus_rect, "−")
        self._button(screen, self.plus_rect, "+")
        top += 24

        # First band: 0 lx; second: from 1 lx up to its limit.
        labels = (
            ["0", "< {}".format(int(LUX_BANDS[1]))]
            + [str(int(limit)) for limit in LUX_BANDS[1:-1]]
            + ["≥ {}".format(int(LUX_BANDS[-1]))]
        )
        for index, (color, label) in enumerate(zip(LUX_COLORS, labels)):
            swatch = pygame.Rect(box.left + PADDING + index * SWATCH_WIDTH, top, SWATCH_WIDTH - 2, 14)
            pygame.draw.rect(screen, color, swatch)
            pygame.draw.rect(screen, SWATCH_EDGE, swatch, 1)
            text = self.body_font.render(label, True, SUBTITLE_COLOR)
            screen.blit(text, text.get_rect(midtop=(swatch.centerx, swatch.bottom + 2)))
        top += 16 + 16 + 6

        for text, color in lines:
            screen.blit(self.body_font.render(text, True, color), (box.left + PADDING, top))
            top += line_height

    def _button(self, screen: pygame.Surface, rect: pygame.Rect, label: str) -> None:
        hovered = rect.collidepoint(pygame.mouse.get_pos())
        pygame.draw.rect(screen, BUTTON_HOVER_COLOR if hovered else BUTTON_COLOR, rect, border_radius=5)
        image = self.body_font.render(label, True, TEXT_COLOR)
        screen.blit(image, image.get_rect(center=rect.center))
