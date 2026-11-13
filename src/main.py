import pygame


WINDOW_SIZE = (1100, 700)
WINDOW_TITLE = "Interior Design Simulator"
BACKGROUND_COLOR = (24, 28, 36)
TEXT_COLOR = (232, 236, 242)
SUBTITLE_COLOR = (165, 176, 191)


def main() -> None:
    pygame.init()
    try:
        screen = pygame.display.set_mode(WINDOW_SIZE, pygame.RESIZABLE)
        pygame.display.set_caption(WINDOW_TITLE)
        title_font = pygame.font.Font(None, 52)
        subtitle_font = pygame.font.Font(None, 26)
        clock = pygame.time.Clock()
        running = True

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False

            screen.fill(BACKGROUND_COLOR)
            center_x, center_y = screen.get_rect().center
            title = title_font.render(WINDOW_TITLE, True, TEXT_COLOR)
            subtitle = subtitle_font.render(
                "A preparacao da divisao comeca em room_input.",
                True,
                SUBTITLE_COLOR,
            )
            screen.blit(title, title.get_rect(center=(center_x, center_y - 24)))
            screen.blit(subtitle, subtitle.get_rect(center=(center_x, center_y + 24)))
            pygame.display.flip()
            clock.tick(60)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
