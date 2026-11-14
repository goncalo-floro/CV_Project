"""Application entry point."""

if __package__:
    from .ui.application import run
else:
    from ui.application import run


if __name__ == "__main__":
    run()
