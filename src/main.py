"""Application entry point.

Run it with ``python src/main.py`` (or ``python -m src.main`` from the
project folder); it simply opens the main window (see ``ui.application``).
"""

# With ``python -m src.main`` this file is part of the ``src`` package and
# needs a relative import; with ``python src/main.py`` it is a plain script
# and ``src/`` is on the import path, so ``ui`` is imported directly.
if __package__:
    from .ui.application import run
else:
    from ui.application import run


if __name__ == "__main__":
    run()
