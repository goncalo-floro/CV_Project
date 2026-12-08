"""Access to the GLSL files that ship with the G-buffer module.

Same layout as ``rendering.shadows``: the shaders live next to the Python
code (``shaders/``), so whoever imports the module does not need to know
where the files are.
"""

from pathlib import Path

SHADER_DIR = Path(__file__).resolve().parent / "shaders"


def load_shader(name: str) -> str:
    """Return the source code of ``shaders/<name>`` as a string."""
    return (SHADER_DIR / name).read_text(encoding="utf-8")
