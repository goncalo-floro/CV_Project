"""Access to the GLSL files that ship with the shadow module.

The shaders live next to the Python code (``shaders/``) so the module is
self-contained: whoever imports it does not need to know where the files are.
"""

from pathlib import Path

SHADER_DIR = Path(__file__).resolve().parent / "shaders"


def load_shader(name: str) -> str:
    """Return the source code of ``shaders/<name>`` as a string."""
    return (SHADER_DIR / name).read_text(encoding="utf-8")


def glsl_library() -> str:
    """GLSL functions that answer "is this point lit?" (spot_shadow, ...).

    GLSL 330 has no #include, so a shader that wants shadows pastes this text
    right after its own ``#version`` line. The text itself has no #version.
    """
    return load_shader("shadow_sampling.glsl")


def glsl_system_library() -> str:
    """The library for shaders fed by ShadowSystem.bind(): glsl_library() plus
    its uniforms, spot_visibility() and point_visibility()."""
    return glsl_library() + "\n" + load_shader("shadow_system.glsl")
