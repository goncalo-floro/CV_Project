"""Shared OpenGL context for the GPU passes.

The renderer draws offscreen: a moderngl *standalone* context (no window)
renders into its own framebuffers and the final image is read back and
blitted into the Pygame window, so the Pygame UI stays as it is.

:meth:`GLContext.get` creates the context lazily, once, and caches the
shader programs (``shaders/<name>.vert`` + ``shaders/<name>.frag``). When no
OpenGL 3.3 context can be created it raises :class:`GLUnavailable`; the
callers catch it, show the message and fall back to the Pygame preview.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional

import numpy as np

if TYPE_CHECKING:
    import moderngl

SHADER_DIR = Path(__file__).resolve().parent / "shaders"
GL_VERSION = 330


class GLUnavailable(RuntimeError):
    """No usable OpenGL context (missing driver, moderngl, headless...)."""


def _create_context() -> "moderngl.Context":
    try:
        import moderngl
    except ImportError as exc:  # dependency missing
        raise GLUnavailable(f"moderngl não instalado: {exc}") from exc

    try:
        return moderngl.create_standalone_context(require=GL_VERSION)
    except Exception as exc:  # noqa: BLE001 - glcontext raises plain Exception
        first_error = exc

    # Without a display (or with a broken GLX setup), EGL usually still works.
    if sys.platform.startswith("linux"):
        try:
            return moderngl.create_standalone_context(
                require=GL_VERSION, backend="egl"
            )
        except Exception as exc:  # noqa: BLE001
            raise GLUnavailable(
                f"sem contexto OpenGL {GL_VERSION // 100}.{GL_VERSION // 10 % 10}: "
                f"{first_error}; EGL: {exc}"
            ) from exc
    raise GLUnavailable(f"sem contexto OpenGL: {first_error}") from first_error


class GLContext:
    """Lazy singleton holding the moderngl context and its programs."""

    _instance: Optional["GLContext"] = None

    def __init__(self, ctx: "moderngl.Context") -> None:
        self.ctx = ctx
        self._programs: Dict[str, "moderngl.Program"] = {}

    @classmethod
    def get(cls) -> "GLContext":
        """The shared context, created on first use.

        Raises :class:`GLUnavailable` if it cannot be created; the failure
        is not cached, so a later call tries again.
        """
        if cls._instance is None:
            cls._instance = cls(_create_context())
        return cls._instance

    @property
    def renderer(self) -> str:
        """Human-readable GPU / driver name (for the UI and logs)."""
        info = self.ctx.info
        return f"{info.get('GL_RENDERER', '?')} ({info.get('GL_VERSION', '?')})"

    def program(
        self, name: str, vertex: Optional[str] = None
    ) -> "moderngl.Program":
        """Compile (once) and return the program ``shaders/<name>.{vert,frag}``.

        ``vertex`` names a different vertex shader, so full-screen passes
        can share ``fullscreen.vert``; the cache key is the pair.
        """
        vert_name = vertex or name
        key = f"{vert_name}+{name}"
        prog = self._programs.get(key)
        if prog is None:
            prog = self.ctx.program(
                vertex_shader=_read_shader(f"{vert_name}.vert"),
                fragment_shader=_read_shader(f"{name}.frag"),
            )
            self._programs[key] = prog
        return prog

    def release(self) -> None:
        """Free every program and the context (end of the application)."""
        for prog in self._programs.values():
            prog.release()
        self._programs.clear()
        self.ctx.release()
        if GLContext._instance is self:
            GLContext._instance = None


def _read_shader(filename: str) -> str:
    path = SHADER_DIR / filename
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(f"shader em falta: {path}") from exc


def mat4_bytes(m: np.ndarray) -> bytes:
    """Bytes of a 4x4 matrix for a GLSL ``mat4`` uniform.

    The project's matrices (``FirstPersonCamera.view_matrix`` /
    ``projection_matrix``) are math row-major (``clip = M @ p``), while
    GLSL reads uniforms column-major, so the matrix is transposed.
    """
    return np.ascontiguousarray(np.asarray(m).T, dtype="f4").tobytes()


def mat3_bytes(m: np.ndarray) -> bytes:
    """Bytes of a 3x3 matrix (e.g. the normal matrix) for a GLSL ``mat3``."""
    return np.ascontiguousarray(np.asarray(m)[:3, :3].T, dtype="f4").tobytes()
