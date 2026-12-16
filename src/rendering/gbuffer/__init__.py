"""G-buffer of the deferred renderer: render targets, shaders, debug view.

Public API: import from here, not from the inner modules.

Like ``rendering.shadows``, this package has no pygame or ``ui`` imports:
the caller gives it a ``moderngl.Context``.

Shaders (``shaders/``):
  - ``gbuffer.vert`` / ``gbuffer.frag``: draw the scene into the G-buffer;
  - ``material.glsl``: the material uniforms (as in
    ``rendering.material.Material.bind``) and ``sample_surface``, pasted in
    front of ``gbuffer.frag`` (after ``rendering.shading_glsl.GLSL_SRGB``)
    and of any other shader that draws scene geometry;
  - ``fullscreen.vert`` + ``gbuffer_debug.frag``: show one attachment
    (:class:`GBufferDebugView`).

The pass that fills the G-buffer is ``rendering.gbuffer_pass.GBufferPass``.
"""

from ._resources import SHADER_DIR, load_shader
from .debug_view import MODES, GBufferDebugView
from .targets import ATTACHMENTS, GBuffer

__all__ = ["ATTACHMENTS", "GBuffer", "GBufferDebugView", "MODES", "SHADER_DIR", "load_shader"]
