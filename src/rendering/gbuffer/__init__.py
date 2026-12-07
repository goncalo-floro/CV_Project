"""G-buffer of the deferred renderer: render targets, shaders, debug view.

Public API: import from here, not from the inner modules.

Like ``rendering.shadows``, this package has no pygame or ``ui`` imports:
the caller gives it a ``moderngl.Context``.

Shaders (``shaders/``):
  - ``gbuffer.vert`` / ``gbuffer.frag``: draw the scene into the G-buffer
    (uniforms and texture units as in ``rendering.material.Material.bind``);
  - ``fullscreen.vert`` + ``gbuffer_debug.frag``: show one attachment
    (:class:`GBufferDebugView`).

The pass that fills the G-buffer is ``rendering.gbuffer_pass.GBufferPass``.
"""

from ._resources import SHADER_DIR, load_shader
from .debug_view import MODES, GBufferDebugView
from .targets import ATTACHMENTS, GBuffer

__all__ = ["ATTACHMENTS", "GBuffer", "GBufferDebugView", "MODES", "SHADER_DIR", "load_shader"]
