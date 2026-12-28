"""Shadow-map pass of the render pipeline (``pipeline.RenderPipeline``).

The pass does not produce an image: the shadow maps are a *side product*
that later passes (PBR shading, lux map, the provisional
``direct_light_pass``) read through ``pass.system.bind(program)``. So
``run`` returns ``previous`` unchanged.

What it reads from the frame (see docs/sombras/integracao.md):

* ``lights``: ``SpotLight`` / ``PointLight`` objects. Optional: while the
  scene has no luminaires the pass does nothing.
* ``daylight``: optional; its ``sun`` gets a shadow map too.
* the geometry, in one of two ways:
  - ``shadow_casters`` (+ optional ``casters_version``) when the caller
    has its own casters (the shadow sandbox);
  - otherwise ``room`` + ``furniture`` (the application's ``Frame``): the
    pass keeps a :class:`rendering.gpu_scene.GpuScene` in sync with them,
    which later passes can reuse through :meth:`ShadowMapPass.scene_for`.
"""

from typing import Any, List, Optional, Sequence

import moderngl

from .gpu_scene import GpuScene
from .pipeline import RenderPass
from .shadows import ShadowSystem


# In first person, while a door moves: lamps' maps redrawn per frame. The
# others are a few frames behind, which cannot be seen.
MAX_REDRAWS_PER_FRAME = 3


class ShadowMapPass(RenderPass):
    """Keeps the shadow maps of the frame's lights up to date.

    Attributes:
        system: The ``ShadowSystem`` (None until the first run with a
            context). If the pass is disabled its maps are stale: readers
            must treat that as "no shadows".
        gpu_scene: The room and furniture on the GPU, built from the frame
            (None until needed).
    """

    name = "Shadow maps"
    implemented = True

    def __init__(self, ctx: Optional[moderngl.Context] = None) -> None:
        super().__init__()
        self.ctx = ctx
        self.system: Optional[ShadowSystem] = None
        self.gpu_scene: Optional[GpuScene] = None
        self._walking = False  # the last frame was a first-person one
        if ctx is not None:
            self.system = ShadowSystem(ctx)

    @property
    def maps(self) -> List[Any]:
        """``maps[i]`` belongs to ``frame.lights[i]``."""
        return self.system.maps if self.system is not None else []

    def system_for(self, ctx: moderngl.Context) -> ShadowSystem:
        """The ShadowSystem, created on first use with the frame's context."""
        if self.system is None:
            self.ctx = ctx
            self.system = ShadowSystem(ctx)
        return self.system

    def scene_for(self, frame: Any) -> GpuScene:
        """The GpuScene of ``frame.room``, with ``frame.furniture`` and
        ``frame.doors`` synced.

        A new room (another file opened) gets a new GpuScene, and every map
        is redrawn: the new scene's version starts again from 0."""
        ctx = self.ctx if self.ctx is not None else frame.context
        if self.gpu_scene is None or self.gpu_scene.room is not frame.room:
            if self.gpu_scene is not None:
                self.gpu_scene.release()
            self.gpu_scene = GpuScene(ctx, frame.room, ceiling=True)
            if self.system is not None:
                self.system.invalidate()
        self.gpu_scene.sync_furniture(frame.furniture)
        self.gpu_scene.sync_doors(getattr(frame, "doors", None))
        return self.gpu_scene

    def run(self, frame: Any, previous: Any) -> Any:
        ctx = self.ctx if self.ctx is not None else getattr(frame, "context", None)
        lights: Sequence[Any] = list(getattr(frame, "lights", None) or ())
        sun = getattr(getattr(frame, "daylight", None), "sun", None)
        if ctx is None or (not lights and sun is None):
            return previous  # no window, or no light at all: nothing to do
        system = self.system_for(ctx)
        ctx.scissor = None  # draw the whole map whatever the UI left set

        casters = getattr(frame, "shadow_casters", None)
        version = getattr(frame, "casters_version", None)
        if casters is None:
            scene = self.scene_for(frame)
            casters, version = scene.shadow_casters(), scene.version
        # Every map at once for the editor's lux map, which keeps its result,
        # and for the first image after it (there, every door was open).
        walking = getattr(frame, "doors", None) is not None
        limit = MAX_REDRAWS_PER_FRAME if walking and self._walking else None
        self._walking = walking
        system.update(lights, casters, version, sun, limit)
        return previous  # side product only

    def release(self) -> None:
        if self.system is not None:
            self.system.release()
            self.system = None
        if self.gpu_scene is not None:
            self.gpu_scene.release()
            self.gpu_scene = None
