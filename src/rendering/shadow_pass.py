"""Shadow-map pass, ready to replace the placeholder in ``pipeline.py``.

It is a :class:`rendering.pipeline.RenderPass`, so plugging it in is one
line in ``RenderPipeline.passes`` (``ShadowMapPass(ctx)`` instead of the
placeholder). The work is done by ``shadows.ShadowSystem``.

The pass does not produce an image: the shadow maps are a *side product*
that later passes (PBR shading, lux map) read through
``pass.system.bind(program)``. So ``run`` returns ``previous`` unchanged.
"""

from typing import Any, List, Protocol, Sequence

import moderngl

from .pipeline import RenderPass
from .shadows import ShadowCaster, ShadowSystem


class ShadowFrame(Protocol):
    """What this pass reads from the frame.

    Attributes:
        lights: ``SpotLight`` / ``PointLight`` objects.
        shadow_casters: Everything that blocks light, e.g.
            ``GpuScene.shadow_casters()``.

    Optional attribute ``casters_version`` (e.g. ``GpuScene.version``): with
    it, maps are redrawn only when something changed; without it, every frame.
    """

    lights: Sequence[Any]
    shadow_casters: Sequence[ShadowCaster]


class ShadowMapPass(RenderPass):
    """Keeps the shadow maps of the frame's lights up to date.

    Attributes:
        system: The ``ShadowSystem``. If the pass is disabled its maps are
            stale: readers should treat that as "no shadows".
    """

    name = "Shadow maps"
    implemented = True

    def __init__(self, ctx: moderngl.Context) -> None:
        super().__init__()
        self.system = ShadowSystem(ctx)

    @property
    def maps(self) -> List[Any]:
        """``maps[i]`` belongs to ``frame.lights[i]``."""
        return self.system.maps

    def run(self, frame: ShadowFrame, previous: Any) -> Any:
        self.system.update(
            frame.lights,
            frame.shadow_casters,
            getattr(frame, "casters_version", None),
        )
        return previous  # side product only

    def release(self) -> None:
        self.system.release()
