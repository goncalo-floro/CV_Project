"""Shadow-map pass, ready to replace the placeholder in ``pipeline.py``.

It is a :class:`rendering.pipeline.RenderPass`, so plugging it in is one
line in ``RenderPipeline.passes`` (``ShadowMapPass(ctx)`` instead of the
placeholder). What the rest of the pipeline must provide is written down
in :class:`ShadowFrame` and in docs/sombras/integracao.md.

The pass does not produce an image: the shadow maps are a *side product*
that later passes (PBR shading, lux map) read from :attr:`maps`. So
``run`` returns ``previous`` unchanged, and the chain of images is not
interrupted.
"""

from typing import Any, List, Protocol, Sequence

import moderngl

from .pipeline import RenderPass
from .shadows import ShadowCaster, SpotLight, SpotShadowMap
from .shadows.shadow_map import DEFAULT_RESOLUTION


class ShadowFrame(Protocol):
    """What this pass reads from the frame.

    ``pipeline.Frame`` needs these two fields for the pass to work (a
    one-line change each, for the pipeline's owner):

    Attributes:
        lights: The spot lights that cast shadows, in a fixed order (map i
            belongs to light i).
        shadow_casters: Everything that blocks light, e.g.
            ``GpuScene.shadow_casters()``.
    """

    lights: Sequence[SpotLight]
    shadow_casters: Sequence[ShadowCaster]


class ShadowMapPass(RenderPass):
    """Renders one :class:`SpotShadowMap` per light.

    Attributes:
        maps: ``maps[i]`` is the shadow map of ``frame.lights[i]`` after the
            last :meth:`run`. Empty until the first run. If the pass is
            disabled the maps are stale: readers should treat a disabled
            pass as "no shadows" (visibility 1).
    """

    name = "Shadow maps"
    implemented = True

    def __init__(self, ctx: moderngl.Context, resolution: int = DEFAULT_RESOLUTION) -> None:
        super().__init__()
        self.ctx = ctx
        self.resolution = resolution
        self.maps: List[SpotShadowMap] = []

    def run(self, frame: ShadowFrame, previous: Any) -> Any:
        lights = list(frame.lights)
        self._match_light_count(len(lights))
        casters = list(frame.shadow_casters)
        for shadow_map, light in zip(self.maps, lights):
            shadow_map.render(light, casters)
        return previous  # side product only: the maps live in self.maps

    def release(self) -> None:
        for shadow_map in self.maps:
            shadow_map.release()
        self.maps.clear()

    def _match_light_count(self, count: int) -> None:
        """One map per light: create the missing ones, free the extra ones."""
        while len(self.maps) < count:
            self.maps.append(SpotShadowMap(self.ctx, self.resolution))
        while len(self.maps) > count:
            self.maps.pop().release()
