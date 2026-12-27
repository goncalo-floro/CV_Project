"""Rendering pipeline of the first-person view.

The plan (see the project presentation) is a deferred renderer:

1. :class:`ShadowMapPass`: render the scene depth from every lamp, so
   the shading can tell which points each lamp can see.
2. :class:`GBufferPass`: render the scene once from the camera, storing per
   pixel its position, normal and PBR material (base colour, metallic,
   roughness) instead of a final colour.
   :class:`LuminairePass` then adds the luminaires' 3D models to it.
3. :class:`PBRShadingPass`: light every pixel of the G-buffer with every
   lamp (lumens, Kelvin), with the glTF metallic-roughness model and the
   shadow maps.
4. :class:`TransparentPass`: a forward pass that draws the see-through
   surfaces (window glass, glass tabletops), lit the same way, blended over
   the PBR image (they cannot go into the G-buffer).

The lux map (:class:`LuxMapPass`, illuminance as a colour map) is not one
of these passes: it only matters in the editor, so the first-person view
does not run it. The pipeline keeps it in :attr:`RenderPipeline.lux_pass`
(sharing the shadow pass), and the editor runs it with
``rendering.lux_map.update_lux``.

A pass that is not implemented yet hands the previous output on
unchanged (:meth:`RenderPass.run`). Each pass can be switched off
(``enabled``), e.g. to compare the image with and without shadows: a
disabled pass is skipped and the next one receives the previous output
unchanged.

Implemented so far: the shadow maps (``rendering.shadow_pass``, which need
lights in the frame, ``Frame.lights``), the G-buffer
(``rendering.gbuffer_pass``), the PBR shading (``rendering.pbr_pass``) and
the transparent surfaces (``rendering.transparent_pass``).
When the passes end with a G-buffer instead of an image, the pipeline's
image is one attachment of it, chosen with
:meth:`RenderPipeline.cycle_debug_mode` (``rendering.gbuffer.GBufferDebugView``).
The provisional direct-light image (``rendering.direct_light_pass``) is
kept in the code but no longer part of the pipeline.

The pipeline runs every frame in first-person mode, so the structure is in
place. The window is an OpenGL window and every pass gets its ModernGL
context (``Frame.context``), so the passes draw on the GPU with the same
context as the rest of the application. When the last pass returns a
``moderngl.Texture``, it is shown in the view; while there is none (e.g.
the G-buffer pass is switched off), the view shows the simple preview drawn
by ``ui.gl_view``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from struct import unpack
from time import perf_counter
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import moderngl

    from src.room_input.models import RoomPlan
    from src.scene.furniture import PlacedFurniture
    from src.ui.first_person import FirstPersonCamera


@dataclass
class Frame:
    """Everything a pass needs to render one frame."""

    room: RoomPlan
    furniture: Sequence[PlacedFurniture]
    camera: FirstPersonCamera
    size: Tuple[int, int]  # output image size in pixels
    # The window's ModernGL context (``None`` when running without a window).
    context: Optional[moderngl.Context] = None
    lights: Sequence[Any] = ()  # only the ones that are on
    # Every light as placed (scene.luminaires.PlacedLight), on or off, to
    # draw their 3D models.
    luminaires: Sequence[Any] = ()
    # Sun and sky (``rendering.daylight.Daylight``); ``None``: lamps only.
    daylight: Optional[Any] = None
    # How open each door between rooms is, -1 to 1 (``scene.doors``);
    # ``None``: all open, as the editor draws them.
    doors: Optional[Sequence[float]] = None


@dataclass
class PassSetting:
    """A value of a pass the panel shows with "-" / "+" buttons."""

    label: str
    value: Callable[[], str]
    decrease: Callable[[], None]
    increase: Callable[[], None]


class RenderPass:
    """One stage of the pipeline.

    ``run`` receives the frame and the output of the previous pass and
    returns its own output (e.g. a ``moderngl.Texture``). Subclasses that
    are not implemented yet keep this default, which hands the previous
    output on (so a placeholder does not erase an earlier pass's image).
    """

    name = "?"
    implemented = False

    def __init__(self) -> None:
        self.enabled = True

    def run(self, frame: Frame, previous: Any) -> Any:
        return previous

    def settings(self) -> List[PassSetting]:
        return []


@dataclass
class PassReport:
    """What happened to one pass in the last frame."""

    name: str
    implemented: bool
    enabled: bool
    milliseconds: float  # 0 when the pass was skipped
    error: Optional[str] = None  # why the pass could not run, if it failed


def _default_passes() -> List[RenderPass]:
    """The pipeline's passes, in order. Imported here, not at the top,
    because those modules import :class:`RenderPass` from this one."""
    from .gbuffer_pass import GBufferPass
    from .luminaire_pass import LuminairePass
    from .pbr_pass import PBRShadingPass
    from .shadow_pass import ShadowMapPass
    from .transparent_pass import TransparentPass

    shadows = ShadowMapPass()
    # The G-buffer reuses the shadow pass's scene (same geometry); the
    # transparent pass draws with the G-buffer's camera and depth, over the
    # PBR pass's image.
    gbuffer = GBufferPass(shadows)
    pbr = PBRShadingPass(shadows)
    return [shadows, gbuffer, LuminairePass(gbuffer), pbr, TransparentPass(shadows, gbuffer, pbr)]


@dataclass
class RenderPipeline:
    """Runs the passes in order, each one receiving the previous output.

    When the passes end with a G-buffer instead of an image (no PBR pass
    yet), the G-buffer debug view turns it into one: attachment
    ``debug_mode`` (see ``rendering.gbuffer.MODES``).
    """

    passes: List[RenderPass] = field(default_factory=_default_passes)
    # The editor's lux map (rendering.lux_map.LuxMapPass): not in ``passes``,
    # so it is neither run in first person nor listed in the panel. Made in
    # __post_init__ with the pipeline's shadow pass.
    lux_pass: Optional[Any] = None
    last_reports: List[PassReport] = field(default_factory=list)
    debug_mode: int = 0  # index into rendering.gbuffer.MODES
    # Whether the last run gave an image (otherwise the preview is shown),
    # and whether that image is the G-buffer debug view.
    last_image_is_pipeline: bool = False
    last_image_is_debug_view: bool = False
    _debug_view: Optional[Any] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.lux_pass is None:
            from .lux_map import LuxMapPass
            from .shadow_pass import ShadowMapPass

            shadows = next((p for p in self.passes if isinstance(p, ShadowMapPass)), None)
            if shadows is not None:
                self.lux_pass = LuxMapPass(shadows)

    def run(self, frame: Frame) -> Optional[Any]:
        """Run every pass; returns the final image (a ``moderngl.Texture``),
        or ``None`` if there is none (then the caller draws the preview
        instead)."""
        import moderngl

        from .gbuffer import GBuffer, GBufferDebugView

        output = None
        self.last_reports = []
        for render_pass in self.passes:
            milliseconds = 0.0
            if render_pass.enabled:
                start = perf_counter()
                output = render_pass.run(frame, output)
                milliseconds = (perf_counter() - start) * 1000
            self.last_reports.append(
                PassReport(
                    render_pass.name,
                    render_pass.implemented,
                    render_pass.enabled,
                    milliseconds,
                    getattr(render_pass, "error", None),
                )
            )
        self.last_image_is_debug_view = isinstance(output, GBuffer)
        if self.last_image_is_debug_view:
            if self._debug_view is None:
                self._debug_view = GBufferDebugView(output.ctx)
            output = self._debug_view.render(output, self.debug_mode)
        self.last_image_is_pipeline = isinstance(output, moderngl.Texture)
        return output

    def cycle_debug_mode(self) -> str:
        """Show the next G-buffer attachment; returns its name."""
        from .gbuffer import MODES

        self.debug_mode = (self.debug_mode + 1) % len(MODES)
        return MODES[self.debug_mode]

    @property
    def debug_mode_name(self) -> str:
        from .gbuffer import MODES

        return MODES[self.debug_mode % len(MODES)]

    def surface_at(self, x: float, y: float) -> Optional[Tuple[float, float, float]]:
        """World point of the opaque surface the last image shows at ``x``,
        ``y`` (0..1, from the top left); ``None`` if not known."""
        from .gbuffer_pass import GBufferPass

        found = next((p for p in self.passes if isinstance(p, GBufferPass)), None)
        if found is None or not found.enabled or found.gbuffer is None:
            return None
        gbuffer = found.gbuffer
        if gbuffer.framebuffer is None or not (0 <= x < 1 and 0 <= y < 1):
            return None
        width, height = gbuffer.size
        pixel = (int(x * width), height - 1 - int(y * height), 1, 1)
        # Attachment 2 = position (gbuffer.targets.ATTACHMENTS); w = geometry.
        data = gbuffer.framebuffer.read(pixel, components=4, attachment=2, dtype="f4")
        *point, hit = unpack("4f", data)
        return tuple(point) if hit > 0.5 else None

    def toggle(self, index: int) -> None:
        """Switch pass number ``index`` (0-based) on or off."""
        self.passes[index].enabled = not self.passes[index].enabled
