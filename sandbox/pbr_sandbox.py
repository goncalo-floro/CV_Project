"""PBR sandbox: try the PBR shading pass without the rest of the application.

The real G-buffer pass is not done yet (it belongs to another member of the
group), so this script has its own *test* G-buffer: a few spheres and boxes
with fixed materials, drawn into the four textures the PBR pass reads. The
shading itself is the real one (``src/rendering/pbr_pass.py``), with the
real shadow maps (``ShadowMapPass``) and real lights (``SpotLight`` /
``PointLight`` in lumens and Kelvin).

The scene: a floor and two walls, two rows of spheres (top row metal, bottom
row plastic) going from smooth (left) to rough (right), a box, a spot light
from the ceiling and a point light on the side.

Run (from the project folder):

    python sandbox/pbr_sandbox.py               # window
    python sandbox/pbr_sandbox.py --png out.png # one image, no window

Window controls:
    drag with the mouse      orbit        wheel   zoom
    1 / 2                    spot / point light on and off
    S                        shadows on and off
    + / -                    exposure     [ / ]   flux of every light
    K                        cycle colour temperature (2700 / 4000 / 6500 K)
    V                        view: final / albedo / normal / metallic-roughness / position
    Esc                      quit
"""

import argparse
import sys
from dataclasses import dataclass, field
from math import cos, pi, radians, sin
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple

import glm
import moderngl
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rendering.pbr_pass import PBRShadingPass  # noqa: E402
from rendering.shadow_pass import ShadowMapPass  # noqa: E402
from rendering.shadows import PointLight, SpotLight  # noqa: E402

SIZE = (1280, 720)
FIELD_OF_VIEW = 55.0
MARKER_HALF = 0.04
KELVINS = (2700.0, 4000.0, 6500.0)
VIEWS = ("final", "albedo", "normal", "metallic-roughness", "position")


# --- Meshes ------------------------------------------------------------------


@dataclass(eq=False)
class Mesh:
    """Triangles on the GPU with smooth (per-vertex) normals."""

    positions: moderngl.Buffer
    normals: moderngl.Buffer
    indices: moderngl.Buffer

    def release(self) -> None:
        for buffer in (self.positions, self.normals, self.indices):
            buffer.release()


def upload(ctx: moderngl.Context, positions, normals, indices) -> Mesh:
    return Mesh(
        ctx.buffer(np.asarray(positions, dtype="f4").tobytes()),
        ctx.buffer(np.asarray(normals, dtype="f4").tobytes()),
        ctx.buffer(np.asarray(indices, dtype="u4").tobytes()),
    )


def sphere_mesh(ctx: moderngl.Context, rings: int = 32, segments: int = 64) -> Mesh:
    """Unit sphere: the normal of each vertex is its position."""
    positions, indices = [], []
    for r in range(rings + 1):
        theta = pi * r / rings
        for s in range(segments + 1):
            phi = 2 * pi * s / segments
            positions.append((sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)))
    for r in range(rings):
        for s in range(segments):
            a = r * (segments + 1) + s
            b = a + segments + 1
            indices += [a, b, a + 1, a + 1, b, b + 1]
    return upload(ctx, positions, positions, indices)


def box_mesh(ctx: moderngl.Context) -> Mesh:
    """Unit cube from -1 to 1, 4 own vertices per face (flat normals)."""
    positions, normals, indices = [], [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            normal = [0.0, 0.0, 0.0]
            normal[axis] = sign
            u, v = [(axis + 1) % 3, (axis + 2) % 3]
            start = len(positions)
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                corner = [0.0, 0.0, 0.0]
                corner[axis], corner[u], corner[v] = sign, du, dv
                positions.append(corner)
                normals.append(normal)
            quad = [start, start + 1, start + 2, start, start + 2, start + 3]
            if sign < 0:
                quad = quad[::-1]  # keep counter-clockwise seen from outside
            indices += quad
    return upload(ctx, positions, normals, indices)


@dataclass(eq=False)
class Material:
    albedo: Tuple[float, float, float]  # LINEAR rgb
    metallic: float = 0.0
    roughness: float = 0.5
    emissive: bool = False


@dataclass(eq=False)
class SceneObject:
    """One thing in the scene. Also a ShadowCaster (positions, indices, model)."""

    mesh: Mesh
    model: glm.mat4
    material: Material
    cull_front_faces: bool = False

    @property
    def positions(self) -> moderngl.Buffer:
        return self.mesh.positions

    @property
    def indices(self) -> moderngl.Buffer:
        return self.mesh.indices


def srgb(r: int, g: int, b: int) -> Tuple[float, float, float]:
    """A colour picked in sRGB (0-255), as the linear albedo the shading wants."""
    def channel(c: float) -> float:
        c = c / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (channel(r), channel(g), channel(b))


def box(mesh: Mesh, low, high, material: Material) -> SceneObject:
    centre = [(a + b) / 2 for a, b in zip(low, high)]
    half = [(b - a) / 2 for a, b in zip(low, high)]
    model = glm.translate(glm.vec3(*centre)) * glm.scale(glm.vec3(*half))
    return SceneObject(mesh, model, material)


def build_scene(ctx: moderngl.Context) -> Tuple[List[SceneObject], Mesh, Mesh]:
    sphere, cube = sphere_mesh(ctx), box_mesh(ctx)
    wall = Material(srgb(225, 225, 220), roughness=0.9)
    objects = [
        box(cube, (-3, -3, -0.05), (3, 3, 0.0), Material(srgb(140, 110, 85), roughness=0.7)),
        box(cube, (-3, 3.0, 0.0), (3, 3.1, 2.7), wall),        # back wall
        box(cube, (-3.1, -3, 0.0), (-3.0, 3.1, 2.7), wall),    # left wall
        box(cube, (1.2, 0.6, 0.0), (2.0, 1.4, 0.75), Material(srgb(60, 90, 140), roughness=0.4)),
    ]
    count, radius = 6, 0.22
    gold = (1.0, 0.71, 0.29)  # linear F0 of gold
    plastic = srgb(200, 40, 40)
    for i in range(count):
        roughness = 0.05 + 0.95 * i / (count - 1)
        x = -1.6 + i * 0.55
        for y, material in (
            (1.6, Material(gold, metallic=1.0, roughness=roughness)),   # back row: metal
            (0.9, Material(plastic, metallic=0.0, roughness=roughness)),  # front row: plastic
        ):
            model = glm.translate(glm.vec3(x, y, radius)) * glm.scale(glm.vec3(radius))
            objects.append(SceneObject(sphere, model, material))
    return objects, sphere, cube


# --- Test G-buffer (stands in for the real one) ---------------------------------

_GB_VERTEX = """
#version 330 core
in vec3 in_position;
in vec3 in_normal;
uniform mat4 u_model;
uniform mat4 u_view_proj;
out vec3 v_world;
out vec3 v_normal;
void main() {
    vec4 world = u_model * vec4(in_position, 1.0);
    v_world = world.xyz;
    v_normal = mat3(transpose(inverse(u_model))) * in_normal;
    gl_Position = u_view_proj * world;
}
"""

_GB_FRAGMENT = """
#version 330 core
in vec3 v_world;
in vec3 v_normal;
uniform vec3 u_albedo;
uniform float u_metallic;
uniform float u_roughness;
uniform float u_emissive;
layout(location = 0) out vec4 o_albedo;    // rgb linear, a = AO
layout(location = 1) out vec4 o_normal;    // xyz world, a = 1 (geometry)
layout(location = 2) out vec4 o_material;  // metallic, roughness, emissive
layout(location = 3) out vec4 o_position;  // xyz world
void main() {
    o_albedo = vec4(u_albedo, 1.0);
    o_normal = vec4(normalize(v_normal), 1.0);
    o_material = vec4(u_metallic, u_roughness, u_emissive, 1.0);
    o_position = vec4(v_world, 1.0);
}
"""


class TestGBuffer:
    """The four textures ``PBRShadingPass`` reads, drawn from SceneObjects."""

    def __init__(self, ctx: moderngl.Context, size: Tuple[int, int]) -> None:
        self.ctx = ctx
        self.program = ctx.program(vertex_shader=_GB_VERTEX, fragment_shader=_GB_FRAGMENT)
        self.albedo = ctx.texture(size, 4)
        self.normal = ctx.texture(size, 4, dtype="f2")
        self.material = ctx.texture(size, 4)
        self.position = ctx.texture(size, 4, dtype="f4")
        self.depth = ctx.depth_renderbuffer(size)
        self.framebuffer = ctx.framebuffer(
            color_attachments=[self.albedo, self.normal, self.material, self.position],
            depth_attachment=self.depth,
        )
        self._vaos = {}

    def render(self, objects: List[SceneObject], view_proj: glm.mat4) -> None:
        ctx = self.ctx
        self.framebuffer.use()
        ctx.viewport = (0, 0, *self.albedo.size)
        self.framebuffer.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)  # normal.a = 0: background
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE | moderngl.BLEND)
        self.program["u_view_proj"].write(view_proj.to_bytes())
        for obj in objects:
            m = obj.material
            self.program["u_model"].write(obj.model.to_bytes())
            self.program["u_albedo"].value = tuple(m.albedo)
            self.program["u_metallic"].value = m.metallic
            self.program["u_roughness"].value = m.roughness
            self.program["u_emissive"].value = 1.0 if m.emissive else 0.0
            self._vao(obj.mesh).render(moderngl.TRIANGLES)

    def _vao(self, mesh: Mesh) -> moderngl.VertexArray:
        vao = self._vaos.get(id(mesh))
        if vao is None:
            vao = self.ctx.vertex_array(
                self.program,
                [(mesh.positions, "3f", "in_position"), (mesh.normals, "3f", "in_normal")],
                index_buffer=mesh.indices,
                index_element_size=4,
            )
            self._vaos[id(mesh)] = vao
        return vao


# --- Camera, lights and the frame -----------------------------------------------


@dataclass
class OrbitCamera:
    target: glm.vec3 = field(default_factory=lambda: glm.vec3(0.0, 0.8, 0.5))
    yaw: float = radians(-110.0)
    pitch: float = radians(22.0)
    distance: float = 4.2

    @property
    def eye(self) -> glm.vec3:
        offset = glm.vec3(
            cos(self.pitch) * cos(self.yaw), cos(self.pitch) * sin(self.yaw), sin(self.pitch)
        )
        return self.target + offset * self.distance

    def view_proj(self, size: Tuple[int, int]) -> glm.mat4:
        projection = glm.perspective(radians(FIELD_OF_VIEW), size[0] / size[1], 0.05, 50.0)
        return projection * glm.lookAt(self.eye, self.target, glm.vec3(0.0, 0.0, 1.0))


@dataclass
class Settings:
    spot_on: bool = True
    point_on: bool = True
    flux_scale: float = 1.0
    kelvin_index: int = 0
    view: int = 0


def make_lights(settings: Settings) -> list:
    kelvin = KELVINS[settings.kelvin_index]
    lights = []
    if settings.spot_on:
        lights.append(
            SpotLight(
                position=glm.vec3(-0.4, 1.2, 2.6),
                direction=glm.vec3(0.0, 0.0, -1.0),
                inner_angle_deg=25.0,
                outer_angle_deg=40.0,
                flux_lm=800.0 * settings.flux_scale,
                kelvin=kelvin,
            )
        )
    if settings.point_on:
        lights.append(
            PointLight(
                position=glm.vec3(2.0, -0.6, 1.6),
                flux_lm=1200.0 * settings.flux_scale,
                kelvin=kelvin,
            )
        )
    return lights


def markers(cube: Mesh, lights) -> List[SceneObject]:
    """A small glowing cube at every light (not a shadow caster)."""
    from rendering.photometry import light_params

    result = []
    for light in lights:
        model = glm.translate(glm.vec3(light.position)) * glm.scale(glm.vec3(MARKER_HALF))
        colour = light_params(light).color
        result.append(SceneObject(cube, model, Material(colour, emissive=True)))
    return result


class Sandbox:
    """Scene + passes; ``render()`` gives the texture to show."""

    def __init__(self, ctx: moderngl.Context, size: Tuple[int, int]) -> None:
        self.ctx = ctx
        self.size = size
        self.objects, self.sphere, self.cube = build_scene(ctx)
        self.gbuffer = TestGBuffer(ctx, size)
        self.shadow_pass = ShadowMapPass()
        self.pbr = PBRShadingPass(self.shadow_pass)
        self.camera = OrbitCamera()
        self.settings = Settings()

    def render(self) -> moderngl.Texture:
        lights = make_lights(self.settings)
        frame = SimpleNamespace(
            context=self.ctx,
            lights=lights,
            size=self.size,
            camera=self.camera,
            shadow_casters=self.objects,  # markers are left out: they would block their own light
            casters_version=0,            # the sandbox's objects never move
        )
        self.shadow_pass.run(frame, None)
        self.gbuffer.render(self.objects + markers(self.cube, lights), self.camera.view_proj(self.size))
        image = self.pbr.run(frame, self.gbuffer)
        return image if isinstance(image, moderngl.Texture) else self.gbuffer.albedo


# --- Showing a texture ---------------------------------------------------------------

_SHOW_VERTEX = """
#version 330 core
out vec2 v_uv;
void main() {
    vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_uv = corner;
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
"""

_SHOW_FRAGMENT = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_image;
uniform int u_mode;  // 0 as is, 1 linear -> sRGB, 2 normal, 3 metallic/roughness, 4 position
out vec4 frag_color;
void main() {
    vec4 c = texture(u_image, v_uv);
    vec3 rgb = c.rgb;
    if (u_mode == 1) rgb = pow(rgb, vec3(1.0 / 2.2));
    if (u_mode == 2) rgb = rgb * 0.5 + 0.5;
    if (u_mode == 3) rgb = vec3(c.r, c.g, 0.0);
    if (u_mode == 4) rgb = fract(rgb);
    frag_color = vec4(rgb, 1.0);
}
"""


def show_texture(sandbox: Sandbox) -> Tuple[moderngl.Texture, int]:
    """The texture of the current view and how to display it."""
    view = VIEWS[sandbox.settings.view]
    final = sandbox.render()
    if view == "albedo":
        return sandbox.gbuffer.albedo, 1
    if view == "normal":
        return sandbox.gbuffer.normal, 2
    if view == "metallic-roughness":
        return sandbox.gbuffer.material, 3
    if view == "position":
        return sandbox.gbuffer.position, 4
    return final, 0


# --- Entry points ----------------------------------------------------------------------


def save_png(path: str) -> None:
    from PIL import Image

    ctx = moderngl.create_standalone_context(require=330)
    sandbox = Sandbox(ctx, SIZE)
    image = sandbox.render()
    pixels = Image.frombytes("RGBA", image.size, image.read())
    pixels.transpose(Image.FLIP_TOP_BOTTOM).save(path)
    print("Imagem gravada em", path)


def run_window() -> None:
    import pygame

    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    pygame.display.set_mode(SIZE, pygame.OPENGL | pygame.DOUBLEBUF)
    ctx = moderngl.create_context()
    sandbox = Sandbox(ctx, SIZE)
    show = ctx.program(vertex_shader=_SHOW_VERTEX, fragment_shader=_SHOW_FRAGMENT)
    triangle = ctx.vertex_array(show, [])
    clock = pygame.time.Clock()
    dragging = False
    print(__doc__)

    running = True
    while running:
        s = sandbox.settings
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                dragging = True
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                dx, dy = event.rel
                cam = sandbox.camera
                cam.yaw -= dx * 0.008
                cam.pitch = min(max(cam.pitch + dy * 0.008, radians(-5)), radians(85))
            elif event.type == pygame.MOUSEWHEEL:
                cam = sandbox.camera
                cam.distance = min(max(cam.distance * (0.9 ** event.y), 1.0), 12.0)
            elif event.type == pygame.KEYDOWN:
                key = event.key
                if key == pygame.K_ESCAPE:
                    running = False
                elif key == pygame.K_1:
                    s.spot_on = not s.spot_on
                elif key == pygame.K_2:
                    s.point_on = not s.point_on
                elif key == pygame.K_s:
                    sandbox.shadow_pass.enabled = not sandbox.shadow_pass.enabled
                elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    sandbox.pbr.exposure *= 1.25
                elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    sandbox.pbr.exposure /= 1.25
                elif key == pygame.K_RIGHTBRACKET:
                    s.flux_scale *= 1.25
                elif key == pygame.K_LEFTBRACKET:
                    s.flux_scale /= 1.25
                elif key == pygame.K_k:
                    s.kelvin_index = (s.kelvin_index + 1) % len(KELVINS)
                elif key == pygame.K_v:
                    s.view = (s.view + 1) % len(VIEWS)

        texture, mode = show_texture(sandbox)
        ctx.screen.use()
        ctx.viewport = (0, 0, *SIZE)
        ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        texture.use(location=0)
        show["u_image"].value = 0
        show["u_mode"].value = mode
        triangle.render(moderngl.TRIANGLES, vertices=3)
        pygame.display.flip()
        pygame.display.set_caption(
            "PBR sandbox | vista: {} | spot {} | ponto {} | sombras {} | exposição {:.3f} | "
            "fluxo x{:.2f} | {:.0f} K | {:.0f} fps".format(
                VIEWS[s.view],
                "on" if s.spot_on else "off",
                "on" if s.point_on else "off",
                "on" if sandbox.shadow_pass.enabled else "off",
                sandbox.pbr.exposure,
                s.flux_scale,
                KELVINS[s.kelvin_index],
                clock.get_fps(),
            )
        )
        clock.tick(60)
    pygame.quit()


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--png", help="render one image to this file, without a window")
    args = parser.parse_args(argv)
    if args.png:
        save_png(args.png)
    else:
        run_window()


if __name__ == "__main__":
    main()
