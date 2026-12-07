"""Draws shadow casters with a depth program. Shared by the spot map (one
camera) and the point map (six cameras), so the culling rule and the
VertexArray cache are written only once."""

from typing import Dict, Iterable

import moderngl

from .casters import ShadowCaster


class CasterDrawer:
    """Draws casters with ``program``, which must have ``in_position`` and
    ``u_model``. Every other uniform is set by the caller."""

    def __init__(self, ctx: moderngl.Context, program: moderngl.Program) -> None:
        self.ctx = ctx
        self.program = program
        # One VertexArray per (positions, indices) pair, created on first use.
        self._vaos: Dict[tuple, moderngl.VertexArray] = {}

    def draw(self, casters: Iterable[ShadowCaster], cull_front_faces: bool) -> None:
        """Draw every caster into the bound framebuffer, depth test on.

        Leaves back-face culling enabled, the usual state for shading."""
        self.ctx.enable(moderngl.DEPTH_TEST)
        for caster in casters:
            self._set_culling(caster, cull_front_faces)
            self.program['u_model'].write(caster.model)
            self._depth_vao(caster).render(moderngl.TRIANGLES)
        self.ctx.enable(moderngl.CULL_FACE)
        self.ctx.cull_face = 'back'

    def release(self) -> None:
        """Free the VertexArrays (the buffers belong to the casters)."""
        for vao in self._vaos.values():
            vao.release()
        self._vaos.clear()

    def _set_culling(self, caster: ShadowCaster, cull_front_faces: bool) -> None:
        """Closed solids: draw only their back faces (no self-shadowing).
        Open meshes (single panels) would lose faces that way: draw both sides."""
        if cull_front_faces and getattr(caster, "cull_front_faces", True):
            self.ctx.enable(moderngl.CULL_FACE)
            self.ctx.cull_face = 'front'
        else:
            self.ctx.disable(moderngl.CULL_FACE)

    def _depth_vao(self, caster: ShadowCaster) -> moderngl.VertexArray:
        """The VertexArray that feeds ``caster`` to the program.

        The key is the buffers, not the caster: copies of the same mesh share
        one VAO, and a deleted piece of furniture cannot hand its cache entry
        to a new one (Python reuses id() values)."""
        key = (caster.positions, caster.indices)
        vao = self._vaos.get(key)
        if vao is None:
            vao = self.ctx.vertex_array(
                self.program,
                [(caster.positions, "3f", "in_position")],
                index_buffer=caster.indices,
                index_element_size=4,
            )
            self._vaos[key] = vao
        return vao
