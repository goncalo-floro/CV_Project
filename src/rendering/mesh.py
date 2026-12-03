"""Triangle meshes: CPU arrays (:class:`MeshData`) and GPU buffers (:class:`GpuMesh`).

Every mesh drawn by the GPU passes has the same vertex layout, interleaved
in one buffer: position (3 floats, metres, world or model space), normal
(3 floats, unit length) and texture coordinate (2 floats), read by the
shaders as ``in_position``, ``in_normal`` and ``in_uv``. Triangles are
indexed with 32-bit indices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Optional

import numpy as np

if TYPE_CHECKING:
    import moderngl

# (attribute name, float components) in buffer order.
VERTEX_ATTRIBUTES = (("in_position", 3), ("in_normal", 3), ("in_uv", 2))
VERTEX_FLOATS = sum(size for _, size in VERTEX_ATTRIBUTES)


@dataclass
class MeshData:
    """Indexed triangle mesh on the CPU.

    ``positions`` and ``normals`` are ``(N, 3)``, ``uvs`` ``(N, 2)``, all
    float32; ``indices`` is ``(M, 3)`` uint32 into the vertex arrays.
    """

    positions: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray
    indices: np.ndarray

    def __post_init__(self) -> None:
        self.positions = np.ascontiguousarray(self.positions, dtype="f4").reshape(-1, 3)
        count = len(self.positions)
        self.normals = np.ascontiguousarray(self.normals, dtype="f4").reshape(-1, 3)
        if self.uvs is None:
            self.uvs = np.zeros((count, 2), dtype="f4")
        self.uvs = np.ascontiguousarray(self.uvs, dtype="f4").reshape(-1, 2)
        self.indices = np.ascontiguousarray(self.indices, dtype="u4").reshape(-1, 3)
        if len(self.normals) != count or len(self.uvs) != count:
            raise ValueError(
                f"atributos com tamanhos diferentes: {count} posições, "
                f"{len(self.normals)} normais, {len(self.uvs)} UVs"
            )
        if self.indices.size and int(self.indices.max()) >= count:
            raise ValueError("índice de vértice fora do intervalo")

    @property
    def vertex_count(self) -> int:
        return len(self.positions)

    @property
    def triangle_count(self) -> int:
        return len(self.indices)

    @classmethod
    def empty(cls) -> "MeshData":
        return cls(
            np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 3))
        )

    @classmethod
    def concat(cls, meshes: Iterable["MeshData"]) -> "MeshData":
        """One mesh with all the triangles of ``meshes`` (indices shifted)."""
        meshes = list(meshes)
        if not meshes:
            return cls.empty()
        offsets = np.cumsum([0] + [m.vertex_count for m in meshes[:-1]])
        return cls(
            np.concatenate([m.positions for m in meshes]),
            np.concatenate([m.normals for m in meshes]),
            np.concatenate([m.uvs for m in meshes]),
            np.concatenate([m.indices + np.uint32(o) for m, o in zip(meshes, offsets)]),
        )

    def interleaved(self) -> np.ndarray:
        """``(N, 8)`` float32 rows ``position | normal | uv`` for the VBO."""
        return np.ascontiguousarray(
            np.hstack((self.positions, self.normals, self.uvs)), dtype="f4"
        )


class GpuMesh:
    """A :class:`MeshData` uploaded to the GPU, ready to draw with ``program``.

    Attributes the program does not use (the GLSL compiler drops unused
    inputs) are skipped with padding, so the same buffer layout works with
    every program.
    """

    def __init__(
        self, ctx: "moderngl.Context", data: MeshData, program: "moderngl.Program"
    ) -> None:
        self.ctx = ctx
        self.program = program
        self.vertex_count = data.vertex_count
        self.index_count = data.triangle_count * 3
        self.vbo: Optional["moderngl.Buffer"] = None
        self.ibo: Optional["moderngl.Buffer"] = None
        self.vao: Optional["moderngl.VertexArray"] = None
        if self.index_count == 0:
            return  # nothing to draw; render() is a no-op

        self.vbo = ctx.buffer(data.interleaved().tobytes())
        self.ibo = ctx.buffer(data.indices.tobytes())
        formats, names = [], []
        for name, size in VERTEX_ATTRIBUTES:
            if name in program:
                formats.append(f"{size}f")
                names.append(name)
            else:
                formats.append(f"{size * 4}x")
        self.vao = ctx.vertex_array(
            program,
            [(self.vbo, " ".join(formats), *names)],
            index_buffer=self.ibo,
            index_element_size=4,
        )

    def render(self) -> None:
        if self.vao is not None:
            self.vao.render()  # moderngl.TRIANGLES

    def release(self) -> None:
        for resource in (self.vao, self.ibo, self.vbo):
            if resource is not None:
                resource.release()
        self.vao = self.ibo = self.vbo = None
