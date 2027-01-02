"""The input contract of the shadow module: what a shadow caster must provide.

Any object with these three attributes can cast shadows; it does not have to
inherit from anything (structural typing with :class:`typing.Protocol`). The
prototype's meshes satisfy it today, and the ``scene`` module's meshes will
satisfy it later without importing this module.

Only positions are required because the depth pass never looks at normals,
colours or UVs: asking for the minimum keeps the module compatible with any
mesh (see docs/sombras/00_teoria.md, section 9).
"""

from typing import Optional, Protocol

import glm
import moderngl


class ShadowCaster(Protocol):
    """Something that blocks light.

    Attributes:
        positions: GPU buffer of vertex positions, ``float32`` x, y, z
            (12 bytes per vertex), in the object's local space, in metres.
        indices: GPU buffer of ``uint32`` triangle indices, or ``None`` when
            the positions are already a plain list of triangles.
        model: Local -> world matrix (world: metres, Z up).

    Optional attributes (read with ``getattr``, so they are not required):
        cull_front_faces: ``False`` for meshes that are not closed solids
            (single panels, the simplified catalogue furniture): culling
            their front faces would delete parts of them from the shadow
            map, so they are drawn from both sides. Default ``True``.
        source: The lamp this is part of. It blocks every light except the
            one with the same ``source``: the bulb is a point inside the
            shade, which would otherwise hide it. Default ``None``.

    Objects that let light through (glass) are simply not given to the
    shadow map, or give only their opaque triangles in ``indices``
    (``rendering.gpu_scene`` does the latter).
    """

    positions: moderngl.Buffer
    indices: Optional[moderngl.Buffer]
    model: glm.mat4
