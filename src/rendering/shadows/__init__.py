"""Shadow maps for the Interior Design Simulator (owner: Francisco Silva).

Public API: import from here, not from the inner modules.

Rules of this package (see docs/sombras/00_teoria.md, section 9):
  - no pygame, no ``ui``, no ``prototypes`` imports: the caller owns the
    window and gives us a ``moderngl.Context``;
  - geometry comes in through the :class:`ShadowCaster` contract.
"""

from ._resources import glsl_library, glsl_system_library
from .casters import ShadowCaster
from .lights import (
    SHADOW_NEAR_M,
    SpotLight,
    spot_projection_matrix,
    spot_texel_size,
    spot_view_matrix,
    spot_view_projection,
    PointLight,
    atlas_viewport,
    cube_face_view_projections,
    point_face_fov,
    point_texel_size,
    SunLight,
    sun_texel_size,
    sun_view_projection,
)
from .point_shadow_map import PointShadowMap

from .shadow_map import SpotShadowMap
from .sun_shadow_map import SunShadowMap
from .system import MAX_POINT_SHADOWS, MAX_SPOT_SHADOWS, ShadowSystem, shadow_key

__all__ = [
    "SHADOW_NEAR_M",
    "ShadowCaster",
    "SpotLight",
    "SpotShadowMap",
    "glsl_library",
    "spot_projection_matrix",
    "spot_texel_size",
    "spot_view_matrix",
    "spot_view_projection",
    "PointLight",
    "SunLight",
    "SunShadowMap",
    "sun_texel_size",
    "sun_view_projection",
    "PointShadowMap",
    "atlas_viewport",
    "cube_face_view_projections",
    "point_face_fov",
    "point_texel_size",
    "MAX_POINT_SHADOWS",
    "MAX_SPOT_SHADOWS",
    "ShadowSystem",
    "shadow_key",
    "glsl_system_library",
]
