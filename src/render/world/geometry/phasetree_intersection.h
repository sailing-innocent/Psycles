#pragma once

#include "../types.h"

#include <psycles/core/device/types.h>
#include <luisa/dsl/syntax.h>

namespace psycles::render::detail {

struct PhaseTreeIntersection {
    luisa::compute::Bool valid{false};
    luisa::compute::Float distance{0.0f};
    luisa::compute::Bool started_inside{false};
};

struct PhaseTreeSurfaceSample {
    luisa::compute::Float3 object_position{luisa::make_float3(0.0f)};
    luisa::compute::Float3 object_normal{luisa::make_float3(0.0f, 1.0f, 0.0f)};
    luisa::compute::UInt outer_phase{255u};
    luisa::compute::UInt inner_phase{255u};
    luisa::compute::UInt material_phase{0u};
    luisa::compute::Float phase_proximity{1.0f};
    luisa::compute::Float sculpt_depth{0.0f};
    luisa::compute::Float glaze_thickness{0.0f};
    luisa::compute::Float groove_depth{0.0f};
    luisa::compute::Float2 surface_uv{luisa::make_float2(0.0f)};
    luisa::compute::Bool has_surface_uv{false};
};

// Exact 1-Lipschitz 8-phase intersection in object-local coordinates.
// Supports both exterior air starts and interior phase starts (exiting to air
// or crossing into an adjacent solid phase) with bracketed bisection refinement.
[[nodiscard]] PhaseTreeIntersection intersect_phasetree(
    const luisa::compute::Buffer<PhaseTreeHeaderGpu> &headers,
    const luisa::compute::Buffer<PhaseTreeOpGpu> &ops,
    luisa::compute::Expr<luisa::uint> header_index,
    const luisa::compute::Var<luisa::compute::Ray> &object_ray) noexcept;

// Reconstruct exact single-phase surface normal, outer/inner phase IDs, and
// phase-boundary proximity at the committed hit point P_local = O + D * t.
[[nodiscard]] PhaseTreeSurfaceSample evaluate_phasetree_surface(
    const luisa::compute::Buffer<PhaseTreeHeaderGpu> &headers,
    const luisa::compute::Buffer<PhaseTreeOpGpu> &ops,
    luisa::compute::Expr<luisa::uint> header_index,
    const luisa::compute::Var<luisa::compute::Ray> &object_ray,
    luisa::compute::Expr<float> committed_distance) noexcept;

struct PhaseTreePointSample {
    luisa::compute::Float d_min{1.0e6f};
    luisa::compute::Float d_second{1.0e6f};
    luisa::compute::UInt win_phase{0u};
    luisa::compute::UInt second_phase{0u};
    luisa::compute::Float3 normal{luisa::make_float3(0.0f, 1.0f, 0.0f)};
    luisa::compute::Float2 surface_uv{luisa::make_float2(0.0f)};
    luisa::compute::Bool has_surface_uv{false};
    luisa::compute::Float groove_depth{0.0f};
    luisa::compute::Float glaze_thickness{0.0f};
};

// Evaluate exact 8-phase SDF, winning/runner-up phases, optional smooth/tetrahedral
// outward normal, parametric UV, and optical groove pooling depth at an arbitrary
// object-local 3D point. Used by the offline Adaptive Surface Mesh & field baker.
// mode_flags: bit 0 = compute normal+groove, bit 1 = isolate single phase `isolate_phase`,
//             bit 2 = compute gradient of union min_k ph[k] instead of winning phase alone.
[[nodiscard]] PhaseTreePointSample evaluate_phasetree_point(
    const luisa::compute::Buffer<PhaseTreeHeaderGpu> &headers,
    const luisa::compute::Buffer<PhaseTreeOpGpu> &ops,
    luisa::compute::Expr<luisa::uint> header_index,
    luisa::compute::Expr<luisa::float3> local_p,
    luisa::compute::Expr<luisa::uint> mode_flags,
    luisa::compute::Expr<luisa::uint> isolate_phase) noexcept;

} // namespace psycles::render::detail
