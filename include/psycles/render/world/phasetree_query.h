#pragma once

#include <psycles/scene/scene.h>

#include <luisa/runtime/device.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace psycles::render {

struct PhaseTreeQueryInstanceInfo {
    std::string name;
    std::array<float, 3u> bounds_min{};
    std::array<float, 3u> bounds_max{};
};

// Standalone GPU batch evaluator for Sculpt IR / PhaseTree geometries.
// Runs the exact same GPU PhaseTree SDF, smooth/tetrahedral normal, parametric UV,
// groove pooling, and multi-object intersection kernels used by Psycles offline PT.
class PhaseTreeGpuQueryEngine {
public:
    PhaseTreeGpuQueryEngine(
        luisa::compute::Device &device,
        const scene::SceneSnapshot &snapshot);
    ~PhaseTreeGpuQueryEngine();

    PhaseTreeGpuQueryEngine(const PhaseTreeGpuQueryEngine &) = delete;
    PhaseTreeGpuQueryEngine &operator=(const PhaseTreeGpuQueryEngine &) = delete;

    [[nodiscard]] const std::vector<PhaseTreeQueryInstanceInfo> &instances() const noexcept;

    // Evaluate N object-local 3D points for instance `inst_idx`.
    // Output layout (16 floats per point):
    //   [0..3]   d_min, d_second, float(win_phase), float(second_phase)
    //   [4..7]   normal.xyz, has_surface_uv (0/1)
    //   [8..11]  surface_uv.xy, groove_depth, glaze_thickness
    //   [12..15] ao, bent_normal_local.xyz
    void evaluate_points(
        std::uint32_t inst_idx,
        std::uint32_t mode_flags,
        std::uint32_t isolate_phase,
        std::uint32_t ao_rays,
        const std::vector<std::array<float, 3u>> &local_points,
        std::vector<std::array<float, 16u>> &out_samples);

    // Trace camera visibility rays from `cam_origin_zup` toward each target point
    // `world_targets_zup[i]` against ALL PhaseTree instances in the scene.
    // Output layout (4 floats per point):
    //   [0] visible (1.0 if unobstructed within 3.5mm of target, else 0.0)
    //   [1] nearest_hit_t (or -1.0 if miss)
    //   [2] target_distance
    //   [3] occluder_inst_idx (-1.0 if none)
    void trace_visibility(
        const std::array<float, 3u> &cam_origin_zup,
        const std::vector<std::array<float, 3u>> &world_targets_zup,
        std::vector<std::array<float, 4u>> &out_vis);

private:
    struct Impl;
    std::unique_ptr<Impl> _impl;
};

} // namespace psycles::render
