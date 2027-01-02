#pragma once

#include "scene_loader.h"
#include "../common/device.h"

#include <psycles/io/image.h>
#include <psycles/render/schedule/renderer.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace psycles::apps::hf {

struct CliOptions {
    std::filesystem::path scene_path;
    std::filesystem::path out_dir{"."};
    std::string stem{"n1_hat"};
    std::string mode{"beauty"}; // "beauty" or "clay"
    std::string camera_name;
    apps::RenderDeviceOptions devices;
    std::optional<std::uint32_t> width;
    std::optional<std::uint32_t> height;
    std::optional<std::array<std::uint32_t, 4u>> crop_tl; // top-left x,y,w,h
    std::optional<std::array<float, 2u>> pixel_shift_px;  // subpixel sensor shift dx,dy
    std::vector<float> turntable_angles_deg;              // optional batch turntable angles
    std::vector<float> light_sweep_angles_deg;            // optional fixed-camera light-sweep angles
    std::vector<float> focus_sweep_m;                     // optional rack-focus distances (m)
    std::vector<std::filesystem::path> scalar_preview_scenes; // Spike 2C: batch scalar-edit preview scenes
    bool use_material_uniforms{true};                     // Spike 2C: runtime material uniform strips (default ON)
    bool pt_eval_server{false};                           // Spike 6B: interactive GPU PhaseTree batch evaluator server
    std::optional<std::uint32_t> spp;
    std::optional<std::uint32_t> chunk_spp;
    std::optional<std::uint32_t> seed;
    std::optional<std::uint32_t> max_bounces;
    bool skip_phase_pass{false};
    bool minimal_passes{false};
    bool disable_mesh_emission{false};                    // Spike 08 §5.2 controlled light pair
    bool box_filter{false};                               // Spike 08 §3.3.5 LOD0 texel-center readback
    std::optional<float> step_relax;
    std::optional<std::uint32_t> max_steps;
    std::optional<std::uint32_t> refine_steps;
    std::string scheduler{"wavefront-staged"};            // megakernel|megakernel-per-sample|wavefront|wavefront-graph|wavefront-staged|persistent
    std::optional<std::uint32_t> frame_capacity;          // optional wavefront coroutine frame capacity
    bool staged_surface_sorting{true};
    bool parallel_surface_tasks{true};
    bool use_light_tree{false};
    std::string spectrum;                                 // "" (default srgb, or auto hero_4 for physical lens) | srgb | xyz3 | hero_4
    std::filesystem::path lens_file;                      // optional physical compound lens (.lensx or PBRT)
    std::optional<float> lens_diagonal_mm;
    std::optional<float> lens_focus_m;
    std::optional<float> lens_stop_mm;
};

void write_pass_pfm(
    const io::MemoryOutputSink &sink,
    scene::PassKind kind,
    const std::filesystem::path &path);

int run_pt_eval_server(
    luisa::compute::Device &device,
    const LoadedHfScene &loaded);

int run_hf_render_pipeline(
    const CliOptions &o,
    LoadedHfScene &loaded,
    luisa::compute::Device &device,
    std::chrono::steady_clock::time_point t0);

} // namespace psycles::apps::hf
