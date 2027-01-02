#include "batch_runner.h"
#include "scene_loader.h"

#include <psycles/io/lens_prescription.h>
#include <psycles/render/schedule/path_scheduler.h>
#include <psycles/scene/compound_lens.h>

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace psycles;
using namespace psycles::scene;
using namespace psycles::apps::hf;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

template<typename T>
T parse_num(std::string_view str) {
    T val{};
    const auto end = str.data() + str.size();
    const auto res = std::from_chars(str.data(), end, val);
    if (res.ec != std::errc{} || res.ptr != end) {
        throw std::runtime_error{"invalid numeric argument: " + std::string{str}};
    }
    return val;
}

CliOptions parse_cli(int argc, char **argv) {
    CliOptions o;
    auto parse_csv = [](std::string_view sv, std::vector<float> &dst) {
        for (std::size_t pos = 0u; pos < sv.size();) {
            const std::size_t next = sv.find(',', pos);
            const auto tok = (next == std::string_view::npos) ? sv.substr(pos) : sv.substr(pos, next - pos);
            if (!tok.empty()) { dst.push_back(std::stof(std::string{tok})); }
            if (next == std::string_view::npos) { break; }
            pos = next + 1u;
        }
    };
    auto parse_range = [](std::string_view sv, std::vector<float> &dst, const char *flag) {
        const std::size_t c1 = sv.find(',');
        const std::size_t c2 = (c1 == std::string_view::npos) ? std::string_view::npos : sv.find(',', c1 + 1u);
        if (c1 == std::string_view::npos || c2 == std::string_view::npos) {
            throw std::runtime_error{std::string{flag} + " expects START,STEP,COUNT"};
        }
        const float s = std::stof(std::string{sv.substr(0u, c1)});
        const float d = std::stof(std::string{sv.substr(c1 + 1u, c2 - c1 - 1u)});
        const auto n = parse_num<std::uint32_t>(sv.substr(c2 + 1u));
        for (std::uint32_t k = 0u; k < n; ++k) { dst.push_back(s + d * static_cast<float>(k)); }
    };
    for (int i = 1; i < argc; ++i) {
        const auto dev = o.devices.parse(i, argc, argv);
        if (dev == apps::RenderDeviceOptions::Parse::handled) { continue; }
        if (dev == apps::RenderDeviceOptions::Parse::invalid) {
            throw std::runtime_error{"invalid device option"};
        }
        const std::string_view key{argv[i]};
        auto arg = [&]() -> std::string_view {
            if (++i == argc) {
                throw std::runtime_error{"missing value for " + std::string{key}};
            }
            return argv[i];
        };
        if (key == "--help" || key == "-h") {
            std::cout << "psycles_render_hf_scene --scene FILE.hf_scene.json [options]\n"
                         "  --backend vk|cuda       Luisa backend (default: vk; Vulkan XIR-SPIRV)\n"
                         "  --mode beauty|clay      Material mode (default: beauty)\n"
                         "  --camera NAME           Override camera from Scene IR cameras map\n"
                         "  --width N --height N    Override render resolution\n"
                         "  --crop X,Y,W,H          Render pixel-exact top-left sub-window without moving camera\n"
                         "  --pixel-shift DX,DY     Apply exact optical sensor shift in pixels (e.g. 0.5,0.5)\n"
                         "  --turntable-angles A,.. Render batch of object-Y yaw offsets (deg) in one warm session\n"
                         "  --turntable-range S,D,N Render N turntable frames starting at S deg stepping by D deg\n"
                         "  --minimal-passes        Write only combined (+ phase_id if enabled) for fast batch renders\n"
                         "  --spp N --seed N        Override samples per pixel / RNG seed\n"
                         "  --max-bounces N         Override path max bounces\n"
                         "  --out-dir DIR           Output directory for PFM passes + receipt JSON\n"
                         "  --stem NAME             Output file stem (default: n1_hat)\n"
                         "  --skip-phase-pass       Skip 1-spp box-filtered phase_id diagnostic pass\n"
                         "  --no-material-uniforms  Disable runtime material uniform strips (exact legacy constant reference path)\n"
                         "  --scalar-preview-scenes F1,F2,... Render multiple scalar-edited scenes sequentially in one warm Engine\n"
                         "  --scheduler NAME        Path scheduler (default: wavefront-staged): megakernel|megakernel-per-sample|wavefront|wavefront-graph|wavefront-staged|persistent\n"
                         "  --frame-capacity N      Override wavefront coroutine frame capacity\n"
                         "  --no-surface-sort       Disable staged_surface_sorting in coroutine schedulers\n"
                         "  --no-parallel-surface-tasks Disable parallel scatter/visibility coroutine tasks\n"
                         "  --use-light-tree        Enable BVH light tree sampling\n"
                         "  --spectrum NAME         Spectrum mode: srgb|xyz3|hero_4 (auto hero_4 when physical lens requires wavelength)\n"
                         "  --lens FILE             Physical compound lens prescription (.lensx or PBRT lens file)\n"
                         "  --lens-diagonal-mm F    Sensor diagonal in mm for physical lens (default: from Scene IR camera)\n"
                         "  --lens-focus-m F        Focus distance in meters for physical lens (default: camera focus/target dist)\n"
                         "  --lens-stop-mm F        Aperture stop diameter in mm for physical lens (default: wide open)\n"
                      << apps::device_help;
            std::exit(0);
        } else if (key == "--scene") { o.scene_path = fs::path{arg()}; }
        else if (key == "--out-dir") { o.out_dir = fs::path{arg()}; }
        else if (key == "--stem") { o.stem = std::string{arg()}; }
        else if (key == "--mode") { o.mode = std::string{arg()}; }
        else if (key == "--camera") { o.camera_name = std::string{arg()}; }
        else if (key == "--width") { o.width = parse_num<std::uint32_t>(arg()); }
        else if (key == "--height") { o.height = parse_num<std::uint32_t>(arg()); }
        else if (key == "--crop") {
            const auto sv = arg();
            std::array<std::uint32_t, 4u> vals{};
            std::size_t pos = 0u;
            for (std::size_t idx = 0u; idx < 4u; ++idx) {
                const std::size_t next = (idx < 3u) ? sv.find(',', pos) : std::string_view::npos;
                if (idx < 3u && next == std::string_view::npos) {
                    throw std::runtime_error{"--crop expects X,Y,W,H (4 comma-separated uints)"};
                }
                const auto tok = (next == std::string_view::npos) ? sv.substr(pos) : sv.substr(pos, next - pos);
                vals[idx] = parse_num<std::uint32_t>(tok);
                pos = (next == std::string_view::npos) ? sv.size() : next + 1u;
            }
            o.crop_tl = vals;
        }
        else if (key == "--pixel-shift") {
            const auto sv = arg();
            const std::size_t comma = sv.find(',');
            if (comma == std::string_view::npos) {
                throw std::runtime_error{"--pixel-shift expects DX,DY"};
            }
            const float dx = std::stof(std::string{sv.substr(0u, comma)});
            const float dy = std::stof(std::string{sv.substr(comma + 1u)});
            o.pixel_shift_px = std::array<float, 2u>{dx, dy};
        }
        else if (key == "--turntable-angles") { parse_csv(arg(), o.turntable_angles_deg); }
        else if (key == "--turntable-range") { parse_range(arg(), o.turntable_angles_deg, "--turntable-range"); }
        else if (key == "--light-sweep-angles") { parse_csv(arg(), o.light_sweep_angles_deg); }
        else if (key == "--light-sweep-range") { parse_range(arg(), o.light_sweep_angles_deg, "--light-sweep-range"); }
        else if (key == "--focus-sweep-m") { parse_csv(arg(), o.focus_sweep_m); }
        else if (key == "--minimal-passes") { o.minimal_passes = true; }
        else if (key == "--spp") { o.spp = parse_num<std::uint32_t>(arg()); }
        else if (key == "--chunk-spp") { o.chunk_spp = parse_num<std::uint32_t>(arg()); }
        else if (key == "--seed") { o.seed = parse_num<std::uint32_t>(arg()); }
        else if (key == "--max-bounces") { o.max_bounces = parse_num<std::uint32_t>(arg()); }
        else if (key == "--step-relax") { o.step_relax = std::stof(std::string{arg()}); }
        else if (key == "--max-steps") { o.max_steps = parse_num<std::uint32_t>(arg()); }
        else if (key == "--refine-steps") { o.refine_steps = parse_num<std::uint32_t>(arg()); }
        else if (key == "--skip-phase-pass") { o.skip_phase_pass = true; }
        else if (key == "--no-material-uniforms") { o.use_material_uniforms = false; }
        else if (key == "--pt-eval-server") { o.pt_eval_server = true; }
        else if (key == "--disable-mesh-emission") { o.disable_mesh_emission = true; }
        else if (key == "--box-filter") { o.box_filter = true; }
        else if (key == "--scheduler") { o.scheduler = std::string{arg()}; }
        else if (key == "--frame-capacity") { o.frame_capacity = parse_num<std::uint32_t>(arg()); }
        else if (key == "--no-surface-sort") { o.staged_surface_sorting = false; }
        else if (key == "--no-parallel-surface-tasks") { o.parallel_surface_tasks = false; }
        else if (key == "--use-light-tree") { o.use_light_tree = true; }
        else if (key == "--spectrum") { o.spectrum = std::string{arg()}; }
        else if (key == "--lens") { o.lens_file = fs::path{arg()}; }
        else if (key == "--lens-diagonal-mm") { o.lens_diagonal_mm = std::stof(std::string{arg()}); }
        else if (key == "--lens-focus-m") { o.lens_focus_m = std::stof(std::string{arg()}); }
        else if (key == "--lens-stop-mm") { o.lens_stop_mm = std::stof(std::string{arg()}); }
        else if (key == "--scalar-preview-scenes") {
            const auto sv = arg();
            for (std::size_t pos = 0u; pos < sv.size();) {
                const std::size_t next = sv.find(',', pos);
                const auto tok = (next == std::string_view::npos) ? sv.substr(pos) : sv.substr(pos, next - pos);
                if (!tok.empty()) { o.scalar_preview_scenes.emplace_back(std::string{tok}); }
                if (next == std::string_view::npos) { break; }
                pos = next + 1u;
            }
        }
        else { throw std::runtime_error{"unknown option: " + std::string{key}}; }
    }
    if (o.devices.backend.empty()) { o.devices.backend = "vk"; }
    if (o.devices.list_devices) { return o; }
    if (o.scene_path.empty()) {
        throw std::runtime_error{"--scene FILE.hf_scene.json is required"};
    }
    if (o.mode != "beauty" && o.mode != "clay" &&
        o.mode != "clay_042" && o.mode != "flat_mat" && o.mode != "mat_id" &&
        o.mode != "env_readback_a_rgb" && o.mode != "env_readback_a_alpha" &&
        o.mode != "env_readback_b_rgb" && o.mode != "env_readback_b_alpha" &&
        o.mode != "env_albedo" && o.mode != "env_roughness" &&
        o.mode != "env_normal" && o.mode != "env_ao" &&
        o.mode != "roughness" && o.mode != "fields_env" && o.mode != "fields_wear" &&
        o.mode != "glaze06_bsdf" && o.mode != "glaze06_zones") {
        throw std::runtime_error{"unsupported --mode: " + o.mode};
    }
    if (!render::parse_path_scheduler(o.scheduler).has_value()) {
        throw std::runtime_error{"unsupported --scheduler: " + o.scheduler};
    }
    if (!o.spectrum.empty() && o.spectrum != "srgb" && o.spectrum != "xyz3" && o.spectrum != "hero_4") {
        throw std::runtime_error{"unsupported --spectrum (expected srgb, xyz3, or hero_4): " + o.spectrum};
    }
    return o;
}

} // namespace

int main(int argc, char **argv) try {
    const auto t0 = Clock::now();
    auto o = parse_cli(argc, argv);
    if (!o.devices.prepare(argv[0])) { return 1; }
    if (o.devices.list_devices) { return 0; }

    auto loaded = load_hf_scene_ir(
        o.scene_path, o.mode, o.camera_name, o.height, o.use_material_uniforms, o.disable_mesh_emission);
    const std::uint32_t width = o.width.value_or(loaded.default_width);
    const std::uint32_t height = o.height.value_or(loaded.default_height);

    // Optional physical compound lens calibration (.lensx or PBRT lens prescription)
    fs::path eff_lens_path = o.lens_file;
    if (eff_lens_path.empty() && !loaded.default_lens_file.empty()) {
        eff_lens_path = fs::path{loaded.default_lens_file};
        if (eff_lens_path.is_relative()) {
            eff_lens_path = o.scene_path.parent_path() / eff_lens_path;
        }
    }
    if (!eff_lens_path.empty()) {
        const float diag_mm = o.lens_diagonal_mm.value_or(loaded.default_sensor_diagonal_mm);
        const float focus_m = o.lens_focus_m.value_or(loaded.default_focus_distance_m);
        const float stop_mm = o.lens_stop_mm.value_or(
            loaded.default_lens_stop_mm > 0.0f ? loaded.default_lens_stop_mm : 100.0f);
        auto lens = std::make_shared<CompoundLens>(
            io::load_lens_prescription(eff_lens_path, diag_mm, focus_m, stop_mm));
        if (!lens->valid()) {
            throw std::runtime_error{"Invalid compound lens prescription: " + eff_lens_path.string()};
        }
        const float focal_mm = 1000.0f * lens->effective_focal_length;
        const float aspect = static_cast<float>(width) / static_cast<float>(std::max(height, 1u));
        const float sensor_h_mm = diag_mm / std::hypot(1.0f, aspect);
        const float sensor_w_mm = sensor_h_mm * aspect;
        auto apply_lens = [&](SceneSnapshot &sn) {
            for (auto &[_, c] : sn.cameras) {
                c.model.kind = CameraModelKind::compound_lens;
                c.model.compound_lens = lens;
                c.focal_distance = focus_m;
                c.sensor = CameraSensor{
                    .lens_mm = focal_mm, .width_mm = sensor_w_mm, .height_mm = sensor_h_mm};
                c.horizontal_field_of_view = 2.0f * std::atan(0.5f * sensor_w_mm / std::max(focal_mm, 1.0e-3f));
                c.field_of_view = 2.0f * std::atan(0.5f * sensor_h_mm / std::max(focal_mm, 1.0e-3f));
            }
        };
        apply_lens(loaded.beauty_scene);
        apply_lens(loaded.phase_diag_scene);
        apply_lens(loaded.sculpt_diag_scene);
        apply_lens(loaded.groove_diag_scene);
        o.lens_file = eff_lens_path;
        if (lens->needs_wavelength() && o.spectrum.empty()) {
            o.spectrum = "hero_4";
        } else if (lens->needs_wavelength() && o.spectrum == "srgb") {
            throw std::runtime_error{
                "Wavelength-dependent physical lens requires --spectrum xyz3 or hero_4 (got srgb)"};
        }
        std::cout << "PSYCLES_CAMERA_MODEL compound_lens"
                  << " file=" << eff_lens_path.filename().string()
                  << " efl_mm=" << focal_mm
                  << " diag_mm=" << diag_mm
                  << " focus_m=" << focus_m
                  << " stop_mm=" << stop_mm
                  << " wavelength_dependent=" << (lens->needs_wavelength() ? "true" : "false")
                  << " spectrum=" << (o.spectrum.empty() ? "srgb" : o.spectrum) << "\n";
    }

    // Apply optional raymarching overrides (e.g. dense-step oracle audit) identically to all scenes
    if (o.step_relax || o.max_steps || o.refine_steps) {
        auto apply_march = [&](SceneSnapshot &sn) {
            for (auto &[_, pt] : sn.phasetree_geometries) {
                if (o.step_relax) { pt.step_relaxation = *o.step_relax; }
                if (o.max_steps) { pt.max_steps = *o.max_steps; }
                if (o.refine_steps) { pt.refine_steps = *o.refine_steps; }
            }
        };
        apply_march(loaded.beauty_scene);
        apply_march(loaded.phase_diag_scene);
        apply_march(loaded.sculpt_diag_scene);
        apply_march(loaded.groove_diag_scene);
    }

    // Apply optional exact optical sensor shift (in pixels) identically to all passes
    if (o.pixel_shift_px) {
        const float denom = static_cast<float>(height);
        const float sx = (*o.pixel_shift_px)[0] / denom;
        const float sy = -(*o.pixel_shift_px)[1] / denom;
        auto apply_shift = [&](SceneSnapshot &sn) {
            for (auto &[_, c] : sn.cameras) {
                c.lens_shift_x = sx;
                c.lens_shift_y = sy;
            }
        };
        apply_shift(loaded.beauty_scene);
        apply_shift(loaded.phase_diag_scene);
        apply_shift(loaded.sculpt_diag_scene);
        apply_shift(loaded.groove_diag_scene);
    }

    fs::create_directories(o.out_dir);
    auto device = o.devices.create_device(argv[0]);

    if (o.pt_eval_server) {
        return run_pt_eval_server(device, loaded);
    }
    return run_hf_render_pipeline(o, loaded, device, t0);
} catch (const std::exception &e) {
    std::cerr << "[psycles_render_hf_scene] ERROR: " << e.what() << "\n";
    return 1;
}
