#include "batch_runner.h"
#include "scene_helpers.h"

#include <psycles/render/world/phasetree_query.h>

#include <luisa/runtime/rhi/device_memory_info.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace psycles::apps::hf {

using namespace psycles;
using namespace psycles::scene;
using namespace psycles::render;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

void write_pass_pfm(
    const io::MemoryOutputSink &sink, PassKind kind, const fs::path &path) {
    const auto *img = sink.find(kind);
    if (!img) { return; }
    if (!io::write_pfm(*img, path)) {
        throw std::runtime_error{"Failed writing PFM: " + path.string()};
    }
}

int run_pt_eval_server(
    luisa::compute::Device &device, const LoadedHfScene &loaded) {
    PhaseTreeGpuQueryEngine qeng{device, loaded.beauty_scene};
    const auto &insts = qeng.instances();
    std::cout << "READY " << insts.size() << "\n";
    for (std::size_t idx = 0u; idx < insts.size(); ++idx) {
        const auto &inf = insts[idx];
        std::cout << "INST " << idx << " " << inf.name
                  << " " << inf.bounds_min[0] << " " << inf.bounds_min[1] << " " << inf.bounds_min[2]
                  << " " << inf.bounds_max[0] << " " << inf.bounds_max[1] << " " << inf.bounds_max[2] << "\n";
    }
    std::cout << "END_READY\n" << std::flush;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) { continue; }
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd == "QUIT") {
            break;
        }
        if (cmd == "EVAL") {
            std::uint32_t inst_idx = 0u, flags = 0u, iso_ph = 0u, ao_rays = 0u;
            std::string in_path, out_path;
            iss >> inst_idx >> flags >> iso_ph >> ao_rays >> in_path >> out_path;
            std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
            if (!fin) { throw std::runtime_error{"EVAL cannot open input: " + in_path}; }
            const auto fsz = static_cast<std::size_t>(fin.tellg());
            fin.seekg(0);
            const std::size_t n_pts = fsz / (3u * sizeof(float));
            std::vector<std::array<float, 3u>> pts(n_pts);
            if (n_pts > 0u) {
                fin.read(reinterpret_cast<char *>(pts.data()), static_cast<std::streamsize>(n_pts * 3u * sizeof(float)));
            }
            std::vector<std::array<float, 16u>> res;
            qeng.evaluate_points(inst_idx, flags, iso_ph, ao_rays, pts, res);
            std::ofstream fout(out_path, std::ios::binary);
            if (!fout) { throw std::runtime_error{"EVAL cannot open output: " + out_path}; }
            if (!res.empty()) {
                fout.write(reinterpret_cast<const char *>(res.data()), static_cast<std::streamsize>(res.size() * 16u * sizeof(float)));
            }
            fout.flush();
            std::cout << "OK " << res.size() << "\n" << std::flush;
        } else if (cmd == "VIS") {
            float cx = 0.0f, cy = 0.0f, cz = 0.0f;
            std::string in_path, out_path;
            iss >> cx >> cy >> cz >> in_path >> out_path;
            const Vec3f cam_z = yup_to_zup({cx, cy, cz});
            std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
            if (!fin) { throw std::runtime_error{"VIS cannot open input: " + in_path}; }
            const auto fsz = static_cast<std::size_t>(fin.tellg());
            fin.seekg(0);
            const std::size_t n_pts = fsz / (3u * sizeof(float));
            std::vector<std::array<float, 3u>> pts_y(n_pts), pts_z(n_pts);
            if (n_pts > 0u) {
                fin.read(reinterpret_cast<char *>(pts_y.data()), static_cast<std::streamsize>(n_pts * 3u * sizeof(float)));
            }
            for (std::size_t i = 0u; i < n_pts; ++i) {
                const Vec3f pz = yup_to_zup({pts_y[i][0], pts_y[i][1], pts_y[i][2]});
                pts_z[i] = {pz.x, pz.y, pz.z};
            }
            std::vector<std::array<float, 4u>> vis;
            qeng.trace_visibility({cam_z.x, cam_z.y, cam_z.z}, pts_z, vis);
            std::ofstream fout(out_path, std::ios::binary);
            if (!fout) { throw std::runtime_error{"VIS cannot open output: " + out_path}; }
            if (!vis.empty()) {
                fout.write(reinterpret_cast<const char *>(vis.data()), static_cast<std::streamsize>(vis.size() * 4u * sizeof(float)));
            }
            fout.flush();
            std::cout << "OK " << vis.size() << "\n" << std::flush;
        }
    }
    return 0;
}

int run_hf_render_pipeline(
    const CliOptions &o,
    LoadedHfScene &loaded,
    luisa::compute::Device &device,
    std::chrono::steady_clock::time_point t0) {
    const std::uint32_t width = o.width.value_or(loaded.default_width);
    const std::uint32_t height = o.height.value_or(loaded.default_height);
    const std::uint32_t spp = o.spp.value_or(loaded.default_spp);
    const std::uint32_t seed = o.seed.value_or(loaded.default_seed);
    const std::uint32_t max_bounces = o.max_bounces.value_or(loaded.default_max_bounces);
    const std::string eff_spectrum = o.spectrum.empty() ? std::string{"srgb"} : o.spectrum;

    EngineConfig cfg{};
    if (const auto sched = parse_path_scheduler(o.scheduler)) {
        cfg.scheduler = *sched;
    } else {
        throw std::runtime_error{"Unknown path scheduler: " + o.scheduler};
    }
    if (o.frame_capacity) {
        cfg.wavefront_frame_capacity = *o.frame_capacity;
    }
    cfg.staged_surface_sorting = o.staged_surface_sorting;
    cfg.parallel_surface_tasks = o.parallel_surface_tasks;
    const std::uint32_t chunk_spp = std::max(1u, std::min(spp, o.chunk_spp.value_or(8u)));
    cfg.batch_film.samples = (chunk_spp == spp) ? spp : 0u;
    apply_psycles_env_overrides(cfg);
    Engine engine{device, cfg};

    auto render_chunked = [&](scene::RenderSession &sess, io::MemoryOutputSink &dst_sink) {
        for (std::uint32_t first = 0u; first < spp;) {
            const std::uint32_t cnt = std::min(spp - first, chunk_spp);
            if (!sess.render_samples(
                    {.first = first, .count = cnt, .offset = 0u, .total = spp}, dst_sink)) {
                throw std::runtime_error{"render_samples failed"};
            }
            first += cnt;
        }
    };

    RenderSettings settings{};
    settings.full_extent = {.width = width, .height = height};
    if (o.crop_tl) {
        const auto [cx, cy_tl, cw, ch] = *o.crop_tl;
        if (cw == 0u || ch == 0u || cx + cw > width || cy_tl + ch > height) {
            throw std::runtime_error{"--crop window outside render resolution"};
        }
        settings.window = {.x = cx, .y = cy_tl, .width = cw, .height = ch};
    }
    settings.seed = seed;
    settings.transparent_background = false;
    const bool use_box_diag = o.box_filter || is_env_diag_mode(o.mode);
    settings.pixel_filter = use_box_diag ? PixelFilter::box : PixelFilter::blackman_harris;
    settings.filter_width = use_box_diag ? 1.0f : 1.5f;
    settings.integrator.max_bounces = use_box_diag ? 0u : max_bounces;
    settings.integrator.diffuse_bounces = use_box_diag ? 0u : std::min(max_bounces, loaded.default_diffuse_bounces);
    settings.integrator.glossy_bounces = use_box_diag ? 0u : std::min(max_bounces, loaded.default_glossy_bounces);
    settings.integrator.transmission_bounces = use_box_diag ? 0u : std::min(max_bounces, loaded.default_transmission_bounces);
    settings.integrator.sample_clamp_indirect = 10.0f;
    settings.integrator.filter_glossy = 0.5f;
    settings.integrator.use_light_tree = o.use_light_tree;
    settings.integrator.direct_light_sampling = DirectLightSampling::multiple_importance_sampling;
    settings.integrator.spectrum.plugin_name = eff_spectrum;
    if (o.minimal_passes) {
        settings.passes = {{PassKind::combined, "combined", "", 4u}};
    } else {
        settings.passes = {
            {PassKind::combined, "combined", "", 4u},
            {PassKind::depth, "depth", "", 1u},
            {PassKind::geometric_normal, "geometric_normal", "", 3u},
            {PassKind::normal, "normal", "", 3u},
            {PassKind::albedo, "albedo", "", 3u},
            {PassKind::diffuse_direct, "diffuse_direct", "", 3u},
            {PassKind::diffuse_indirect, "diffuse_indirect", "", 3u},
            {PassKind::glossy_direct, "glossy_direct", "", 3u},
            {PassKind::glossy_indirect, "glossy_indirect", "", 3u},
        };
    }

    // Spike 2C: Batch scalar-edit preview mode (reuses one warm Device/Engine across edited Scene IRs)
    if (!o.scalar_preview_scenes.empty()) {
        std::ostringstream report;
        report << std::fixed << std::setprecision(4) << "{\n  \"material_uniforms\": "
               << (o.use_material_uniforms ? "true" : "false") << ",\n  \"variants\": [\n";
        for (std::size_t vi = 0u; vi < o.scalar_preview_scenes.size(); ++vi) {
            const auto tv0 = Clock::now();
            auto v_loaded = load_hf_scene_ir(
                o.scalar_preview_scenes[vi], o.mode, o.camera_name, o.height, o.use_material_uniforms);
            const auto tc0 = Clock::now();
            auto compiled = engine.compile_scene(v_loaded.beauty_scene);
            if (!compiled.ok()) {
                for (const auto &d : compiled.diagnostics) { std::cerr << "compile error: " << d.message << "\n"; }
                return 1;
            }
            auto session = engine.create_session(*compiled.scene, settings);
            const double c_s = std::chrono::duration<double>(Clock::now() - tc0).count();
            const auto tr0 = Clock::now();
            io::MemoryOutputSink sink;
            render_chunked(*session, sink);
            const double r_s = std::chrono::duration<double>(Clock::now() - tr0).count();
            const double tot_s = std::chrono::duration<double>(Clock::now() - tv0).count();
            std::ostringstream vstem;
            vstem << o.stem << "_v" << std::setw(3) << std::setfill('0') << vi;
            write_pass_pfm(sink, PassKind::combined, o.out_dir / (vstem.str() + ".pfm"));
            report << "    {\"index\": " << vi << ", \"scene_id\": \"" << v_loaded.scene_id
                   << "\", \"compile_s\": " << c_s << ", \"render_s\": " << r_s
                   << ", \"total_s\": " << tot_s << "}"
                   << (vi + 1u < o.scalar_preview_scenes.size() ? "," : "") << "\n";
            std::cout << "[psycles_render_hf_scene] SCALAR_PREVIEW v" << vi
                      << " scene=" << v_loaded.scene_id
                      << " compile=" << c_s << "s render=" << r_s << "s total=" << tot_s << "s\n";
        }
        report << "  ]\n}\n";
        std::ofstream rf{o.out_dir / (o.stem + ".scalar_preview_receipt.json")};
        rf << report.str();
        return 0;
    }

    // Batch focus-sweep mode: fixed camera & lights, pull thin-lens focus distance across frames
    if (!o.focus_sweep_m.empty()) {
        double total_render_s = 0.0;
        for (std::size_t fi = 0u; fi < o.focus_sweep_m.size(); ++fi) {
            for (auto &[_, c] : loaded.beauty_scene.cameras) { c.focal_distance = o.focus_sweep_m[fi]; }
            loaded.beauty_scene.revision += 1u;
            std::ostringstream fstem;
            fstem << o.stem << "_f" << std::setw(3) << std::setfill('0') << fi;
            auto compiled = engine.compile_scene(loaded.beauty_scene);
            if (!compiled.ok()) { return 1; }
            auto session = engine.create_session(*compiled.scene, settings);
            const auto tr0 = Clock::now();
            io::MemoryOutputSink sink;
            render_chunked(*session, sink);
            total_render_s += std::chrono::duration<double>(Clock::now() - tr0).count();
            write_pass_pfm(sink, PassKind::combined, o.out_dir / (fstem.str() + ".pfm"));
        }
        std::cout << "[psycles_render_hf_scene] FOCUS_SWEEP OK frames=" << o.focus_sweep_m.size()
                  << " render=" << total_render_s << "s\n";
        return 0;
    }

    // Batch light-sweep mode: fixed camera & object, rotate all studio lights around vertical axis
    if (!o.light_sweep_angles_deg.empty()) {
        std::map<LightId, Mat4f> orig_light_xforms;
        for (const auto &[lid, ldesc] : loaded.beauty_scene.lights) {
            orig_light_xforms.emplace(lid, ldesc.transform);
        }
        double total_compile_s = 0.0;
        double total_render_s = 0.0;
        for (std::size_t fi = 0u; fi < o.light_sweep_angles_deg.size(); ++fi) {
            const Mat4f rz = make_rot_z_mat4(o.light_sweep_angles_deg[fi] * kDeg2Rad);
            for (auto &[lid, ldesc] : loaded.beauty_scene.lights) {
                ldesc.transform = mul_mat4(rz, orig_light_xforms.at(lid));
            }
            loaded.beauty_scene.revision += 1u;
            std::ostringstream fstem;
            fstem << o.stem << "_f" << std::setw(3) << std::setfill('0') << fi;
            const auto tc0 = Clock::now();
            auto compiled = engine.compile_scene(loaded.beauty_scene);
            if (!compiled.ok()) {
                for (const auto &d : compiled.diagnostics) { std::cerr << "compile error: " << d.message << "\n"; }
                return 1;
            }
            auto session = engine.create_session(*compiled.scene, settings);
            total_compile_s += std::chrono::duration<double>(Clock::now() - tc0).count();
            const auto tr0 = Clock::now();
            io::MemoryOutputSink sink;
            render_chunked(*session, sink);
            total_render_s += std::chrono::duration<double>(Clock::now() - tr0).count();
            write_pass_pfm(sink, PassKind::combined, o.out_dir / (fstem.str() + ".pfm"));
        }
        const double total_s = std::chrono::duration<double>(Clock::now() - t0).count();
        std::ofstream rf{o.out_dir / (o.stem + ".light_sweep_receipt.json")};
        rf << std::fixed << std::setprecision(4)
           << "{\n  \"scene_id\": \"" << loaded.scene_id << "\",\n  \"frames\": "
           << o.light_sweep_angles_deg.size() << ",\n  \"compile_s\": " << total_compile_s
           << ",\n  \"render_s\": " << total_render_s << ",\n  \"total_s\": " << total_s << "\n}\n";
        std::cout << "[psycles_render_hf_scene] LIGHT_SWEEP OK scene=" << loaded.scene_id
                  << " frames=" << o.light_sweep_angles_deg.size()
                  << " " << width << "x" << height << "@" << spp << "spp"
                  << " compile=" << total_compile_s << "s render=" << total_render_s
                  << "s total=" << total_s << "s\n";
        return 0;
    }

    // Batch turntable mode: render all requested object-Y yaw angles in one warm Device/Engine
    if (!o.turntable_angles_deg.empty()) {
        const Mat4f m_y2z = make_yup_to_zup_mat4();
        double total_compile_s = 0.0;
        double total_render_s = 0.0;
        double total_diag_s = 0.0;
        RenderSettings diag_settings{};
        diag_settings.full_extent = {.width = width, .height = height};
        diag_settings.window = settings.window;
        diag_settings.seed = seed;
        diag_settings.pixel_filter = PixelFilter::box;
        diag_settings.filter_width = 1.0f;
        diag_settings.integrator.max_bounces = 0u;
        diag_settings.integrator.diffuse_bounces = 0u;
        diag_settings.integrator.glossy_bounces = 0u;
        diag_settings.integrator.spectrum.plugin_name = eff_spectrum;
        diag_settings.passes = {{PassKind::combined, "phase_id", "", 4u}};

        for (std::size_t fi = 0u; fi < o.turntable_angles_deg.size(); ++fi) {
            const float ang_deg = o.turntable_angles_deg[fi];
            Vec3f rot = loaded.primary_rot_deg;
            rot.y += ang_deg;
            const Mat4f xform = mul_mat4(m_y2z, make_hf_trs(loaded.primary_pos, rot, loaded.primary_scale));
            loaded.beauty_scene.instances.at(loaded.primary_instance_id).transform = xform;
            loaded.beauty_scene.revision += 1u;
            loaded.phase_diag_scene.instances.at(loaded.primary_instance_id).transform = xform;
            loaded.phase_diag_scene.revision += 1u;

            std::ostringstream fstem;
            fstem << o.stem << "_f" << std::setw(3) << std::setfill('0') << fi;
            const std::string stem_i = fstem.str();

            const auto tc0 = Clock::now();
            auto compiled = engine.compile_scene(loaded.beauty_scene);
            if (!compiled.ok()) {
                for (const auto &d : compiled.diagnostics) { std::cerr << "compile error: " << d.message << "\n"; }
                return 1;
            }
            auto session = engine.create_session(*compiled.scene, settings);
            total_compile_s += std::chrono::duration<double>(Clock::now() - tc0).count();

            const auto tr0 = Clock::now();
            io::MemoryOutputSink sink;
            render_chunked(*session, sink);
            total_render_s += std::chrono::duration<double>(Clock::now() - tr0).count();
            write_pass_pfm(sink, PassKind::combined, o.out_dir / (stem_i + ".pfm"));
            if (!o.minimal_passes) {
                write_pass_pfm(sink, PassKind::depth, o.out_dir / (stem_i + ".depth.pfm"));
                write_pass_pfm(sink, PassKind::geometric_normal, o.out_dir / (stem_i + ".geometric_normal.pfm"));
                write_pass_pfm(sink, PassKind::normal, o.out_dir / (stem_i + ".normal.pfm"));
                write_pass_pfm(sink, PassKind::albedo, o.out_dir / (stem_i + ".albedo.pfm"));
            }

            if (!o.skip_phase_pass) {
                const auto td0 = Clock::now();
                auto dc = engine.compile_scene(loaded.phase_diag_scene);
                if (!dc.ok()) { return 1; }
                auto ds = engine.create_session(*dc.scene, diag_settings);
                io::MemoryOutputSink dsink;
                if (!ds->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, dsink)) {
                    throw std::runtime_error{"Turntable phase_diag failed"};
                }
                write_pass_pfm(dsink, PassKind::combined, o.out_dir / (stem_i + ".phase_id.pfm"));
                total_diag_s += std::chrono::duration<double>(Clock::now() - td0).count();
            }
        }
        const double total_s = std::chrono::duration<double>(Clock::now() - t0).count();
        const fs::path receipt_path = o.out_dir / (o.stem + ".turntable_receipt.json");
        {
            std::ofstream rf{receipt_path};
            rf << std::fixed << std::setprecision(4)
               << "{\n"
               << "  \"scene_id\": \"" << loaded.scene_id << "\",\n"
               << "  \"camera\": \"" << loaded.camera_name << "\",\n"
               << "  \"backend\": \"" << o.devices.backend << "\",\n"
               << "  \"mode\": \"" << o.mode << "\",\n"
               << "  \"material_uniforms\": " << (o.use_material_uniforms ? "true" : "false") << ",\n"
               << "  \"width\": " << width << ",\n"
               << "  \"height\": " << height << ",\n"
               << "  \"spp\": " << spp << ",\n"
               << "  \"frames\": " << o.turntable_angles_deg.size() << ",\n"
               << "  \"compile_s\": " << total_compile_s << ",\n"
               << "  \"render_s\": " << total_render_s << ",\n"
               << "  \"phase_diag_s\": " << total_diag_s << ",\n"
               << "  \"total_s\": " << total_s << "\n"
               << "}\n";
        }
        std::cout << "[psycles_render_hf_scene] TURNTABLE OK scene=" << loaded.scene_id
                  << " frames=" << o.turntable_angles_deg.size()
                  << " " << width << "x" << height << "@" << spp << "spp"
                  << " compile=" << total_compile_s << "s render=" << total_render_s
                  << "s diag=" << total_diag_s << "s total=" << total_s << "s\n";
        return 0;
    }

    // Single-frame render path
    const auto t_compile0 = Clock::now();
    auto compiled = engine.compile_scene(loaded.beauty_scene);
    if (!compiled.ok()) {
        for (const auto &d : compiled.diagnostics) { std::cerr << "compile error: " << d.message << "\n"; }
        return 1;
    }

    auto session = engine.create_session(*compiled.scene, settings);
    const double compile_s = std::chrono::duration<double>(Clock::now() - t_compile0).count();

    const auto t_render0 = Clock::now();
    io::MemoryOutputSink sink;
    render_chunked(*session, sink);
    const double render_s = std::chrono::duration<double>(Clock::now() - t_render0).count();

    write_pass_pfm(sink, PassKind::combined, o.out_dir / (o.stem + ".pfm"));
    if (!o.minimal_passes) {
        write_pass_pfm(sink, PassKind::depth, o.out_dir / (o.stem + ".depth.pfm"));
        write_pass_pfm(sink, PassKind::geometric_normal, o.out_dir / (o.stem + ".geometric_normal.pfm"));
        write_pass_pfm(sink, PassKind::normal, o.out_dir / (o.stem + ".normal.pfm"));
        write_pass_pfm(sink, PassKind::albedo, o.out_dir / (o.stem + ".albedo.pfm"));
        write_pass_pfm(sink, PassKind::diffuse_direct, o.out_dir / (o.stem + ".diffuse_direct.pfm"));
        write_pass_pfm(sink, PassKind::diffuse_indirect, o.out_dir / (o.stem + ".diffuse_indirect.pfm"));
        write_pass_pfm(sink, PassKind::glossy_direct, o.out_dir / (o.stem + ".glossy_direct.pfm"));
        write_pass_pfm(sink, PassKind::glossy_indirect, o.out_dir / (o.stem + ".glossy_indirect.pfm"));
    }

    double phase_s = 0.0;
    if (!o.skip_phase_pass) {
        const auto t_ph0 = Clock::now();
        auto diag_compiled = engine.compile_scene(loaded.phase_diag_scene);
        if (!diag_compiled.ok()) {
            for (const auto &d : diag_compiled.diagnostics) { std::cerr << "diag compile error: " << d.message << "\n"; }
            return 1;
        }
        RenderSettings diag_settings{};
        diag_settings.full_extent = {.width = width, .height = height};
        diag_settings.window = settings.window;
        diag_settings.seed = seed;
        diag_settings.pixel_filter = PixelFilter::box;
        diag_settings.filter_width = 1.0f;
        diag_settings.integrator.max_bounces = 0u;
        diag_settings.integrator.diffuse_bounces = 0u;
        diag_settings.integrator.glossy_bounces = 0u;
        diag_settings.integrator.spectrum.plugin_name = eff_spectrum;
        diag_settings.passes = {{PassKind::combined, "phase_id", "", 4u}};
        auto diag_session = engine.create_session(*diag_compiled.scene, diag_settings);
        io::MemoryOutputSink diag_sink;
        if (!diag_session->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, diag_sink)) {
            throw std::runtime_error{"Phase diagnostic render failed"};
        }
        write_pass_pfm(diag_sink, PassKind::combined, o.out_dir / (o.stem + ".phase_id.pfm"));

        if (!o.minimal_passes) {
            auto sculpt_compiled = engine.compile_scene(loaded.sculpt_diag_scene);
            if (!sculpt_compiled.ok()) {
                for (const auto &d : sculpt_compiled.diagnostics) { std::cerr << "sculpt diag compile error: " << d.message << "\n"; }
                return 1;
            }
            auto sculpt_session = engine.create_session(*sculpt_compiled.scene, diag_settings);
            io::MemoryOutputSink sculpt_sink;
            if (!sculpt_session->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, sculpt_sink)) {
                throw std::runtime_error{"Sculpt diagnostic render failed"};
            }
            write_pass_pfm(sculpt_sink, PassKind::combined, o.out_dir / (o.stem + ".sculpt_diag.pfm"));

            if (loaded.has_groove_ring) {
                auto grv_compiled = engine.compile_scene(loaded.groove_diag_scene);
                if (!grv_compiled.ok()) {
                    for (const auto &d : grv_compiled.diagnostics) { std::cerr << "groove diag compile error: " << d.message << "\n"; }
                    return 1;
                }
                auto grv_session = engine.create_session(*grv_compiled.scene, diag_settings);
                io::MemoryOutputSink grv_sink;
                if (!grv_session->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, grv_sink)) {
                    throw std::runtime_error{"Groove diagnostic render failed"};
                }
                write_pass_pfm(grv_sink, PassKind::combined, o.out_dir / (o.stem + ".groove_diag.pfm"));
            }
        }
        phase_s = std::chrono::duration<double>(Clock::now() - t_ph0).count();
    }

    const auto mem_info = device.query<luisa::compute::DeviceMemoryInfo>();
    double vram_used_mib = -1.0;
    double vram_total_mib = -1.0;
    if (mem_info) {
        if (mem_info->total_bytes.has_value()) {
            vram_total_mib = static_cast<double>(*mem_info->total_bytes) / (1024.0 * 1024.0);
        }
        if (mem_info->local_usage_bytes.has_value()) {
            vram_used_mib = static_cast<double>(*mem_info->local_usage_bytes) / (1024.0 * 1024.0);
        } else if (mem_info->total_bytes.has_value() && mem_info->free_bytes.has_value() &&
                   *mem_info->total_bytes >= *mem_info->free_bytes) {
            vram_used_mib =
                static_cast<double>(*mem_info->total_bytes - *mem_info->free_bytes) / (1024.0 * 1024.0);
        }
    }
    const double total_s = std::chrono::duration<double>(Clock::now() - t0).count();

    const fs::path receipt_path = o.out_dir / (o.stem + ".receipt.json");
    {
        std::ofstream rf{receipt_path};
        rf << std::fixed << std::setprecision(4)
           << "{\n"
           << "  \"scene_id\": \"" << loaded.scene_id << "\",\n"
           << "  \"camera\": \"" << loaded.camera_name << "\",\n"
           << "  \"backend\": \"" << o.devices.backend << "\",\n"
           << "  \"scheduler\": \"" << path_scheduler_name(cfg.scheduler) << "\",\n"
           << "  \"spectrum\": \"" << eff_spectrum << "\",\n"
           << "  \"lens\": \"" << o.lens_file.filename().string() << "\",\n"
           << "  \"mode\": \"" << o.mode << "\",\n"
           << "  \"width\": " << width << ",\n"
           << "  \"height\": " << height << ",\n"
           << "  \"spp\": " << spp << ",\n"
           << "  \"seed\": " << seed << ",\n"
           << "  \"max_bounces\": " << max_bounces << ",\n"
           << "  \"exposure_ev\": " << loaded.exposure_ev << ",\n"
           << "  \"emissive_mesh_faces\": " << loaded.emissive_mesh_faces << ",\n"
           << "  \"compile_s\": " << compile_s << ",\n"
           << "  \"render_s\": " << render_s << ",\n"
           << "  \"phase_diag_s\": " << phase_s << ",\n"
           << "  \"total_s\": " << total_s << ",\n"
           << "  \"vram_used_mib\": " << vram_used_mib << ",\n"
           << "  \"vram_total_mib\": " << vram_total_mib << "\n"
           << "}\n";
    }

    std::cout << "[psycles_render_hf_scene] OK scene=" << loaded.scene_id
              << " cam=" << loaded.camera_name
              << " backend=" << o.devices.backend
              << " scheduler=" << path_scheduler_name(cfg.scheduler)
              << " spectrum=" << eff_spectrum
              << (o.lens_file.empty() ? "" : (" lens=" + o.lens_file.filename().string()))
              << " mode=" << o.mode
              << " " << width << "x" << height << "@" << spp << "spp"
              << " compile=" << compile_s << "s render=" << render_s << "s"
              << " phase_diag=" << phase_s << "s vram_mib=" << vram_used_mib
              << " out=" << (o.out_dir / (o.stem + ".pfm")).string() << "\n";
    return 0;
}

} // namespace psycles::apps::hf
