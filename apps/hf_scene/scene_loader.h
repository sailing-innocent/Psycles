#pragma once

#include <psycles/core/math.h>
#include <psycles/scene/scene.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace psycles::apps::hf {

struct LoadedHfScene {
    scene::SceneSnapshot beauty_scene;
    scene::SceneSnapshot phase_diag_scene;
    scene::SceneSnapshot sculpt_diag_scene;
    scene::SceneSnapshot groove_diag_scene;
    bool has_groove_ring{false};
    float groove_ref_m{0.003f};
    bool has_primary_instance{false};
    scene::InstanceId primary_instance_id{};
    Vec3f primary_pos{0.0f, 0.0f, 0.0f};
    Vec3f primary_rot_deg{0.0f, 0.0f, 0.0f};
    Vec3f primary_scale{1.0f, 1.0f, 1.0f};
    std::string scene_id;
    std::string camera_name;
    std::uint32_t default_width{1024u};
    std::uint32_t default_height{1024u};
    std::uint32_t default_spp{512u};
    std::uint32_t default_seed{20261228u};
    std::uint32_t default_max_bounces{8u};
    std::uint32_t default_diffuse_bounces{4u};
    std::uint32_t default_glossy_bounces{4u};
    std::uint32_t default_transmission_bounces{6u};
    float exposure_ev{0.0f};
    std::uint32_t emissive_mesh_faces{0u};
    float default_sensor_diagonal_mm{41.30678f};
    float default_focus_distance_m{2.0f};
    std::string default_lens_file;
    float default_lens_stop_mm{0.0f};
};

[[nodiscard]] bool is_env_diag_mode(const std::string &mode) noexcept;
[[nodiscard]] scene::EmissionSampling parse_emission_sampling(const std::string &s) noexcept;

[[nodiscard]] LoadedHfScene load_hf_scene_ir(
    const std::filesystem::path &path,
    const std::string &mode,
    const std::string &camera_override,
    std::optional<std::uint32_t> height_override,
    bool use_material_uniforms = true,
    bool disable_mesh_emission = false);

} // namespace psycles::apps::hf
