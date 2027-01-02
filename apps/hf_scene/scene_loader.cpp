#include "scene_loader.h"
#include "aged_glaze_material.h"
#include "ceramic_materials.h"
#include "env_materials.h"
#include "phasetree_op_parser.h"
#include "scene_helpers.h"

#include <psycles/scene/phasetree.h>
#include <yyjson.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace psycles::apps::hf {

using namespace psycles;
using namespace psycles::scene;
namespace fs = std::filesystem;

[[nodiscard]] bool is_env_diag_mode(const std::string &mode) noexcept {
    return mode == "env_readback_a_rgb" || mode == "env_readback_a_alpha" ||
           mode == "env_readback_b_rgb" || mode == "env_readback_b_alpha" ||
           mode == "env_albedo" || mode == "env_roughness" ||
           mode == "env_normal" || mode == "env_ao" || mode == "mat_id";
}

[[nodiscard]] EmissionSampling parse_emission_sampling(const std::string &s) noexcept {
    const auto u = upper_ascii(s);
    if (u == "NONE" || u == "OFF" || u == "FALSE") return EmissionSampling::none;
    if (u == "FRONT") return EmissionSampling::front;
    if (u == "BACK") return EmissionSampling::back;
    if (u == "FRONT_BACK" || u == "BOTH") return EmissionSampling::front_back;
    return EmissionSampling::automatic;
}

[[nodiscard]] LoadedHfScene load_hf_scene_ir(
    const fs::path &path, const std::string &mode, const std::string &camera_override,
    std::optional<std::uint32_t> height_override, bool use_material_uniforms,
    bool disable_mesh_emission) {
    std::ifstream ifs{path, std::ios::binary};
    if (!ifs) {
        throw std::runtime_error{"Failed to open Scene IR file: " + path.string()};
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string raw = ss.str();

    yyjson_read_err err{};
    yyjson_doc *doc = yyjson_read_opts(
        const_cast<char *>(raw.data()), raw.size(), 0, nullptr, &err);
    if (!doc) {
        throw std::runtime_error{
            "JSON parse error in " + path.string() + ": " + (err.msg ? err.msg : "unknown")};
    }
    struct DocGuard { yyjson_doc *d; ~DocGuard() { yyjson_doc_free(d); } } guard{doc};

    yyjson_val *root = yyjson_doc_get_root(doc);
    if (!root || !yyjson_is_obj(root)) {
        throw std::runtime_error{"Scene IR root must be a JSON object"};
    }

    // Strict schema & version contract check (art-ceiling-20261228.md Decision A)
    const std::string schema = req_str(root, "schema", "root");
    if (schema != "hf.scene_ir") {
        throw std::runtime_error{"Unsupported Scene IR schema '" + schema + "' (expected 'hf.scene_ir')"};
    }
    yyjson_val *ver_val = yyjson_obj_get(root, "version");
    if (!ver_val || !yyjson_is_int(ver_val) || yyjson_get_int(ver_val) != 1) {
        throw std::runtime_error{"Unsupported Scene IR version (expected integer 1)"};
    }
    const std::string units = req_str(root, "units", "root");
    if (units != "meters") {
        throw std::runtime_error{"Unsupported Scene IR units '" + units + "' (expected 'meters')"};
    }
    yyjson_val *cs = req_obj(root, "coordinate_system", "root");
    const std::string handedness = req_str(cs, "handedness", "coordinate_system");
    const std::string up_axis = req_str(cs, "up_axis", "coordinate_system");
    if (handedness != "right_handed" || up_axis != "y_up") {
        throw std::runtime_error{"Expected right_handed y_up coordinate_system"};
    }

    LoadedHfScene out;
    out.scene_id = opt_str(root, "scene_id", "hf_scene");
    if (yyjson_val *rd = yyjson_obj_get(root, "render_defaults"); rd && yyjson_is_obj(rd)) {
        out.default_width = static_cast<std::uint32_t>(std::max(opt_int(rd, "width", 1024), 1));
        out.default_height = static_cast<std::uint32_t>(std::max(opt_int(rd, "height", 1024), 1));
        out.default_spp = static_cast<std::uint32_t>(std::max(opt_int(rd, "spp", 512), 1));
        out.default_seed = static_cast<std::uint32_t>(std::max(opt_int(rd, "seed", 20261228), 0));
        out.default_max_bounces = static_cast<std::uint32_t>(std::max(opt_int(rd, "max_bounces", 8), 0));
        out.default_diffuse_bounces = static_cast<std::uint32_t>(std::max(opt_int(rd, "diffuse_bounces", 4), 0));
        out.default_glossy_bounces = static_cast<std::uint32_t>(std::max(opt_int(rd, "glossy_bounces", 4), 0));
        out.default_transmission_bounces = static_cast<std::uint32_t>(std::max(opt_int(rd, "transmission_bounces", 6), 0));
    }

    // Resolve active camera vertical FOV early so pixel footprint (pixel_rad) is exact for Exp 06
    yyjson_val *cam_val_early = req_obj(root, "camera", "root");
    if (!camera_override.empty()) {
        if (yyjson_val *cams = yyjson_obj_get(root, "cameras"); cams && yyjson_is_obj(cams)) {
            if (yyjson_val *found = yyjson_obj_get(cams, camera_override.c_str()); found && yyjson_is_obj(found)) {
                cam_val_early = found;
            }
        }
    }
    const float early_vfov_deg = req_float(cam_val_early, "vertical_fov_deg", "camera");
    const std::uint32_t eff_h = std::max(height_override.value_or(out.default_height), 1u);
    const float pixel_rad =
        (2.0f * std::tan(0.5f * early_vfov_deg * kDeg2Rad)) / static_cast<float>(eff_h);

    // Parse materials
    yyjson_val *mats_obj = req_obj(root, "materials", "root");
    std::map<std::string, CeramicMaterialParams> mat_params;
    std::map<std::string, AgedGlaze06Params> aged06_params;
    std::map<std::string, EnvCraftMaterialParams> env_params;
    std::map<std::string, EmissionSampling> mat_emission_sampling;
    std::map<std::string, MaterialId> mat_ids;
    std::map<std::string, ImageId> craft_image_cache;
    std::uint64_t next_id = 1u;

    // Shared 1x1 neutral fallback atlases for env materials without custom hist_a / hist_b
    const ImageId neutral_hist_a_id{next_id++};
    const ImageId neutral_hist_b_id{next_id++};
    out.beauty_scene.images.emplace(
        neutral_hist_a_id, make_neutral_env_atlas_image_desc("env_neutral_a", {0.82f, 0.0f, 0.0f}, 0.0f));
    out.beauty_scene.images.emplace(
        neutral_hist_b_id, make_neutral_env_atlas_image_desc("env_neutral_b", {0.0f, 0.0f, 0.0f}, 1.0f));

    auto register_craft_png = [&](const std::string &raw_path) -> std::uint64_t {
        if (raw_path.empty()) { return 0u; }
        fs::path img_path{raw_path};
        if (img_path.is_relative()) {
            img_path = path.parent_path() / img_path;
        }
        const std::string key = fs::weakly_canonical(img_path).string();
        if (const auto it = craft_image_cache.find(key); it != craft_image_cache.end()) {
            return it->second.value;
        }
        std::ifstream img_ifs{img_path, std::ios::binary | std::ios::ate};
        if (!img_ifs) {
            throw std::runtime_error{"Failed to open craft map PNG: " + img_path.string()};
        }
        const auto sz = img_ifs.tellg();
        if (sz <= 0) {
            throw std::runtime_error{"Craft map PNG is empty: " + img_path.string()};
        }
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
        img_ifs.seekg(0);
        if (!img_ifs.read(reinterpret_cast<char *>(bytes.data()), sz)) {
            throw std::runtime_error{"Failed reading craft map PNG: " + img_path.string()};
        }
        const ImageId iid{next_id++};
        ImageDesc desc{};
        desc.name = img_path.filename().string();
        desc.source_format = "png";
        desc.color_space = ImageColorSpace::data;
        desc.alpha_type = ImageAlphaType::channel_packed;
        desc.source_path = img_path.string();
        desc.encoded_data = std::move(bytes);
        desc.first_row_at_v_zero = true;
        out.beauty_scene.images.emplace(iid, std::move(desc));
        craft_image_cache.emplace(key, iid);
        return iid.value;
    };

    yyjson_obj_iter mat_it = yyjson_obj_iter_with(mats_obj);
    while (yyjson_val *k = yyjson_obj_iter_next(&mat_it)) {
        yyjson_val *mv = yyjson_obj_iter_get_val(k);
        if (!yyjson_is_obj(mv)) { continue; }
        CeramicMaterialParams p;
        p.name = yyjson_get_str(k);
        p.archetype = opt_str(mv, "archetype", "MAT_STONEWARE_BISQUE");
        p.base_color = opt_vec3(mv, "base_color_linear", p.base_color);
        p.secondary_color = opt_vec3(mv, "secondary_color_linear", p.base_color);
        p.pooling_color = opt_vec3(mv, "pooling_color_linear", p.pooling_color);
        p.edge_patina_color = opt_vec3(mv, "edge_patina_color_linear", p.edge_patina_color);
        p.roughness = opt_float(mv, "roughness", p.roughness);
        p.metallic = opt_float(mv, "metallic", p.metallic);
        p.ior = opt_float(mv, "ior", p.ior);
        p.specular_ior_level = opt_float(mv, "specular_ior_level", p.specular_ior_level);
        p.coat_weight = opt_float(mv, "coat_weight", p.coat_weight);
        p.coat_roughness = opt_float(mv, "coat_roughness", p.coat_roughness);
        p.coat_ior = opt_float(mv, "coat_ior", p.coat_ior);
        p.emission_strength = opt_float(mv, "emission_strength", p.emission_strength);
        p.transmission_weight = opt_float(mv, "transmission_weight", p.transmission_weight);
        p.thin_film_thickness_nm = opt_float(mv, "thin_film_thickness_nm", p.thin_film_thickness_nm);
        p.thin_film_ior = opt_float(mv, "thin_film_ior", p.thin_film_ior);
        p.dispersion_abbe = opt_float(mv, "dispersion_abbe", p.dispersion_abbe);
        p.use_mesh_attrs = opt_bool(mv, "use_mesh_attrs", p.use_mesh_attrs);
        if (yyjson_val *craft = yyjson_obj_get(mv, "craft"); craft && yyjson_is_obj(craft)) {
            p.grain_scale = opt_float(craft, "grain_scale", p.grain_scale);
            p.grain_bump_strength = opt_float(craft, "grain_bump_strength", p.grain_bump_strength);
            p.grain_bump_distance = opt_float(craft, "grain_bump_distance", p.grain_bump_distance);
            p.speckle_scale = opt_float(craft, "speckle_scale", p.speckle_scale);
            p.speckle_strength = opt_float(craft, "speckle_strength", p.speckle_strength);
            p.crackle_scale = opt_float(craft, "crackle_scale", p.crackle_scale);
            p.crackle_width = opt_float(craft, "crackle_width", p.crackle_width);
            p.crackle_darken = opt_float(craft, "crackle_darken", p.crackle_darken);
            p.crackle_bump_strength = opt_float(craft, "crackle_bump_strength", p.crackle_bump_strength);
            p.brush_scale = opt_float(craft, "brush_scale", p.brush_scale);
            p.brush_strength = opt_float(craft, "brush_strength", p.brush_strength);
            p.brush_bump_strength = opt_float(craft, "brush_bump_strength", p.brush_bump_strength);
            p.brush_bump_distance = opt_float(craft, "brush_bump_distance", p.brush_bump_distance);
            p.pooling_strength = opt_float(craft, "pooling_strength", p.pooling_strength);
            p.edge_patina_width = opt_float(craft, "edge_patina_width", p.edge_patina_width);
            p.edge_patina_strength = opt_float(craft, "edge_patina_strength", p.edge_patina_strength);
            p.optical_pool_ratio = opt_float(craft, "optical_pool_ratio", p.optical_pool_ratio);
            p.optical_pool_ref_m = opt_float(craft, "optical_pool_ref_m", p.optical_pool_ref_m);
            p.optical_pool_tau_rgb = opt_vec3(craft, "optical_pool_tau_rgb", p.optical_pool_tau_rgb);
            p.optical_pool_force_eval = opt_bool(craft, "optical_pool_force_eval", p.optical_pool_force_eval);
            p.groove_pool_ref_m = opt_float(craft, "groove_pool_ref_m", p.groove_pool_ref_m);
            p.groove_pool_tau_rgb = opt_vec3(craft, "groove_pool_tau_rgb", p.groove_pool_tau_rgb);
            p.groove_pool_neutral_match_y = opt_bool(craft, "groove_pool_neutral_match_y", p.groove_pool_neutral_match_y);
            p.groove_pool_force_eval = opt_bool(craft, "groove_pool_force_eval", p.groove_pool_force_eval);
            if (p.groove_pool_ref_m > 1.0e-6f) {
                out.groove_ref_m = p.groove_pool_ref_m;
            }
            p.crack_map_image_id = register_craft_png(opt_str(craft, "crack_map_path", ""));
            p.fracture_attr_map_image_id = register_craft_png(opt_str(craft, "fracture_attr_map_path", ""));
            p.crown_map_eu = opt_vec3(craft, "crown_map_eu", p.crown_map_eu);
            p.crown_map_ev = opt_vec3(craft, "crown_map_ev", p.crown_map_ev);
            p.crown_map_extent_m = opt_float(craft, "crown_map_extent_m", p.crown_map_extent_m);
            p.crown_map_y_min = opt_float(craft, "crown_map_y_min", p.crown_map_y_min);
            p.crack_map_darken = opt_float(craft, "crack_map_darken", p.crack_map_darken);
            p.crack_map_bump_strength = opt_float(craft, "crack_map_bump_strength", p.crack_map_bump_strength);
            p.crack_map_coat_bump_strength = opt_float(craft, "crack_map_coat_bump_strength", p.crack_map_coat_bump_strength);
            p.fracture_age = opt_float(craft, "fracture_age", p.fracture_age);
            p.fracture_exposure = opt_float(craft, "fracture_exposure", p.fracture_exposure);
            p.fracture_abrasion = opt_float(craft, "fracture_abrasion", p.fracture_abrasion);
            p.fracture_deposition = opt_float(craft, "fracture_deposition", p.fracture_deposition);
            p.fracture_sidewall_rough_delta = opt_float(craft, "fracture_sidewall_rough_delta", p.fracture_sidewall_rough_delta);
            p.fracture_sidewall_coat_scale = opt_float(craft, "fracture_sidewall_coat_scale", p.fracture_sidewall_coat_scale);
            p.fracture_sidewall_tint = opt_float(craft, "fracture_sidewall_tint", p.fracture_sidewall_tint);
            p.fracture_clay_boundary_grit = opt_float(craft, "fracture_clay_boundary_grit", p.fracture_clay_boundary_grit);
            p.fracture_residual_thin_glaze = opt_float(craft, "fracture_residual_thin_glaze", p.fracture_residual_thin_glaze);
            p.fracture_crack_deposit = opt_float(craft, "fracture_crack_deposit", p.fracture_crack_deposit);
            p.weather_env_map_image_id = register_craft_png(opt_str(craft, "weather_env_map_path", ""));
            p.weather_wear_map_image_id = register_craft_png(opt_str(craft, "weather_wear_map_path", ""));
            p.weather_uv_mode = opt_str(craft, "weather_uv_mode", p.weather_uv_mode);
            p.weather_map_r_max_m = opt_float(craft, "weather_map_r_max_m", p.weather_map_r_max_m);
            p.weather_exposure_strength = opt_float(craft, "weather_exposure_strength", p.weather_exposure_strength);
            p.weather_runoff_strength = opt_float(craft, "weather_runoff_strength", p.weather_runoff_strength);
            p.weather_grip_strength = opt_float(craft, "weather_grip_strength", p.weather_grip_strength);
            p.weather_deposit_strength = opt_float(craft, "weather_deposit_strength", p.weather_deposit_strength);
            p.weather_mottle_strength = opt_float(craft, "weather_mottle_strength", p.weather_mottle_strength);
            p.weather_pinhole_strength = opt_float(craft, "weather_pinhole_strength", p.weather_pinhole_strength);
            p.paint_underside_color = opt_vec3(craft, "paint_underside_color_linear", p.paint_underside_color);
            p.paint_brush_strength = opt_float(craft, "paint_brush_strength", p.paint_brush_strength);
            p.paint_scratch_strength = opt_float(craft, "paint_scratch_strength", p.paint_scratch_strength);
            p.paint_edge_wear = opt_float(craft, "paint_edge_wear", p.paint_edge_wear);
        }
        AgedGlaze06Params a6{};
        a6.name = p.name;
        a6.archetype = p.archetype;
        a6.base_color = p.base_color;
        a6.roughness = p.roughness;
        a6.metallic = p.metallic;
        a6.ior = p.ior;
        a6.specular_ior_level = p.specular_ior_level;
        a6.coat_weight = p.coat_weight;
        a6.coat_roughness = p.coat_roughness;
        a6.coat_ior = p.coat_ior;
        a6.pixel_rad = pixel_rad;
        a6.a0_brush_scale = p.brush_scale;
        a6.a0_edge_patina_width = p.edge_patina_width;
        a6.a0_edge_patina_strength = p.edge_patina_strength;
        if (yyjson_val *g6 = yyjson_obj_get(mv, "glaze06"); g6 && yyjson_is_obj(g6)) {
            a6.coat_tint = opt_vec3(g6, "coat_tint", a6.coat_tint);
            a6.body_rough_spread = opt_float(g6, "body_rough_spread", a6.body_rough_spread);
            a6.coat_rough_lo_mul = opt_float(g6, "coat_rough_lo_mul", a6.coat_rough_lo_mul);
            a6.coat_rough_hi_mul = opt_float(g6, "coat_rough_hi_mul", a6.coat_rough_hi_mul);
            a6.kiln_mottle_strength = opt_float(g6, "kiln_mottle_strength", a6.kiln_mottle_strength);
            a6.macro_body_bump_strength = opt_float(g6, "macro_body_bump_strength", a6.macro_body_bump_strength);
            a6.macro_coat_bump_strength = opt_float(g6, "macro_coat_bump_strength", a6.macro_coat_bump_strength);
            a6.macro_bump_distance = opt_float(g6, "macro_bump_distance", a6.macro_bump_distance);
            a6.iron_scale = opt_float(g6, "iron_scale", a6.iron_scale);
            a6.iron_strength = opt_float(g6, "iron_strength", a6.iron_strength);
            a6.iron_feature_m = opt_float(g6, "iron_feature_m", a6.iron_feature_m);
            a6.pinhole_scale = opt_float(g6, "pinhole_scale", a6.pinhole_scale);
            a6.pinhole_strength = opt_float(g6, "pinhole_strength", a6.pinhole_strength);
            a6.pinhole_bump_strength = opt_float(g6, "pinhole_bump_strength", a6.pinhole_bump_strength);
            a6.pinhole_feature_m = opt_float(g6, "pinhole_feature_m", a6.pinhole_feature_m);
            a6.peel_scale = opt_float(g6, "peel_scale", a6.peel_scale);
            a6.peel_coat_bump = opt_float(g6, "peel_coat_bump", a6.peel_coat_bump);
            a6.peel_body_bump = opt_float(g6, "peel_body_bump", a6.peel_body_bump);
            a6.peel_rough_var = opt_float(g6, "peel_rough_var", a6.peel_rough_var);
            a6.peel_feature_m = opt_float(g6, "peel_feature_m", a6.peel_feature_m);
            a6.pit_scale = opt_float(g6, "pit_scale", a6.pit_scale);
            a6.pit_cluster_scale = opt_float(g6, "pit_cluster_scale", a6.pit_cluster_scale);
            a6.pit_strength = opt_float(g6, "pit_strength", a6.pit_strength);
            a6.pit_coat_bump = opt_float(g6, "pit_coat_bump", a6.pit_coat_bump);
            a6.pit_rough_boost = opt_float(g6, "pit_rough_boost", a6.pit_rough_boost);
            a6.pit_feature_m = opt_float(g6, "pit_feature_m", a6.pit_feature_m);
            a6.fog_scale = opt_float(g6, "fog_scale", a6.fog_scale);
            a6.fog_strength = opt_float(g6, "fog_strength", a6.fog_strength);
            a6.footprint_filter_scale = opt_float(g6, "footprint_filter_scale", a6.footprint_filter_scale);
            a6.toksvig_peel_rough = opt_float(g6, "toksvig_peel_rough", a6.toksvig_peel_rough);
            a6.toksvig_pit_rough = opt_float(g6, "toksvig_pit_rough", a6.toksvig_pit_rough);
            a6.toksvig_pin_rough = opt_float(g6, "toksvig_pin_rough", a6.toksvig_pin_rough);
            a6.zone_map_image_id = register_craft_png(opt_str(g6, "zone_map_path", ""));
            a6.zone_u_bounds = opt_vec3(g6, "zone_u_bounds", a6.zone_u_bounds);
            a6.zone_v_bounds = opt_vec3(g6, "zone_v_bounds", a6.zone_v_bounds);
            a6.zone_exposure_strength = opt_float(g6, "zone_exposure_strength", a6.zone_exposure_strength);
            a6.zone_grip_strength = opt_float(g6, "zone_grip_strength", a6.zone_grip_strength);
            a6.zone_groove_strength = opt_float(g6, "zone_groove_strength", a6.zone_groove_strength);
            a6.zone_leeward_strength = opt_float(g6, "zone_leeward_strength", a6.zone_leeward_strength);
            a6.zone_grip_coat_rough = opt_float(g6, "zone_grip_coat_rough", a6.zone_grip_coat_rough);
            a6.zone_grip_coat_weight = opt_float(g6, "zone_grip_coat_weight", a6.zone_grip_coat_weight);
            a6.zone_groove_y_max = opt_float(g6, "zone_groove_y_max", a6.zone_groove_y_max);
            a6.zone_groove_tau_rgb = opt_vec3(g6, "zone_groove_tau_rgb", a6.zone_groove_tau_rgb);
            a6.hat07_runoff_strength = opt_float(g6, "hat07_runoff_strength", a6.hat07_runoff_strength);
            a6.hat07_deposit_strength = opt_float(g6, "hat07_deposit_strength", a6.hat07_deposit_strength);
            a6.hat07_rub_strength = opt_float(g6, "hat07_rub_strength", a6.hat07_rub_strength);
            if (yyjson_obj_get(g6, "mottle_deep_color_linear")) {
                a6.mottle_deep_color = opt_vec3(g6, "mottle_deep_color_linear", a6.base_color);
            }
            if (yyjson_obj_get(g6, "mottle_light_color_linear")) {
                a6.mottle_light_color = opt_vec3(g6, "mottle_light_color_linear", a6.base_color);
            }
            if (yyjson_obj_get(g6, "fog_color_linear")) {
                a6.fog_color = opt_vec3(g6, "fog_color_linear", a6.base_color);
            }
            if (yyjson_obj_get(g6, "runoff_rim_color_linear")) {
                a6.runoff_rim_color = opt_vec3(g6, "runoff_rim_color_linear", {0.105f, 0.065f, 0.026f});
            }
            if (yyjson_obj_get(g6, "rub_color_linear")) {
                a6.rub_color = opt_vec3(g6, "rub_color_linear", {0.50f, 0.36f, 0.17f});
            }
            if (yyjson_obj_get(g6, "deposit_color_linear")) {
                a6.deposit_color = opt_vec3(g6, "deposit_color_linear", {0.165f, 0.125f, 0.072f});
            }
            a6.ink_strength = opt_float(g6, "ink_strength", a6.ink_strength);
            a6.ink_color = opt_vec3(g6, "ink_color_linear", a6.ink_color);
            a6.ink_roughness = opt_float(g6, "ink_roughness", a6.ink_roughness);
            a6.ink_coat_scale = opt_float(g6, "ink_coat_scale", a6.ink_coat_scale);
        }
        const MaterialId mid{next_id++};
        mat_params.emplace(p.name, p);
        aged06_params.emplace(p.name, a6);
        mat_emission_sampling.emplace(p.name, parse_emission_sampling(opt_str(mv, "emission_sampling", "automatic")));

        EnvCraftMaterialParams ep{};
        ep.name = p.name;
        ep.archetype = p.archetype;
        ep.color_a = p.base_color;
        ep.color_b = p.secondary_color;
        ep.color_c = p.edge_patina_color;
        ep.color_d = p.pooling_color;
        ep.roughness_a = p.roughness;
        ep.roughness_b = p.roughness;
        ep.metallic = p.metallic;
        ep.specular_ior_level = p.specular_ior_level;
        ep.coat_weight = p.coat_weight;
        ep.coat_roughness = p.coat_roughness;
        ep.emission_strength = p.emission_strength;
        ep.bump_strength = p.grain_bump_strength;
        ep.bump_distance_m = p.grain_bump_distance;
        ep.ring_freq = p.grain_scale;
        ep.mat_family_id = opt_float(mv, "mat_family_id",
            (p.archetype == "MAT_ENV_TIMBER_LACQUER" || p.archetype == "MAT_AGED_WOOD") ? 2.0f :
            (p.archetype == "MAT_ENV_KILN_MASONRY" || p.archetype == "MAT_KILN_BRICK") ? 3.0f :
            (p.archetype == "MAT_ENV_LIME_PLASTER" || p.archetype == "MAT_LIME_PLASTER") ? 4.0f :
            (p.archetype == "MAT_ENV_KILN_EMBER" || p.archetype == "MAT_EMISSIVE_EMBER") ? 5.0f :
            (p.archetype == "MAT_AGED_GLAZE_06" || p.archetype == "MAT_GOLDEN_GLAZE_07" ||
             p.archetype == "MAT_CRACKLED_GLAZE" || p.archetype == "MAT_REPAIR_PAINT" ||
             p.archetype == "MAT_STONEWARE_BISQUE") ? 1.0f : 6.0f);
        ep.mat_object_tag = opt_float(mv, "mat_object_tag", 1.0f);
        if (yyjson_val *ec = yyjson_obj_get(mv, "env_craft"); ec && yyjson_is_obj(ec)) {
            ep.color_a = opt_vec3(ec, "color_a", ep.color_a);
            ep.color_b = opt_vec3(ec, "color_b", ep.color_b);
            ep.color_c = opt_vec3(ec, "color_c", ep.color_c);
            ep.color_d = opt_vec3(ec, "color_d", ep.color_d);
            ep.color_e = opt_vec3(ec, "color_e", ep.color_e);
            ep.color_f = opt_vec3(ec, "color_f", ep.color_f);
            ep.color_g = opt_vec3(ec, "color_g", ep.color_g);
            ep.roughness_a = opt_float(ec, "roughness_a", ep.roughness_a);
            ep.roughness_b = opt_float(ec, "roughness_b", ep.roughness_b);
            ep.roughness_burnish = opt_float(ec, "roughness_burnish", ep.roughness_burnish);
            ep.specular_ior_level = opt_float(ec, "specular_ior_level", ep.specular_ior_level);
            ep.coat_weight = opt_float(ec, "coat_weight", ep.coat_weight);
            ep.coat_roughness = opt_float(ec, "coat_roughness", ep.coat_roughness);
            ep.metallic = opt_float(ec, "metallic", ep.metallic);
            ep.emission_strength = opt_float(ec, "emission_strength", ep.emission_strength);
            ep.grain_axis = opt_float(ec, "grain_axis", ep.grain_axis);
            ep.ring_freq = opt_float(ec, "ring_freq", ep.ring_freq);
            ep.detail_scale = opt_float(ec, "detail_scale", ep.detail_scale);
            ep.bump_strength = opt_float(ec, "bump_strength", ep.bump_strength);
            ep.bump_distance_m = opt_float(ec, "bump_distance_m", ep.bump_distance_m);
            ep.groove_depth_m = opt_float(ec, "groove_depth_m", ep.groove_depth_m);
            ep.end_grain_strength = opt_float(ec, "end_grain_strength", ep.end_grain_strength);
            ep.history_enable = opt_float(ec, "history_enable", ep.history_enable);
            ep.mat_family_id = opt_float(ec, "mat_family_id", ep.mat_family_id);
            ep.mat_object_tag = opt_float(ec, "mat_object_tag", ep.mat_object_tag);
            const std::uint64_t ha_id = register_craft_png(opt_str(ec, "hist_a_path", ""));
            const std::uint64_t hb_id = register_craft_png(opt_str(ec, "hist_b_path", ""));
            ep.hist_a_image_id = (ha_id != 0u) ? ha_id : neutral_hist_a_id.value;
            ep.hist_b_image_id = (hb_id != 0u) ? hb_id : neutral_hist_b_id.value;
        } else {
            ep.hist_a_image_id = neutral_hist_a_id.value;
            ep.hist_b_image_id = neutral_hist_b_id.value;
        }
        env_params.emplace(p.name, ep);
        mat_ids.emplace(p.name, mid);
    }

    // Lazily emit Cycles shader graphs ONLY for materials actually referenced
    // by the floor or active PhaseTree phases (slashes PTX size & JIT time 4x!).
    std::map<std::string, bool> mat_emitted;
    const bool is_weather_debug = (mode == "roughness" || mode == "fields_env" || mode == "fields_wear");
    const bool is_env_diag = is_env_diag_mode(mode);
    const bool is_flat_mat = (mode == "flat_mat");
    const bool is_clay_042 = (mode == "clay_042");
    auto ensure_material = [&](const std::string &mname) -> MaterialId {
        const auto mit = mat_ids.find(mname);
        if (mit == mat_ids.end()) {
            throw std::runtime_error{"Scene IR references unknown material: " + mname};
        }
        if (!mat_emitted[mname]) {
            auto mp = mat_params.at(mname);
            auto a6 = aged06_params.at(mname);
            auto ep = env_params.at(mname);
            EmissionSampling em_samp = mat_emission_sampling.at(mname);
            const bool is_env_arch = is_env_craft_archetype(mp.archetype);
            const bool is_ember_mat = (mp.archetype == "MAT_ENV_KILN_EMBER" || mp.archetype == "MAT_EMISSIVE_EMBER");
            const bool is_g06_07 = (mp.archetype == "MAT_AGED_GLAZE_06" || mp.archetype == "MAT_GOLDEN_GLAZE_07");
            const bool is_workshop_arch =
                (mp.archetype == "MAT_AGED_WOOD" || mp.archetype == "MAT_LIME_PLASTER" ||
                 mp.archetype == "MAT_KILN_BRICK" || mp.archetype == "MAT_BLUE_TILE" ||
                 mp.archetype == "MAT_LEAF_GOLD" || mp.archetype == "MAT_BAMBOO" ||
                 mp.archetype == "MAT_EMISSIVE_EMBER" || mp.archetype == "MAT_CALIBRATION" ||
                 mp.archetype == "MAT_GEM_CRYSTAL");

            if (is_flat_mat) {
                // Spike 08 §5.3 Step B: disable micro-normals across ALL materials!
                mp.grain_bump_strength = 0.0f;
                mp.brush_bump_strength = 0.0f;
                mp.crackle_bump_strength = 0.0f;
                mp.crack_map_bump_strength = 0.0f;
                mp.crack_map_coat_bump_strength = 0.0f;
                a6.macro_body_bump_strength = 0.0f;
                a6.macro_coat_bump_strength = 0.0f;
                a6.peel_coat_bump = 0.0f;
                a6.peel_body_bump = 0.0f;
                a6.pit_coat_bump = 0.0f;
                a6.pinhole_bump_strength = 0.0f;
                ep.bump_strength = 0.0f;
            }
            if (disable_mesh_emission && is_ember_mat) {
                mp.emission_strength = 0.0f;
                ep.emission_strength = 0.0f;
                em_samp = EmissionSampling::none;
            }

            ShaderGraph sg;
            if (mode == "mat_id") {
                sg = build_mat_id_graph(ep.mat_family_id, ep.mat_object_tag);
                em_samp = EmissionSampling::none;
            } else if (is_clay_042) {
                if (is_ember_mat && !disable_mesh_emission) {
                    if (is_env_arch) {
                        const ImageId uid{next_id++};
                        out.beauty_scene.images.emplace(uid, make_uniform_strip_image_desc(mname, pack_env_craft_uniforms(ep)));
                        ep.uniform_image_id = uid.value;
                        sg = build_step_a_clay042_graph(true, &ep);
                    } else {
                        sg = build_ceramic_material_graph(mp);
                    }
                } else {
                    sg = build_step_a_clay042_graph(false, nullptr);
                    em_samp = EmissionSampling::none;
                }
            } else if (is_env_arch) {
                const ImageId uid{next_id++};
                out.beauty_scene.images.emplace(
                    uid, make_uniform_strip_image_desc(mname, pack_env_craft_uniforms(ep)));
                ep.uniform_image_id = uid.value;
                if (is_env_diag) {
                    sg = build_env_readback_graph(ep, mode, is_flat_mat);
                    em_samp = EmissionSampling::none;
                } else {
                    sg = build_env_craft_material_graph(ep, is_flat_mat, disable_mesh_emission);
                }
            } else {
                if (use_material_uniforms && (mode == "beauty" || is_flat_mat) && !is_workshop_arch) {
                    if (is_g06_07) {
                        const ImageId uid{next_id++};
                        out.beauty_scene.images.emplace(
                            uid, make_uniform_strip_image_desc(mname, pack_aged_glaze_06_uniforms(a6, &mp)));
                        a6.uniform_image_id = uid.value;
                    } else if (mp.archetype == "MAT_REPAIR_PAINT" ||
                               (mp.archetype != "MAT_CRACKLED_GLAZE" && mp.coat_weight <= 0.25f &&
                                mp.archetype != "MAT_STUDIO_SWEEP" && mp.archetype != "MAT_GREY_CLAY" &&
                                mp.archetype != "MAT_HAMMERED_BRONZE" && mp.metallic <= 0.5f)) {
                        const ImageId uid{next_id++};
                        out.beauty_scene.images.emplace(
                            uid, make_uniform_strip_image_desc(mname, pack_ceramic_material_uniforms(mp)));
                        mp.uniform_image_id = uid.value;
                    }
                }
                sg = (mode == "glaze06_bsdf")
                    ? build_aged_glaze_06_bsdf_diag_graph(a6, !is_g06_07, &mp)
                    : (mode == "glaze06_zones")
                        ? build_aged_glaze_06_zones_diag_graph(a6, &mp)
                        : is_weather_debug
                            ? build_weathering_debug_graph(mp, mode)
                            : (is_g06_07
                                   ? build_aged_glaze_06_graph(a6, &mp)
                                   : build_ceramic_material_graph(mp));
            }
            MaterialDesc mdesc{};
            mdesc.name = mname;
            mdesc.shader = std::move(sg);
            mdesc.emission_sampling = em_samp;
            mdesc.dispersion_abbe = mp.dispersion_abbe;
            out.beauty_scene.materials.emplace(mit->second, std::move(mdesc));
            mat_emitted[mname] = true;
        }
        return mit->second;
    };

    MaterialId clay_mat_id{};
    if (auto it = mat_ids.find("grey_clay_override"); it != mat_ids.end()) {
        clay_mat_id = it->second;
    } else {
        CeramicMaterialParams clay_p;
        clay_p.name = "grey_clay_override";
        clay_p.archetype = "MAT_GREY_CLAY";
        clay_p.base_color = {0.42f, 0.41f, 0.39f};
        clay_p.roughness = 0.72f;
        clay_mat_id = MaterialId{next_id++};
        mat_params.emplace(clay_p.name, clay_p);
        aged06_params.emplace(clay_p.name, AgedGlaze06Params{.name = clay_p.name, .archetype = clay_p.archetype});
        mat_ids.emplace(clay_p.name, clay_mat_id);
    }
    if (mode == "clay") {
        ensure_material("grey_clay_override");
    }

    // Environment & World dome (supports constant studio dome OR physical sky gradient + sun glow)
    yyjson_val *env = req_obj(root, "environment", "root");
    const Vec3f dome_col = opt_vec3(env, "dome_color_linear", {0.5f, 0.5f, 0.5f});
    const float dome_str = opt_float(env, "dome_strength", 1.0f);
    const MaterialId world_mat_id{next_id++};
    if (is_env_diag) {
        out.beauty_scene.materials.emplace(
            world_mat_id, MaterialDesc{.name = "diag_black_world", .shader = build_world_dome_graph({0.0f, 0.0f, 0.0f}, 1.0f)});
    } else if (yyjson_obj_get(env, "horizon_color_linear") && yyjson_obj_get(env, "zenith_color_linear")) {
        const Vec3f hor_c = req_vec3(env, "horizon_color_linear", "environment");
        const Vec3f zen_c = req_vec3(env, "zenith_color_linear", "environment");
        const Vec3f grd_c = opt_vec3(env, "ground_color_linear", {0.06f, 0.055f, 0.05f});
        const Vec3f sun_d_yup = opt_vec3(env, "sun_glow_dir", {0.0f, 0.0f, 0.0f});
        const Vec3f sun_c = opt_vec3(env, "sun_glow_color", {0.0f, 0.0f, 0.0f});
        out.beauty_scene.materials.emplace(
            world_mat_id,
            MaterialDesc{
                .name = "workshop_sky_gradient",
                .shader = build_sky_gradient_world_graph(
                    hor_c, zen_c, grd_c, yup_to_zup(sun_d_yup), sun_c, dome_str)});
    } else {
        out.beauty_scene.materials.emplace(
            world_mat_id, MaterialDesc{.name = "studio_world_dome", .shader = build_world_dome_graph(dome_col, dome_str)});
    }
    out.beauty_scene.world_shader = world_mat_id;
    out.beauty_scene.world_sampling = WorldSampling::automatic;
    out.beauty_scene.revision = 1u;

    // Phase & Sculpt diagnostic scene materials
    const MaterialId diag_pt_mat{1u}, diag_bg_mat{2u};
    out.phase_diag_scene.revision = 1u;
    out.phase_diag_scene.materials.emplace(
        diag_pt_mat, MaterialDesc{.name = "diag_pt", .shader = build_phase_diagnostic_graph(true)});
    out.phase_diag_scene.materials.emplace(
        diag_bg_mat, MaterialDesc{.name = "diag_bg", .shader = build_phase_diagnostic_graph(false)});
    out.phase_diag_scene.world_shader = diag_bg_mat;

    out.sculpt_diag_scene.revision = 1u;
    out.sculpt_diag_scene.materials.emplace(
        diag_pt_mat, MaterialDesc{.name = "sculpt_diag_pt", .shader = build_sculpt_diagnostic_graph(true)});
    out.sculpt_diag_scene.materials.emplace(
        diag_bg_mat, MaterialDesc{.name = "sculpt_diag_bg", .shader = build_sculpt_diagnostic_graph(false)});
    out.sculpt_diag_scene.world_shader = diag_bg_mat;

    out.groove_diag_scene.revision = 1u;
    out.groove_diag_scene.materials.emplace(
        diag_pt_mat, MaterialDesc{.name = "groove_diag_pt", .shader = build_groove_diagnostic_graph(true, out.groove_ref_m)});
    out.groove_diag_scene.materials.emplace(
        diag_bg_mat, MaterialDesc{.name = "groove_diag_bg", .shader = build_groove_diagnostic_graph(false, out.groove_ref_m)});
    out.groove_diag_scene.world_shader = diag_bg_mat;

    // Studio floor quad (HF Y=y_m -> Psycles Z=y_m)
    yyjson_val *floor_obj = req_obj(env, "floor", "environment");
    if (opt_bool(floor_obj, "enabled", true)) {
        const float fy = opt_float(floor_obj, "y_m", 0.0f);
        const float half = opt_float(floor_obj, "half_extent_m", 6.0f);
        const std::string floor_mat_name = opt_str(floor_obj, "material", "studio_backdrop");
        const MaterialId floor_mid = ensure_material(floor_mat_name);
        TriangleMeshDesc floor_mesh;
        floor_mesh.name = "studio_floor";
        floor_mesh.positions = {
            {-half, -half, fy}, {half, -half, fy}, {half, half, fy}, {-half, half, fy}};
        floor_mesh.normals.values = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
        floor_mesh.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
        floor_mesh.material_slots = {floor_mid};
        floor_mesh.triangle_material_slots = {0u, 0u};
        floor_mesh.triangle_smooth = {0u, 0u};

        const GeometryId floor_gid{next_id++};
        const InstanceId floor_iid{next_id++};
        out.beauty_scene.geometries.emplace(floor_gid, floor_mesh);
        out.beauty_scene.instances.emplace(floor_iid, InstanceDesc{.name = "studio_floor", .geometry = floor_gid});

        floor_mesh.material_slots = {diag_bg_mat};
        out.phase_diag_scene.geometries.emplace(floor_gid, floor_mesh);
        out.phase_diag_scene.instances.emplace(floor_iid, InstanceDesc{.name = "studio_floor", .geometry = floor_gid});
        out.sculpt_diag_scene.geometries.emplace(floor_gid, floor_mesh);
        out.sculpt_diag_scene.instances.emplace(floor_iid, InstanceDesc{.name = "studio_floor", .geometry = floor_gid});
        out.groove_diag_scene.geometries.emplace(floor_gid, std::move(floor_mesh));
        out.groove_diag_scene.instances.emplace(floor_iid, InstanceDesc{.name = "studio_floor", .geometry = floor_gid});
    }

    // Parse objects (PhaseTree AND compact binary `.hfmesh` triangle meshes for Spike 7 P0/P1!)
    const Mat4f m_y2z = make_yup_to_zup_mat4();
    std::map<std::string, std::string> p1_mesh_mat_clones;
    auto ensure_material_for_hfmesh = [&](const std::string &mname, bool p1_mesh_uv) -> MaterialId {
        if (!p1_mesh_uv) {
            return ensure_material(mname);
        }
        const std::string key = mname + "__p1mesh";
        if (auto it = p1_mesh_mat_clones.find(key); it != p1_mesh_mat_clones.end()) {
            return ensure_material(it->second);
        }
        auto mit = mat_params.find(mname);
        if (mit == mat_params.end()) {
            throw std::runtime_error{"Scene IR hfmesh references unknown material: " + mname};
        }
        auto mp = mit->second;
        auto a6 = aged06_params.at(mname);
        auto ep = env_params.at(mname);
        mp.name = key;
        mp.use_mesh_attrs = true;
        if (mp.weather_uv_mode == "revolve_parametric") {
            mp.weather_uv_mode = "mesh_uv";
        }
        a6.name = key;
        ep.name = key;
        const MaterialId mid{next_id++};
        mat_params.emplace(key, mp);
        aged06_params.emplace(key, a6);
        env_params.emplace(key, ep);
        mat_emission_sampling.emplace(key, mat_emission_sampling.at(mname));
        mat_ids.emplace(key, mid);
        p1_mesh_mat_clones.emplace(key, key);
        return ensure_material(key);
    };

    yyjson_val *objs = req_arr(root, "objects", "root");
    if (yyjson_arr_size(objs) == 0u) {
        throw std::runtime_error{"Scene IR 'objects' array must not be empty"};
    }
    yyjson_arr_iter obj_it = yyjson_arr_iter_with(objs);
    while (yyjson_val *ov = yyjson_arr_iter_next(&obj_it)) {
        const std::string name = req_str(ov, "name", "object");
        const std::string kind = req_str(ov, "kind", "object");
        if (kind == "hfmesh") {
            const std::string raw_mp = req_str(ov, "mesh_path", name);
            fs::path mesh_p{raw_mp};
            if (mesh_p.is_relative()) {
                mesh_p = path.parent_path() / mesh_p;
            }
            std::ifstream mfs{mesh_p, std::ios::binary | std::ios::ate};
            if (!mfs) {
                throw std::runtime_error{name + ": failed to open .hfmesh: " + mesh_p.string()};
            }
            const auto fsz = static_cast<std::size_t>(mfs.tellg());
            if (fsz < 16u) {
                throw std::runtime_error{name + ": .hfmesh too small: " + mesh_p.string()};
            }
            std::vector<std::uint8_t> raw(fsz);
            mfs.seekg(0);
            mfs.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(fsz));
            if (raw[0] != 'H' || raw[1] != 'F' || raw[2] != 'M' || raw[3] != 'S') {
                throw std::runtime_error{name + ": bad HFMS magic in " + mesh_p.string()};
            }
            std::uint32_t ver = 0u, nv = 0u, ni = 0u;
            std::memcpy(&ver, raw.data() + 4u, 4u);
            std::memcpy(&nv, raw.data() + 8u, 4u);
            std::memcpy(&ni, raw.data() + 12u, 4u);
            if (ver != 1u || nv == 0u || ni < 3u) {
                throw std::runtime_error{name + ": invalid HFMS v1 counts in " + mesh_p.string()};
            }
            const std::size_t off_pos = 16u;
            const std::size_t off_nor = off_pos + static_cast<std::size_t>(nv) * 12u;
            const std::size_t off_uv = off_nor + static_cast<std::size_t>(nv) * 12u;
            const std::size_t off_aux = off_uv + static_cast<std::size_t>(nv) * 8u;
            const std::size_t off_bn = off_aux + static_cast<std::size_t>(nv) * 16u;
            const std::size_t off_idx = off_bn + static_cast<std::size_t>(nv) * 16u;
            const std::size_t need_sz = off_idx + static_cast<std::size_t>(ni) * 4u;
            if (fsz < need_sz) {
                throw std::runtime_error{name + ": truncated .hfmesh: " + mesh_p.string()};
            }

            const float *f_pos = reinterpret_cast<const float *>(raw.data() + off_pos);
            const float *f_nor = reinterpret_cast<const float *>(raw.data() + off_nor);
            const float *f_uv = reinterpret_cast<const float *>(raw.data() + off_uv);
            const float *f_aux = reinterpret_cast<const float *>(raw.data() + off_aux);
            const std::int32_t *i_idx = reinterpret_cast<const std::int32_t *>(raw.data() + off_idx);

            yyjson_val *xf = req_obj(ov, "transform", name);
            const Vec3f pos = opt_vec3(xf, "pos", {0.0f, 0.0f, 0.0f});
            const Vec3f rot = opt_vec3(xf, "rot_deg", {0.0f, 0.0f, 0.0f});
            const Vec3f scl = opt_vec3(xf, "scale", {1.0f, 1.0f, 1.0f});
            const bool p1_mesh_uv = opt_bool(ov, "p1_mesh_uv", false);
            const bool is_hero_diag = opt_bool(ov, "hero_diag", false);
            const float diag_obj_tag = opt_float(ov, "diag_object_id", is_hero_diag ? 1.0f : -1.0f);
            const bool cast_shadow = opt_bool(ov, "cast_shadow", true);

            yyjson_val *ph_mats = req_arr(ov, "phase_materials", name);
            std::vector<std::string> phase_mat_names;
            yyjson_arr_iter pm_it = yyjson_arr_iter_with(ph_mats);
            while (yyjson_val *pm = yyjson_arr_iter_next(&pm_it)) {
                phase_mat_names.emplace_back(yyjson_get_str(pm));
            }
            if (phase_mat_names.empty()) {
                throw std::runtime_error{name + ": phase_materials must not be empty"};
            }

            TriangleMeshDesc tm{};
            tm.name = name;
            tm.positions.resize(nv);
            tm.normals.domain = MeshAttributeDomain::point;
            tm.normals.values.resize(nv);
            tm.uv.domain = MeshAttributeDomain::point;
            tm.uv.values.resize(nv);
            auto &grv_attr = tm.float_attributes["hf_mesh_groove"];
            grv_attr.domain = MeshAttributeDomain::point;
            grv_attr.values.resize(nv);
            auto &ph_attr = tm.float_attributes["hf_mesh_phase"];
            ph_attr.domain = MeshAttributeDomain::point;
            ph_attr.values.resize(nv);

            std::vector<std::uint32_t> v_phase(nv, 0u);
            std::array<bool, phasetree_max_phases> used_ph{};
            for (std::uint32_t i = 0u; i < nv; ++i) {
                tm.positions[i] = {f_pos[i * 3u], f_pos[i * 3u + 1u], f_pos[i * 3u + 2u]};
                tm.normals.values[i] = norm3({f_nor[i * 3u], f_nor[i * 3u + 1u], f_nor[i * 3u + 2u]});
                tm.uv.values[i] = {f_uv[i * 2u], f_uv[i * 2u + 1u]};
                const auto ph = static_cast<std::uint32_t>(
                    std::clamp(static_cast<int>(std::lround(f_aux[i * 4u] * 7.0f)), 0, 7));
                v_phase[i] = ph;
                used_ph[ph] = true;
                grv_attr.values[i] = f_aux[i * 4u + 1u] / 40.0f;
                ph_attr.values[i] = static_cast<float>(ph);
            }
            const std::uint32_t nt = ni / 3u;
            tm.triangles.resize(nt);
            tm.triangle_material_slots.resize(nt);
            tm.triangle_smooth.assign(nt, 1u);
            tm.authoritative_vertex_normals = true;

            const std::uint32_t n_slots = static_cast<std::uint32_t>(
                std::min<std::size_t>(phase_mat_names.size(), phasetree_max_phases));
            tm.material_slots.resize(n_slots);
            for (std::uint32_t pi = 0u; pi < n_slots; ++pi) {
                if (mode == "clay") {
                    tm.material_slots[pi] = clay_mat_id;
                } else {
                    tm.material_slots[pi] = ensure_material_for_hfmesh(phase_mat_names[pi], p1_mesh_uv);
                }
            }
            for (std::uint32_t ti = 0u; ti < nt; ++ti) {
                const auto i0 = static_cast<std::uint32_t>(i_idx[ti * 3u]);
                const auto i1 = static_cast<std::uint32_t>(i_idx[ti * 3u + 1u]);
                const auto i2 = static_cast<std::uint32_t>(i_idx[ti * 3u + 2u]);
                tm.triangles[ti] = {i0, i1, i2};
                const auto ph = (i0 < nv) ? v_phase[i0] : 0u;
                const auto slot = (ph < n_slots) ? ph : 0u;
                tm.triangle_material_slots[ti] = slot;
                const auto &mn_slot = phase_mat_names[slot];
                if (auto mpit = mat_params.find(mn_slot); mpit != mat_params.end()) {
                    const auto &arch = mpit->second.archetype;
                    if (!disable_mesh_emission &&
                        (arch == "MAT_ENV_KILN_EMBER" || arch == "MAT_EMISSIVE_EMBER")) {
                        ++out.emissive_mesh_faces;
                    }
                }
            }

            const Mat4f world_xform = mul_mat4(m_y2z, make_hf_trs(pos, rot, scl));
            const GeometryId gid{next_id++};
            const InstanceId iid{next_id++};
            std::uint32_t vis_mask = all_ray_visibility;
            if (!cast_shadow) {
                vis_mask &= ~visibility_bit(RayVisibility::shadow);
            }

            TriangleMeshDesc tm_diag = tm;
            MaterialId diag_mid = diag_bg_mat;
            if (is_hero_diag) {
                diag_mid = MaterialId{next_id++};
                out.phase_diag_scene.materials.emplace(
                    diag_mid,
                    MaterialDesc{.name = name + "_diag", .shader = build_mesh_phase_diagnostic_graph(diag_obj_tag)});
            }
            tm_diag.material_slots.assign(n_slots, diag_mid);

            out.beauty_scene.geometries.emplace(gid, std::move(tm));
            out.beauty_scene.instances.emplace(iid, InstanceDesc{
                .name = name, .geometry = gid, .transform = world_xform, .visibility_mask = vis_mask});

            out.phase_diag_scene.geometries.emplace(gid, tm_diag);
            out.phase_diag_scene.instances.emplace(iid, InstanceDesc{
                .name = name, .geometry = gid, .transform = world_xform});

            tm_diag.material_slots.assign(n_slots, diag_bg_mat);
            out.sculpt_diag_scene.geometries.emplace(gid, tm_diag);
            out.sculpt_diag_scene.instances.emplace(iid, InstanceDesc{
                .name = name, .geometry = gid, .transform = world_xform});
            out.groove_diag_scene.geometries.emplace(gid, std::move(tm_diag));
            out.groove_diag_scene.instances.emplace(iid, InstanceDesc{
                .name = name, .geometry = gid, .transform = world_xform});
            continue;
        }
        if (kind != "phasetree") {
            throw std::runtime_error{"Unsupported object kind '" + kind + "' on '" + name + "'"};
        }
        const Vec3f bmin = req_vec3(ov, "bounds_min", name);
        const Vec3f bmax = req_vec3(ov, "bounds_max", name);
        yyjson_val *xf = req_obj(ov, "transform", name);
        const Vec3f pos = opt_vec3(xf, "pos", {0.0f, 0.0f, 0.0f});
        const Vec3f rot = opt_vec3(xf, "rot_deg", {0.0f, 0.0f, 0.0f});
        const Vec3f scl = opt_vec3(xf, "scale", {1.0f, 1.0f, 1.0f});

        yyjson_val *ph_mats = req_arr(ov, "phase_materials", name);
        std::vector<std::string> phase_mat_names;
        yyjson_arr_iter pm_it = yyjson_arr_iter_with(ph_mats);
        while (yyjson_val *pm = yyjson_arr_iter_next(&pm_it)) {
            if (!yyjson_is_str(pm)) {
                throw std::runtime_error{name + ": phase_materials entries must be strings"};
            }
            const std::string mname{yyjson_get_str(pm)};
            if (mat_ids.find(mname) == mat_ids.end()) {
                throw std::runtime_error{name + ": unknown phase material '" + mname + "'"};
            }
            phase_mat_names.push_back(mname);
        }

        yyjson_val *bp = req_obj(ov, "blueprint", name);
        yyjson_val *ops = req_arr(bp, "ops", name + ".blueprint");
        if (yyjson_arr_size(ops) == 0u) {
            throw std::runtime_error{name + ": blueprint.ops must not be empty"};
        }

        PhaseTreeGeometryDesc pt;
        pt.name = name;
        pt.bounds_min = bmin;
        pt.bounds_max = bmax;
        pt.surface_epsilon = 4.5e-5f;
        pt.normal_epsilon = 2.0e-4f;
        pt.max_steps = 384u;
        pt.refine_steps = 8u;
        pt.step_relaxation = 0.62f;

        std::array<bool, phasetree_max_phases> used_phases{};
        yyjson_arr_iter op_it = yyjson_arr_iter_with(ops);
        while (yyjson_val *od = yyjson_arr_iter_next(&op_it)) {
            const std::string op_name = upper_ascii(req_str(od, "op", "phasetree.op"));
            if (op_name == "SCULPT_GROOVE_RING" || op_name == "GROOVE_RING") {
                yyjson_val *knots = req_arr(od, "knots", "SCULPT_GROOVE_RING");
                const std::size_t n_knots = yyjson_arr_size(knots);
                const auto bisque_ph = static_cast<std::uint32_t>(std::clamp(opt_int(od, "bisque_phase", 3), 0, 7));
                if (n_knots >= 3u) {
                    out.has_groove_ring = true;
                    const std::size_t n_ops = (n_knots + 2u) / 3u;
                    for (std::size_t chunk = 0u; chunk < n_ops; ++chunk) {
                        PhaseTreeOpDesc gop{};
                        gop.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_groove_ring);
                        gop.mat_id = bisque_ph;
                        gop.aux = static_cast<std::uint32_t>(chunk * 3u) |
                                  (static_cast<std::uint32_t>(n_knots) << 16u);
                        for (std::size_t lane = 0u; lane < 3u; ++lane) {
                            const std::size_t ki = chunk * 3u + lane;
                            auto &dst = (lane == 0u) ? gop.p0 : ((lane == 1u) ? gop.p1 : gop.p2);
                            if (ki < n_knots) {
                                yyjson_val *kv = yyjson_arr_get(knots, ki);
                                if (kv && yyjson_is_arr(kv) && yyjson_arr_size(kv) >= 4u) {
                                    for (std::size_t c = 0u; c < 4u; ++c) {
                                        dst[c] = static_cast<float>(yyjson_get_num(yyjson_arr_get(kv, c)));
                                    }
                                } else {
                                    dst = {-1.0f, 0.0f, -1.0f, 0.0f};
                                }
                            } else {
                                dst = {-1.0f, 0.0f, -1.0f, 0.0f};
                            }
                        }
                        pt.ops.push_back(gop);
                    }
                }
                continue;
            }
            if (op_name == "SCULPT_GLAZE_FRACTURE" || op_name == "GLAZE_FRACTURE") {
                yyjson_val *win_arr = req_arr(od, "window", "SCULPT_GLAZE_FRACTURE");
                yyjson_val *poly_arr = req_arr(od, "polygon", "SCULPT_GLAZE_FRACTURE");
                yyjson_val *isl_arr = yyjson_obj_get(od, "island");
                const std::size_t n_win_v = yyjson_arr_size(win_arr);
                const std::size_t n_poly_v = yyjson_arr_size(poly_arr);
                const std::size_t n_isl_v = (isl_arr && yyjson_is_arr(isl_arr)) ? yyjson_arr_size(isl_arr) : 0u;
                if (n_win_v < 3u || n_win_v > 255u || n_poly_v < 3u || n_poly_v > 255u || n_isl_v > 255u) {
                    throw std::runtime_error{"SCULPT_GLAZE_FRACTURE vertex count out of range"};
                }
                const std::size_t n_win_ops = (n_win_v + 5u) / 6u;
                const std::size_t n_poly_ops = (n_poly_v + 2u) / 3u;
                const std::size_t n_isl_ops = (n_isl_v + 5u) / 6u;
                const std::size_t total_data_ops = 1u + n_win_ops + n_poly_ops + n_isl_ops;
                const auto bisque_ph = static_cast<std::uint32_t>(std::clamp(opt_int(od, "bisque_phase", 3), 0, 7));

                const float blend_w = opt_float(od, "blend_w", 0.010f);
                const float z_knee = opt_float(od, "z_knee", 0.4f);
                const float chamfer_c = opt_float(od, "chamfer_c", 0.0f);
                const float y_min_gate = opt_float(od, "y_min_gate", 0.30f);

                float eu[3]{1.0f, 0.0f, 0.0f};
                float ev[3]{0.0f, 0.0f, 1.0f};
                read_vec3_into(yyjson_obj_get(od, "e_u"), eu, 1.0f, 0.0f, 0.0f);
                read_vec3_into(yyjson_obj_get(od, "e_v"), ev, 0.0f, 0.0f, 1.0f);

                float umin = 1.0e9f, umax = -1.0e9f, vmin = 1.0e9f, vmax = -1.0e9f;
                for (std::size_t k = 0u; k < n_win_v; ++k) {
                    yyjson_val *ptv = yyjson_arr_get(win_arr, k);
                    const float u = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 0u)));
                    const float v = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 1u)));
                    umin = std::min(umin, u); umax = std::max(umax, u);
                    vmin = std::min(vmin, v); vmax = std::max(vmax, v);
                }
                const float pad_bb = blend_w + 0.002f;

                PhaseTreeOpDesc hdr{};
                hdr.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_glaze_fracture);
                hdr.combine_op = static_cast<std::uint32_t>(total_data_ops);
                hdr.mat_id = bisque_ph |
                             (static_cast<std::uint32_t>(n_win_v) << 4u) |
                             (static_cast<std::uint32_t>(n_poly_v) << 12u) |
                             (static_cast<std::uint32_t>(n_isl_v) << 20u);
                hdr.aux = static_cast<std::uint32_t>(n_win_ops) |
                          (static_cast<std::uint32_t>(n_poly_ops) << 8u) |
                          (static_cast<std::uint32_t>(n_isl_ops) << 16u) |
                          (1u << 31u);
                hdr.p0 = {eu[0], eu[2], ev[0], ev[2]};
                hdr.p1 = {blend_w, z_knee, chamfer_c, y_min_gate};
                hdr.p2 = {umin - pad_bb, umax + pad_bb, vmin - pad_bb, vmax + pad_bb};
                pt.ops.push_back(hdr);

                PhaseTreeOpDesc scfg{};
                scfg.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_glaze_fracture);
                yyjson_val *isl_prof = yyjson_obj_get(od, "island_profile");
                if (isl_prof && yyjson_is_arr(isl_prof) && yyjson_arr_size(isl_prof) >= 2u) {
                    scfg.p2[0] = static_cast<float>(yyjson_get_num(yyjson_arr_get(isl_prof, 0u)));
                    scfg.p2[1] = static_cast<float>(yyjson_get_num(yyjson_arr_get(isl_prof, 1u)));
                }
                yyjson_val *spall = yyjson_obj_get(od, "spall");
                if (spall && yyjson_is_obj(spall) && opt_bool(spall, "enabled", true)) {
                    yyjson_val *sp0 = req_arr(spall, "p0", "spall");
                    yyjson_val *sp1 = req_arr(spall, "p1", "spall");
                    yyjson_val *sn = req_arr(spall, "normal", "spall");
                    scfg.p0 = {
                        static_cast<float>(yyjson_get_num(yyjson_arr_get(sp0, 0u))),
                        static_cast<float>(yyjson_get_num(yyjson_arr_get(sp0, 1u))),
                        static_cast<float>(yyjson_get_num(yyjson_arr_get(sp1, 0u))),
                        static_cast<float>(yyjson_get_num(yyjson_arr_get(sp1, 1u)))};
                    scfg.p1 = {
                        static_cast<float>(yyjson_get_num(yyjson_arr_get(sn, 0u))),
                        static_cast<float>(yyjson_get_num(yyjson_arr_get(sn, 1u))),
                        opt_float(spall, "dx", 0.0014f),
                        opt_float(spall, "depth_z", 0.40f)};
                    scfg.p2[2] = opt_float(spall, "bw_at_zw", -0.0012f);
                    scfg.p2[3] = 1.0f;
                }
                pt.ops.push_back(scfg);

                auto emit_v6 = [&](yyjson_val *arr, std::size_t n_v, std::size_t n_ops) {
                    for (std::size_t c = 0u; c < n_ops; ++c) {
                        PhaseTreeOpDesc dop{};
                        dop.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_glaze_fracture);
                        for (std::size_t l = 0u; l < 6u; ++l) {
                            const std::size_t vi = c * 6u + l;
                            if (vi >= n_v) { break; }
                            yyjson_val *ptv = yyjson_arr_get(arr, vi);
                            const float u = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 0u)));
                            const float v = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 1u)));
                            auto &dst = (l < 2u) ? dop.p0 : ((l < 4u) ? dop.p1 : dop.p2);
                            const std::size_t off = (l & 1u) * 2u;
                            dst[off] = u;
                            dst[off + 1u] = v;
                        }
                        pt.ops.push_back(dop);
                    }
                };
                emit_v6(win_arr, n_win_v, n_win_ops);
                for (std::size_t c = 0u; c < n_poly_ops; ++c) {
                    PhaseTreeOpDesc dop{};
                    dop.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_glaze_fracture);
                    for (std::size_t l = 0u; l < 3u; ++l) {
                        const std::size_t vi = c * 3u + l;
                        if (vi >= n_poly_v) { break; }
                        yyjson_val *ptv = yyjson_arr_get(poly_arr, vi);
                        auto &dst = (l == 0u) ? dop.p0 : ((l == 1u) ? dop.p1 : dop.p2);
                        dst[0] = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 0u)));
                        dst[1] = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 1u)));
                        dst[2] = (yyjson_arr_size(ptv) >= 3u)
                                     ? static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 2u)))
                                     : 0.0f;
                        dst[3] = (yyjson_arr_size(ptv) >= 4u)
                                     ? static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 3u)))
                                     : 0.0f;
                    }
                    pt.ops.push_back(dop);
                }
                if (n_isl_v >= 3u) {
                    emit_v6(isl_arr, n_isl_v, n_isl_ops);
                }
                continue;
            }
            if (op_name == "SCULPT_REVOLVE_PROFILE" || op_name == "REVOLVE_PROFILE") {
                yyjson_val *verts_arr = req_arr(od, "vertices", "SCULPT_REVOLVE_PROFILE");
                const std::size_t n_verts = yyjson_arr_size(verts_arr);
                if (n_verts < 3u || n_verts > 128u) {
                    throw std::runtime_error{"SCULPT_REVOLVE_PROFILE vertex count must be in [3, 128]"};
                }
                const auto rev_ph = static_cast<std::uint32_t>(std::clamp(opt_int(od, "phase", 0), 0, 7));
                used_phases[rev_ph] = true;
                const std::size_t n_poly_ops = (n_verts + 2u) / 3u;
                const std::size_t total_data_ops = 2u + n_poly_ops;
                const float lip_b = std::max(opt_float(od, "lip_bound", 1.0f), 1.0f);
                // Keep RevolveProfile SDF in true physical meters for downstream Coat/Press/Chip ops,
                // and enforce Lipschitz safety strictly via raymarch step relaxation!
                pt.step_relaxation = std::min(pt.step_relaxation, 0.85f / lip_b);
                pt.max_steps = std::max(pt.max_steps, 512u);

                PhaseTreeOpDesc hdr0{};
                hdr0.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_revolve_profile);
                hdr0.combine_op = static_cast<std::uint32_t>(total_data_ops);
                hdr0.mat_id = rev_ph | (static_cast<std::uint32_t>(n_verts) << 8u);
                hdr0.aux = (1u << 31u);
                hdr0.p0 = {
                    opt_float(od, "r_a2_m", 0.0f),
                    opt_float(od, "r_phi2_rad", 0.0f),
                    opt_float(od, "r_a3_m", 0.0f),
                    opt_float(od, "r_phi3_rad", 0.0f)};
                hdr0.p1 = {
                    opt_float(od, "y_b2_m", 0.0f),
                    opt_float(od, "y_psi2_rad", 0.0f),
                    opt_float(od, "y_b3_m", 0.0f),
                    opt_float(od, "y_psi3_rad", 0.0f)};
                hdr0.p2 = {
                    opt_float(od, "r_env_m", 0.025f),
                    opt_float(od, "y_env_lo_m", 0.02f),
                    opt_float(od, "y_env_hi_m", 0.06f),
                    1.0f / lip_b};
                pt.ops.push_back(hdr0);

                PhaseTreeOpDesc hdr1{};
                hdr1.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_revolve_profile);
                float cpos[3]{0.0f, 0.0f, 0.0f};
                read_vec3_into(yyjson_obj_get(od, "pos"), cpos);
                hdr1.p0 = {cpos[0], cpos[1], cpos[2], opt_float(od, "total_arc_length_m", 0.30f)};
                hdr1.p1 = {
                    opt_float(od, "throw_spacing_m", 0.004f),
                    opt_float(od, "throw_amp_m", 0.0f),
                    opt_float(od, "throw_s_lo", 0.0f),
                    opt_float(od, "throw_s_hi", 0.0f)};
                hdr1.p2 = {
                    opt_float(od, "trim_spacing_m", 0.003f),
                    opt_float(od, "trim_amp_m", 0.0f),
                    opt_float(od, "trim_s_lo", 0.0f),
                    opt_float(od, "trim_s_hi", 0.0f)};
                pt.ops.push_back(hdr1);

                PhaseTreeOpDesc hdr2{};
                hdr2.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_revolve_profile);
                hdr2.p0 = {
                    opt_float(od, "trim_chatter_freq", 0.0f),
                    opt_float(od, "trim_chatter_amp", 0.0f),
                    opt_float(od, "r_max_bb", 0.25f),
                    opt_float(od, "y_min_bb", -0.05f)};
                hdr2.p1 = {
                    opt_float(od, "y_max_bb", 0.25f),
                    opt_float(od, "axis_fade_radius_m", opt_float(od, "r_env_m", 0.025f)),
                    opt_float(od, "relief_shell_m", 0.0025f),
                    0.0f};
                pt.ops.push_back(hdr2);

                for (std::size_t c = 0u; c < n_poly_ops; ++c) {
                    PhaseTreeOpDesc dop{};
                    dop.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_revolve_profile);
                    for (std::size_t l = 0u; l < 3u; ++l) {
                        const std::size_t vi = c * 3u + l;
                        if (vi >= n_verts) { break; }
                        yyjson_val *ptv = yyjson_arr_get(verts_arr, vi);
                        auto &dst = (l == 0u) ? dop.p0 : ((l == 1u) ? dop.p1 : dop.p2);
                        dst[0] = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 0u)));
                        dst[1] = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 1u)));
                        dst[2] = (yyjson_arr_size(ptv) >= 3u)
                                     ? static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 2u)))
                                     : 0.0f;
                        dst[3] = (yyjson_arr_size(ptv) >= 4u)
                                     ? static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 3u)))
                                     : 0.0f;
                    }
                    pt.ops.push_back(dop);
                }
                continue;
            }
            if (op_name == "SCULPT_LOFT" || op_name == "LOFT") {
                yyjson_val *st_arr = req_arr(od, "stations", "SCULPT_LOFT");
                const std::size_t n_st = yyjson_arr_size(st_arr);
                if (n_st < 3u || n_st > 128u) {
                    throw std::runtime_error{"SCULPT_LOFT station count must be in [3, 128]"};
                }
                const auto loft_ph = static_cast<std::uint32_t>(std::clamp(opt_int(od, "phase", 0), 0, 7));
                used_phases[loft_ph] = true;
                const std::size_t total_data_ops = 1u + n_st;
                const float lip_b = std::max(opt_float(od, "lip_bound", 1.0f), 1.0f);
                pt.step_relaxation = std::min(pt.step_relaxation, 0.85f / lip_b);
                pt.max_steps = std::max(pt.max_steps, 512u);

                float cpos[3]{0.0f, 0.0f, 0.0f};
                read_vec3_into(yyjson_obj_get(od, "pos"), cpos);
                const bool smooth_n = opt_bool(od, "smooth_normal", false);
                PhaseTreeOpDesc hdr0{};
                hdr0.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_loft);
                hdr0.combine_op = static_cast<std::uint32_t>(total_data_ops);
                hdr0.mat_id = loft_ph | (static_cast<std::uint32_t>(n_st) << 8u);
                hdr0.aux = (1u << 31u) | (smooth_n ? 1u : 0u);
                hdr0.p0 = {cpos[0], cpos[1], cpos[2], opt_float(od, "total_arc_length_m", 0.25f)};
                hdr0.p1 = {
                    opt_float(od, "y_min_m", 0.0f),
                    opt_float(od, "y_max_m", 0.16f),
                    opt_float(od, "axis_fade_radius_m", 0.015f),
                    1.0f / lip_b};
                hdr0.p2 = {opt_float(od, "r_max_m", 0.12f), 0.0f, 0.0f, 0.0f};
                pt.ops.push_back(hdr0);

                PhaseTreeOpDesc hdr1{};
                hdr1.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_loft);
                yyjson_val *scx = yyjson_obj_get(od, "spine_cx");
                yyjson_val *scz = yyjson_obj_get(od, "spine_cz");
                for (std::size_t k = 0u; k < 4u; ++k) {
                    hdr1.p0[k] = (scx && yyjson_is_arr(scx) && yyjson_arr_size(scx) > k)
                                     ? static_cast<float>(yyjson_get_num(yyjson_arr_get(scx, k)))
                                     : 0.0f;
                    hdr1.p1[k] = (scz && yyjson_is_arr(scz) && yyjson_arr_size(scz) > k)
                                     ? static_cast<float>(yyjson_get_num(yyjson_arr_get(scz, k)))
                                     : 0.0f;
                }
                pt.ops.push_back(hdr1);

                for (std::size_t si = 0u; si < n_st; ++si) {
                    yyjson_val *sv = yyjson_arr_get(st_arr, si);
                    if (!sv || !yyjson_is_arr(sv) || yyjson_arr_size(sv) < 12u) {
                        throw std::runtime_error{"SCULPT_LOFT station must have 12 float entries"};
                    }
                    PhaseTreeOpDesc sop{};
                    sop.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_loft);
                    for (std::size_t k = 0u; k < 4u; ++k) {
                        sop.p0[k] = static_cast<float>(yyjson_get_num(yyjson_arr_get(sv, k)));
                        sop.p1[k] = static_cast<float>(yyjson_get_num(yyjson_arr_get(sv, 4u + k)));
                        sop.p2[k] = static_cast<float>(yyjson_get_num(yyjson_arr_get(sv, 8u + k)));
                    }
                    pt.ops.push_back(sop);
                }
                continue;
            }
            if (op_name == "SCULPT_PAINT_PATCH" || op_name == "PAINT_PATCH") {
                yyjson_val *poly_arr = req_arr(od, "polygon", "SCULPT_PAINT_PATCH");
                yyjson_val *flaps_arr = yyjson_obj_get(od, "flaps");
                const std::size_t n_poly_v = yyjson_arr_size(poly_arr);
                const std::size_t n_flaps = (flaps_arr && yyjson_is_arr(flaps_arr)) ? yyjson_arr_size(flaps_arr) : 0u;
                if (n_poly_v < 3u || n_poly_v > 255u || n_flaps > 8u) {
                    throw std::runtime_error{"SCULPT_PAINT_PATCH polygon/flap count out of range"};
                }
                const auto paint_ph = static_cast<std::uint32_t>(std::clamp(opt_int(od, "phase", 1), 0, 7));
                used_phases[paint_ph] = true;
                const std::size_t n_poly_ops = (n_poly_v + 5u) / 6u;
                const std::size_t total_data_ops = n_flaps + n_poly_ops;

                float umin = 1.0e9f, umax = -1.0e9f, vmin = 1.0e9f, vmax = -1.0e9f;
                for (std::size_t k = 0u; k < n_poly_v; ++k) {
                    yyjson_val *ptv = yyjson_arr_get(poly_arr, k);
                    const float u = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 0u)));
                    const float v = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 1u)));
                    umin = std::min(umin, u); umax = std::max(umax, u);
                    vmin = std::min(vmin, v); vmax = std::max(vmax, v);
                }

                PhaseTreeOpDesc hdr{};
                hdr.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_paint_patch);
                hdr.combine_op = static_cast<std::uint32_t>(total_data_ops);
                hdr.aux = (1u << 31u) | paint_ph |
                          (static_cast<std::uint32_t>(n_poly_v) << 8u) |
                          (static_cast<std::uint32_t>(n_flaps) << 16u);
                hdr.p0 = {
                    opt_float(od, "az0_deg", 0.0f) * kDeg2Rad,
                    opt_float(od, "y0_m", 0.25f),
                    opt_float(od, "r_ref_m", 0.148f),
                    opt_float(od, "thickness_m", 0.0012f)};
                yyjson_val *bl = yyjson_obj_get(od, "blister");
                if (bl && yyjson_is_obj(bl)) {
                    hdr.p1 = {
                        opt_float(bl, "u", 0.0f),
                        opt_float(bl, "v", 0.0f),
                        opt_float(bl, "radius_m", 0.0f),
                        opt_float(bl, "height_m", 0.0f)};
                }
                hdr.p2 = {umin, umax, vmin, vmax};
                pt.ops.push_back(hdr);

                for (std::size_t fi = 0u; fi < n_flaps; ++fi) {
                    yyjson_val *fv = yyjson_arr_get(flaps_arr, fi);
                    PhaseTreeOpDesc fop{};
                    fop.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_paint_patch);
                    yyjson_val *hp = req_arr(fv, "hinge", "flap");
                    yyjson_val *no = req_arr(fv, "normal", "flap");
                    const float nx = static_cast<float>(yyjson_get_num(yyjson_arr_get(no, 0u)));
                    const float ny = static_cast<float>(yyjson_get_num(yyjson_arr_get(no, 1u)));
                    const float nl = std::max(std::sqrt(nx * nx + ny * ny), 1.0e-6f);
                    fop.p0 = {
                        static_cast<float>(yyjson_get_num(yyjson_arr_get(hp, 0u))),
                        static_cast<float>(yyjson_get_num(yyjson_arr_get(hp, 1u))),
                        nx / nl, ny / nl};
                    fop.p1 = {
                        opt_float(fv, "length_m", 0.013f),
                        opt_float(fv, "s_min_m", -0.014f),
                        opt_float(fv, "s_max_m", 0.014f),
                        opt_float(fv, "curl_deg", 115.0f) * kDeg2Rad};
                    fop.p2 = {
                        opt_float(fv, "curl_power", 1.55f),
                        opt_bool(fv, "asymmetric", true) ? 1.0f : 0.0f,
                        opt_float(fv, "length_var", 0.18f),
                        opt_float(fv, "thickness_scale", 1.0f)};
                    pt.ops.push_back(fop);
                }

                for (std::size_t c = 0u; c < n_poly_ops; ++c) {
                    PhaseTreeOpDesc dop{};
                    dop.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_paint_patch);
                    for (std::size_t l = 0u; l < 6u; ++l) {
                        const std::size_t vi = c * 6u + l;
                        if (vi >= n_poly_v) { break; }
                        yyjson_val *ptv = yyjson_arr_get(poly_arr, vi);
                        const float u = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 0u)));
                        const float v = static_cast<float>(yyjson_get_num(yyjson_arr_get(ptv, 1u)));
                        auto &dst = (l < 2u) ? dop.p0 : ((l < 4u) ? dop.p1 : dop.p2);
                        const std::size_t off = (l & 1u) * 2u;
                        dst[off] = u;
                        dst[off + 1u] = v;
                    }
                    pt.ops.push_back(dop);
                }
                continue;
            }
            const PhaseTreeOpDesc parsed_op = parse_phasetree_op(od);
            pt.ops.push_back(parsed_op);
            using Op = PhaseTreeOpCode;
            const auto code = static_cast<Op>(parsed_op.op_code);
            if (code != Op::local_xform && code != Op::asym_warp && code != Op::clay_round &&
                code != Op::sculpt_press && code != Op::sculpt_brim_gesture && code != Op::sculpt_groove_ring &&
                code != Op::sculpt_glaze_fracture && code != Op::sculpt_paint_patch &&
                code != Op::symmetry_mirror && code != Op::polar_repeat &&
                code != Op::pt_push && code != Op::pt_pop_over && code != Op::pt_pop_under &&
                code != Op::pt_shrink && code != Op::pt_remove && code != Op::pt_bound_skip) {
                used_phases[parsed_op.aux & 7u] = true;
                if (code == Op::pt_voronoi_chip || code == Op::pt_interface ||
                    parsed_op.combine_op == static_cast<std::uint32_t>(PhaseTreeCombineOp::pt_change) ||
                    parsed_op.combine_op == static_cast<std::uint32_t>(PhaseTreeCombineOp::pt_thin_shell)) {
                    used_phases[(parsed_op.aux >> 4u) & 7u] = true;
                }
            }
        }
        MaterialId fallback_slot = clay_mat_id;
        for (std::size_t pi = 0u; pi < phasetree_max_phases; ++pi) {
            if (used_phases[pi] && pi < phase_mat_names.size()) {
                fallback_slot = (mode == "clay") ? clay_mat_id : ensure_material(phase_mat_names[pi]);
                break;
            }
        }
        std::vector<MaterialId> beauty_slots(phasetree_max_phases, fallback_slot);
        for (std::size_t pi = 0u; pi < phasetree_max_phases; ++pi) {
            if (mode == "clay") {
                beauty_slots[pi] = clay_mat_id;
            } else if (used_phases[pi] && pi < phase_mat_names.size()) {
                beauty_slots[pi] = ensure_material(phase_mat_names[pi]);
            }
        }
        pt.material_slots = beauty_slots;

        const Mat4f world_xform = mul_mat4(m_y2z, make_hf_trs(pos, rot, scl));
        const GeometryId gid{next_id++};
        const InstanceId iid{next_id++};
        if (!out.has_primary_instance) {
            out.has_primary_instance = true;
            out.primary_instance_id = iid;
            out.primary_pos = pos;
            out.primary_rot_deg = rot;
            out.primary_scale = scl;
        }

        PhaseTreeGeometryDesc pt_diag = pt;
        pt_diag.material_slots.assign(phasetree_max_phases, diag_pt_mat);

        out.beauty_scene.phasetree_geometries.emplace(gid, std::move(pt));
        out.beauty_scene.instances.emplace(iid, InstanceDesc{
            .name = name, .geometry = gid, .transform = world_xform});

        out.phase_diag_scene.phasetree_geometries.emplace(gid, pt_diag);
        out.phase_diag_scene.instances.emplace(iid, InstanceDesc{
            .name = name, .geometry = gid, .transform = world_xform});

        out.sculpt_diag_scene.phasetree_geometries.emplace(gid, pt_diag);
        out.sculpt_diag_scene.instances.emplace(iid, InstanceDesc{
            .name = name, .geometry = gid, .transform = world_xform});

        out.groove_diag_scene.phasetree_geometries.emplace(gid, std::move(pt_diag));
        out.groove_diag_scene.instances.emplace(iid, InstanceDesc{
            .name = name, .geometry = gid, .transform = world_xform});
    }

    // Parse lights
    yyjson_val *lights = req_arr(root, "lights", "root");
    if (yyjson_arr_size(lights) == 0u) {
        throw std::runtime_error{"Scene IR 'lights' array must not be empty"};
    }
    yyjson_arr_iter l_it = yyjson_arr_iter_with(lights);
    while (yyjson_val *lv = yyjson_arr_iter_next(&l_it)) {
        const std::string lid_name = req_str(lv, "id", "light");
        const std::string ltype = req_str(lv, "type", lid_name);
        const Vec3f pos_p = yup_to_zup(req_vec3(lv, "position", lid_name));
        const Vec3f col = req_vec3(lv, "color_linear", lid_name);
        const float power = req_float(lv, "power_w", lid_name);

        LightDesc ld{};
        ld.name = lid_name;
        ld.color = col;
        ld.power = power;
        ld.normalize = true;
        ld.use_mis = true;
        ld.cast_shadow = opt_bool(lv, "cast_shadow", true);
        // Hide studio softboxes from camera rays (visible to diffuse/glossy/transmission/shadow)
        ld.visibility_mask =
            visibility_bit(RayVisibility::diffuse) |
            visibility_bit(RayVisibility::glossy) |
            visibility_bit(RayVisibility::transmission) |
            visibility_bit(RayVisibility::shadow);

        if (ltype == "area") {
            const Vec3f tgt_p = yup_to_zup(opt_vec3(lv, "target", {0.0f, 0.0f, 0.0f}));
            ld.type = LightType::area;
            ld.transform = make_area_light_transform(pos_p, tgt_p);
            ld.size = opt_float(lv, "size_u", 1.0f);
            ld.size_y = opt_float(lv, "size_v", ld.size);
            ld.spread = std::clamp(opt_float(lv, "spread_deg", 180.0f), 5.0f, 180.0f) * kDeg2Rad;
            ld.ellipse = opt_str(lv, "shape", "rect") == "disk";
        } else if (ltype == "distant" || ltype == "sun") {
            // `position` = distant source point or direction FROM sun, `target` = lit point
            const Vec3f tgt_p = yup_to_zup(opt_vec3(lv, "target", {0.0f, 0.0f, 0.0f}));
            ld.type = LightType::distant;
            ld.transform = make_area_light_transform(pos_p, tgt_p);
            ld.angle = std::clamp(opt_float(lv, "angle_deg", 1.5f), 0.1f, 30.0f) * kDeg2Rad;
            ld.normalize = true;
        } else if (ltype == "spot") {
            const Vec3f tgt_p = yup_to_zup(opt_vec3(lv, "target", {0.0f, 0.0f, 0.0f}));
            ld.type = LightType::spot;
            ld.transform = make_area_light_transform(pos_p, tgt_p);
            ld.size = opt_float(lv, "radius", 0.04f);
            ld.spot_angle = std::clamp(opt_float(lv, "spot_angle_deg", 55.0f), 5.0f, 175.0f) * kDeg2Rad;
            ld.spot_smooth = std::clamp(opt_float(lv, "spot_smooth", 0.35f), 0.0f, 1.0f);
            ld.is_sphere = true;
        } else if (ltype == "point") {
            ld.type = LightType::point;
            Mat4f m{};
            m.elements[12u] = pos_p.x; m.elements[13u] = pos_p.y; m.elements[14u] = pos_p.z;
            ld.transform = m;
            ld.size = opt_float(lv, "radius", 0.05f);
            ld.is_sphere = true;
        } else {
            throw std::runtime_error{"Unsupported light type '" + ltype + "' on '" + lid_name + "'"};
        }
        out.beauty_scene.lights.emplace(LightId{next_id++}, std::move(ld));
    }

    // Parse camera (allow --camera override from `cameras` map)
    yyjson_val *cam_val = req_obj(root, "camera", "root");
    if (!camera_override.empty()) {
        yyjson_val *cams = yyjson_obj_get(root, "cameras");
        if (!cams || !yyjson_is_obj(cams)) {
            throw std::runtime_error{"--camera requested, but Scene IR has no 'cameras' map"};
        }
        yyjson_val *found = yyjson_obj_get(cams, camera_override.c_str());
        if (!found || !yyjson_is_obj(found)) {
            throw std::runtime_error{"Camera '" + camera_override + "' not found in Scene IR 'cameras'"};
        }
        cam_val = found;
    }
    out.camera_name = opt_str(cam_val, "name", "studio_main");
    const Vec3f cam_pos_p = yup_to_zup(req_vec3(cam_val, "position", "camera"));
    const Vec3f cam_tgt_p = yup_to_zup(req_vec3(cam_val, "target", "camera"));
    const Vec3f cam_up_p = yup_to_zup(req_vec3(cam_val, "up", "camera"));
    const float vfov_deg = req_float(cam_val, "vertical_fov_deg", "camera");
    if (!(vfov_deg > 0.0f && vfov_deg < 179.0f)) {
        throw std::runtime_error{"Invalid camera.vertical_fov_deg"};
    }
    out.exposure_ev = opt_float(cam_val, "exposure_ev", 0.0f);

    CameraDesc cam{};
    cam.name = out.camera_name;
    cam.projection = CameraProjection::perspective;
    cam.transform = make_camera_transform(cam_pos_p, cam_tgt_p, cam_up_p);
    cam.field_of_view = vfov_deg * kDeg2Rad;
    cam.horizontal_field_of_view = vfov_deg * kDeg2Rad;
    cam.sensor_fit = CameraSensorFit::vertical;
    cam.near_clip = opt_float(cam_val, "near_clip_m", 0.01f);
    cam.far_clip = opt_float(cam_val, "far_clip_m", 260.0f);
    cam.aperture_radius = opt_float(cam_val, "aperture_radius_m", 0.0f);
    const Vec3f cam_delta = {
        cam_tgt_p.x - cam_pos_p.x, cam_tgt_p.y - cam_pos_p.y, cam_tgt_p.z - cam_pos_p.z};
    const float auto_dist = std::max(
        0.05f, std::sqrt(cam_delta.x * cam_delta.x + cam_delta.y * cam_delta.y + cam_delta.z * cam_delta.z));
    cam.focal_distance = opt_float(cam_val, "focus_distance_m", auto_dist);
    cam.aperture_blades = static_cast<std::uint32_t>(std::max(opt_int(cam_val, "aperture_blades", 0), 0));

    const float sensor_w_mm = opt_float(cam_val, "sensor_width_mm", 36.0f);
    const float sensor_h_mm = opt_float(cam_val, "sensor_height_mm", 20.25f);
    out.default_sensor_diagonal_mm = opt_float(
        cam_val, "lens_diagonal_mm", std::hypot(sensor_w_mm, sensor_h_mm));
    out.default_focus_distance_m = cam.focal_distance;
    out.default_lens_file = opt_str(cam_val, "lens_file", "");
    out.default_lens_stop_mm = opt_float(cam_val, "lens_stop_mm", 0.0f);

    const CameraId cid{next_id++};
    out.beauty_scene.cameras.emplace(cid, cam);
    out.beauty_scene.active_camera = cid;
    out.phase_diag_scene.cameras.emplace(cid, cam);
    out.phase_diag_scene.active_camera = cid;
    out.sculpt_diag_scene.cameras.emplace(cid, cam);
    out.sculpt_diag_scene.active_camera = cid;
    out.groove_diag_scene.cameras.emplace(cid, cam);
    out.groove_diag_scene.active_camera = cid;

    return out;
}
} // namespace psycles::apps::hf
