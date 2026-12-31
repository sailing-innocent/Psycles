#include "aged_glaze_material.h"

#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

namespace psycles::apps::hf {
namespace {

using namespace psycles::compiler;
using namespace psycles::scene;

void check(bool ok, const char *what) {
    if (!ok) {
        throw std::runtime_error(std::string{"AgedGlaze06 ShaderGraph build failed at "} + what);
    }
}

[[nodiscard]] OutputRef make_const_float(ShaderGraph &g, float v) {
    const auto n = g.add_node(node_type::constant_float, "ConstFloat");
    check(g.set_input(n, "Value", SocketValue::floating(v)), "const_float");
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_const_color(ShaderGraph &g, Vec3f c) {
    const auto n = g.add_node(node_type::constant_color, "ConstColor");
    check(g.set_input(n, "Color", SocketValue::color(c)), "const_color");
    return {n, "Color"};
}

[[nodiscard]] OutputRef make_map_range(
    ShaderGraph &g, OutputRef value,
    float from_min, float from_max, float to_min, float to_max,
    bool clamp = true, const char *interp = "SMOOTHSTEP") {
    const auto n = g.add_node(node_type::map_range, "MapRange");
    check(g.set_property(n, "DataType", SocketValue::string("FLOAT")) &&
              g.set_property(n, "Interpolation", SocketValue::string(interp)) &&
              g.set_property(n, "Clamp", SocketValue::boolean(clamp)) &&
              g.connect(value, n, "Value") &&
              g.set_input(n, "FromMin", SocketValue::floating(from_min)) &&
              g.set_input(n, "FromMax", SocketValue::floating(from_max)) &&
              g.set_input(n, "ToMin", SocketValue::floating(to_min)) &&
              g.set_input(n, "ToMax", SocketValue::floating(to_max)),
          "map_range");
    return {n, "Result"};
}

[[nodiscard]] OutputRef make_math_binary(
    ShaderGraph &g, const char *node_t, OutputRef a, OutputRef b) {
    const auto n = g.add_node(node_t, "MathBin");
    check(g.connect(a, n, "A") && g.connect(b, n, "B"), "math_binary");
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_math_scale(ShaderGraph &g, OutputRef a, float s) {
    const auto n = g.add_node(node_type::multiply_float, "ScaleFloat");
    check(g.connect(a, n, "A") && g.set_input(n, "B", SocketValue::floating(s)), "math_scale");
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_math_add_const(ShaderGraph &g, OutputRef a, float b) {
    const auto n = g.add_node(node_type::add_float, "AddConst");
    check(g.connect(a, n, "A") && g.set_input(n, "B", SocketValue::floating(b)), "math_add_const");
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_clamp01(ShaderGraph &g, OutputRef a) {
    return make_map_range(g, a, 0.0f, 1.0f, 0.0f, 1.0f, true, "LINEAR");
}

[[nodiscard]] OutputRef make_clamp_range(ShaderGraph &g, OutputRef a, float lo, float hi) {
    return make_map_range(g, a, lo, hi, lo, hi, true, "LINEAR");
}

[[nodiscard]] OutputRef make_mix_float(
    ShaderGraph &g, OutputRef factor, OutputRef a, OutputRef b) {
    const auto t = make_clamp01(g, factor);
    const auto diff = make_math_binary(g, node_type::subtract_float, b, a);
    return make_math_binary(g, node_type::add_float, a,
                            make_math_binary(g, node_type::multiply_float, t, diff));
}

[[nodiscard]] OutputRef make_mix_float_const_b(
    ShaderGraph &g, OutputRef factor, OutputRef a, float b) {
    return make_mix_float(g, factor, a, make_const_float(g, b));
}

[[nodiscard]] OutputRef make_mix_color_const_b(
    ShaderGraph &g, OutputRef factor, OutputRef a, Vec3f b) {
    const auto n = g.add_node(node_type::mix_color, "MixColorConstB");
    check(g.set_property(n, "BlendMode", SocketValue::string("MIX")) &&
              g.set_property(n, "ClampFactor", SocketValue::boolean(true)) &&
              g.set_property(n, "ClampResult", SocketValue::boolean(true)) &&
              g.connect(factor, n, "Factor") &&
              g.connect(a, n, "A") &&
              g.set_input(n, "B", SocketValue::color(b)),
          "mix_color_const_b");
    return {n, "Color"};
}

[[nodiscard]] OutputRef make_noise(
    ShaderGraph &g, OutputRef pos_vec, float scale, float detail,
    float roughness, float distortion = 0.0f) {
    const auto n = g.add_node(node_type::noise_texture, "Noise3D");
    check(g.set_property(n, "Dimensions", SocketValue::unsigned_integer(3u)) &&
              g.set_property(n, "Normalize", SocketValue::boolean(true)) &&
              g.set_property(n, "NoiseType", SocketValue::string("FBM")) &&
              g.connect(pos_vec, n, "Vector") &&
              g.set_input(n, "Scale", SocketValue::floating(scale)) &&
              g.set_input(n, "Detail", SocketValue::floating(detail)) &&
              g.set_input(n, "Roughness", SocketValue::floating(roughness)) &&
              g.set_input(n, "Distortion", SocketValue::floating(distortion)),
          "noise_texture");
    return {n, "Factor"};
}

[[nodiscard]] OutputRef make_voronoi(
    ShaderGraph &g, OutputRef pos_vec, float scale, const char *feature,
    float randomness = 1.0f) {
    const auto n = g.add_node(node_type::voronoi_texture, "Voronoi3D");
    check(g.set_property(n, "Dimensions", SocketValue::unsigned_integer(3u)) &&
              g.set_property(n, "Feature", SocketValue::string(feature)) &&
              g.set_property(n, "DistanceMetric", SocketValue::string("EUCLIDEAN")) &&
              g.connect(pos_vec, n, "Vector") &&
              g.set_input(n, "Scale", SocketValue::floating(scale)) &&
              g.set_input(n, "Randomness", SocketValue::floating(randomness)),
          "voronoi_texture");
    return {n, "Distance"};
}

[[nodiscard]] OutputRef make_sqrt(ShaderGraph &g, OutputRef a, const char *label) {
    const auto n = g.add_node(node_type::math, label);
    check(g.set_property(n, "Operation", SocketValue::string("SQRT")) &&
              g.set_property(n, "Clamp", SocketValue::boolean(false)) &&
              g.connect(a, n, "A"),
          label);
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_divide(ShaderGraph &g, OutputRef a, OutputRef b, const char *label) {
    const auto n = g.add_node(node_type::math, label);
    check(g.set_property(n, "Operation", SocketValue::string("DIVIDE")) &&
              g.set_property(n, "Clamp", SocketValue::boolean(false)) &&
              g.connect(a, n, "A") && g.connect(b, n, "B"),
          label);
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_exp_neg(ShaderGraph &g, OutputRef w, float tau, const char *label) {
    const auto neg = make_math_scale(g, w, -std::max(tau, 0.0f));
    const auto n = g.add_node(node_type::math, label);
    check(g.set_property(n, "Operation", SocketValue::string("EXPONENT")) &&
              g.set_property(n, "Clamp", SocketValue::boolean(false)) &&
              g.connect(neg, n, "A"),
          label);
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_bump(
    ShaderGraph &g, OutputRef height, float strength, float distance) {
    const auto n = g.add_node(node_type::bump, "Bump06");
    check(g.connect(height, n, "Height") &&
              g.set_input(n, "Strength", SocketValue::floating(strength)) &&
              g.set_input(n, "Distance", SocketValue::floating(distance)) &&
              g.set_input(n, "FilterWidth", SocketValue::floating(0.1f)),
          "bump06");
    return {n, "Normal"};
}

// Analytical Nyquist retention factor keep(L) = 1 / (1 + (0.75 * w_px / L)^2).
// Smoothly transitions sub-pixel grain from crisp macro detail -> mean color + roughness widening.
[[nodiscard]] OutputRef make_footprint_keep(
    ShaderGraph &g, OutputRef w_px, float feature_m, float filter_scale) {
    if (filter_scale <= 1.0e-5f || feature_m <= 1.0e-6f) {
        return make_const_float(g, 1.0f);
    }
    const float inv_l = (0.75f * filter_scale) / feature_m;
    const auto r = make_math_scale(g, w_px, inv_l);
    const auto r2 = make_math_binary(g, node_type::multiply_float, r, r);
    const auto denom = make_math_add_const(g, r2, 1.0f);
    return make_divide(g, make_const_float(g, 1.0f), denom, "FootprintKeep");
}

struct SampledZoneRgba {
    OutputRef exposure;
    OutputRef grip;
    OutputRef groove;
    OutputRef leeward;
};

struct SampledHat07History {
    OutputRef runoff_center;
    OutputRef runoff_rim;
    OutputRef grip_rub;
    OutputRef crevice_deposit;
    OutputRef ink_paint;
};

[[nodiscard]] OutputRef make_abs_float_06(ShaderGraph &g, OutputRef a) {
    return make_math_binary(g, node_type::maximum_float, a, make_math_scale(g, a, -1.0f));
}

[[nodiscard]] OutputRef build_geom_normal_z_06(ShaderGraph &g) {
    const auto geom = g.add_node(node_type::geometry, "GeomNode07");
    const auto n2v = g.add_node(node_type::normal_to_vector, "GeomN2V07");
    const auto dotz = g.add_node(node_type::vector_math, "GeomDotZ07");
    check(g.connect({geom, "GeometricNormal"}, n2v, "Normal") &&
              g.set_property(dotz, "Operation", SocketValue::string("DOT_PRODUCT")) &&
              g.connect({n2v, "Vector"}, dotz, "A") &&
              g.set_input(dotz, "B", SocketValue::vector({0.0f, 0.0f, 1.0f})),
          "geom_normal_z_07");
    return {dotz, "Value"};
}

[[nodiscard]] OutputRef build_crown_map_uv_07(
    ShaderGraph &g, OutputRef obj_p, const CeramicMaterialParams &c) {
    const auto du = g.add_node(node_type::vector_math, "CrownDotU07");
    const auto dv = g.add_node(node_type::vector_math, "CrownDotV07");
    check(g.set_property(du, "Operation", SocketValue::string("DOT_PRODUCT")) &&
              g.connect(obj_p, du, "A") &&
              g.set_input(du, "B", SocketValue::vector(c.crown_map_eu)) &&
              g.set_property(dv, "Operation", SocketValue::string("DOT_PRODUCT")) &&
              g.connect(obj_p, dv, "A") &&
              g.set_input(dv, "B", SocketValue::vector(c.crown_map_ev)),
          "crown_dot_uv_07");
    const float ext = std::max(c.crown_map_extent_m, 0.01f);
    const auto u_tex = make_map_range(g, {du, "Value"}, -ext, ext, 0.0f, 1.0f, false, "LINEAR");
    const auto v_tex = make_map_range(g, {dv, "Value"}, -ext, ext, 0.0f, 1.0f, false, "LINEAR");
    const auto uv = g.add_node(node_type::combine_xyz, "CrownMapUV07");
    check(g.connect(u_tex, uv, "X") &&
              g.connect(v_tex, uv, "Y") &&
              g.set_input(uv, "Z", SocketValue::floating(0.0f)),
          "crown_map_uv_07");
    return {uv, "Vector"};
}

// Exact pole-free, seam-free full-hat meridian-disk UV matching Exp 05 bit-for-bit.
[[nodiscard]] OutputRef build_hat_meridian_disk_uv_07(
    ShaderGraph &g, OutputRef sep_x, OutputRef sep_y, OutputRef sep_z, float r_max_m) {
    const auto r2 = make_math_binary(
        g, node_type::add_float,
        make_math_binary(g, node_type::multiply_float, sep_x, sep_x),
        make_math_binary(g, node_type::multiply_float, sep_z, sep_z));
    const auto r = make_sqrt(g, r2, "Hat07DiskR");
    const auto t_crown = make_map_range(g, sep_y, 0.355f, 0.405f, 0.0f, 1.0f, true, "SMOOTHSTEP");
    const auto r_floor = make_map_range(g, t_crown, 0.0f, 1.0f, 0.165f, 0.0f, true, "LINEAR");
    const auto add_r = make_math_binary(
        g, node_type::maximum_float,
        make_math_binary(g, node_type::subtract_float, r_floor, r),
        make_const_float(g, 0.0f));
    const auto add_y = make_map_range(g, sep_y, 0.375f, -0.225f, 0.0f, 0.600f, true, "LINEAR");
    const auto s_extra = make_math_binary(g, node_type::add_float, add_r, add_y);
    const auto r_safe = make_math_binary(g, node_type::maximum_float, r, make_const_float(g, 1.0e-4f));
    const auto scale = make_math_add_const(g, make_divide(g, s_extra, r_safe, "Hat07DiskRatio"), 1.0f);
    const float rm = std::max(r_max_m, 0.25f);
    const auto u_tex = make_map_range(
        g, make_math_binary(g, node_type::multiply_float, sep_x, scale), -rm, rm, 0.0f, 1.0f, false, "LINEAR");
    const auto v_tex = make_map_range(
        g, make_math_binary(g, node_type::multiply_float, sep_z, scale), -rm, rm, 0.0f, 1.0f, false, "LINEAR");
    const auto uv = g.add_node(node_type::combine_xyz, "Hat07MeridianUV");
    check(g.connect(u_tex, uv, "X") && g.connect(v_tex, uv, "Y") &&
              g.set_input(uv, "Z", SocketValue::floating(0.0f)),
          "hat07_meridian_uv");
    return {uv, "Vector"};
}

[[nodiscard]] SampledZoneRgba sample_data_rgba_07(
    ShaderGraph &g, OutputRef uv, std::uint64_t image_id, const char *label, const char *ext = "CLIP") {
    const auto img = g.add_node(node_type::image_texture, label);
    const auto sep = g.add_node(node_type::separate_color, "SepData07");
    check(g.connect(uv, img, "Vector") &&
              g.set_property(img, "Image", SocketValue::unsigned_integer(image_id)) &&
              g.set_property(img, "Interpolation", SocketValue::string("Linear")) &&
              g.set_property(img, "Extension", SocketValue::string(ext)) &&
              g.set_property(img, "Projection", SocketValue::string("FLAT")) &&
              g.set_property(img, "ProjectionBlend", SocketValue::floating(0.0f)) &&
              g.set_property(img, "ColorSpace", SocketValue::string("Non-Color")) &&
              g.set_property(img, "UnassociateAlpha", SocketValue::boolean(false)) &&
              g.set_property(sep, "Mode", SocketValue::string("RGB")) &&
              g.connect({img, "Color"}, sep, "Color"),
          label);
    return {{sep, "R"}, {sep, "G"}, {sep, "B"}, {img, "Alpha"}};
}

[[nodiscard]] OutputRef build_revolve_parametric_uv_07(ShaderGraph &g) {
    const auto geom = g.add_node(node_type::geometry, "RevParamGeom07");
    const auto p2v = g.add_node(node_type::point_to_vector, "RevParamP2V07");
    const auto v2c = g.add_node(node_type::vector_to_color, "RevParamV2C07");
    const auto sep = g.add_node(node_type::separate_xyz, "RevParamSep07");
    check(g.connect({geom, "Parametric"}, p2v, "Point") &&
              g.connect({p2v, "Vector"}, v2c, "Vector") &&
              g.connect({v2c, "Color"}, sep, "Vector"),
          "rev_param_sep_07");
    // Clamp V strictly inside (0, 1) while leaving U periodic for REPEAT extension
    const auto v_clamped = make_clamp_range(g, {sep, "Y"}, 0.001f, 0.999f);
    const auto uv = g.add_node(node_type::combine_xyz, "RevParamUV07");
    check(g.connect({sep, "X"}, uv, "X") &&
              g.connect(v_clamped, uv, "Y") &&
              g.set_input(uv, "Z", SocketValue::floating(0.0f)),
          "rev_param_uv_07");
    return {uv, "Vector"};
}

[[nodiscard]] OutputRef build_mesh_uv_07(ShaderGraph &g) {
    const auto uvm = g.add_node(node_type::uv_map, "MeshUVMap07");
    const auto p2v = g.add_node(node_type::point_to_vector, "MeshUVP2V07");
    const auto v2c = g.add_node(node_type::vector_to_color, "MeshUVV2C07");
    const auto sep = g.add_node(node_type::separate_xyz, "MeshUVSep07");
    check(g.connect({uvm, "UV"}, p2v, "Point") &&
              g.connect({p2v, "Vector"}, v2c, "Vector") &&
              g.connect({v2c, "Color"}, sep, "Vector"),
          "mesh_uv_sep_07");
    const auto v_clamped = make_clamp_range(g, {sep, "Y"}, 0.001f, 0.999f);
    const auto uv = g.add_node(node_type::combine_xyz, "MeshUVComb07");
    check(g.connect({sep, "X"}, uv, "X") &&
              g.connect(v_clamped, uv, "Y") &&
              g.set_input(uv, "Z", SocketValue::floating(0.0f)),
          "mesh_uv_comb_07");
    return {uv, "Vector"};
}

// Single authoritative 07 full-hat / revolve 4-zone parser (07-golden-hat.md Sec 2.2 & Spike 3).
// Used identically by Beauty BSDF, glaze06_bsdf diag, and glaze06_zones diag!
void sample_hat_07_zones_once(
    ShaderGraph &g, OutputRef sep_x, OutputRef sep_y, OutputRef sep_z,
    const CeramicMaterialParams &craft,
    SampledZoneRgba &out_zones, SampledHat07History &out_hist) {
    if (craft.weather_env_map_image_id == 0u || craft.weather_wear_map_image_id == 0u) {
        throw std::runtime_error{
            "MAT_GOLDEN_GLAZE_07 requires weather_env_map_path and weather_wear_map_path (never falls back to coupon)"};
    }
    const bool is_mesh_uv = (craft.weather_uv_mode == "mesh_uv") ||
                            (craft.use_mesh_attrs && craft.weather_uv_mode == "revolve_parametric");
    const bool is_rev_uv = (craft.weather_uv_mode == "revolve_parametric") || is_mesh_uv;
    const auto w_uv = is_mesh_uv
        ? build_mesh_uv_07(g)
        : (craft.weather_uv_mode == "revolve_parametric"
               ? build_revolve_parametric_uv_07(g)
               : build_hat_meridian_disk_uv_07(g, sep_x, sep_y, sep_z, craft.weather_map_r_max_m));
    const char *tex_ext = is_rev_uv ? "REPEAT" : "CLIP";
    const auto env = sample_data_rgba_07(g, w_uv, craft.weather_env_map_image_id, "Hat07WeatherEnv", tex_ext);
    const auto wear = sample_data_rgba_07(g, w_uv, craft.weather_wear_map_image_id, "Hat07WeatherWear", tex_ext);

    const auto gd_attr = g.add_node(node_type::attribute, "Hat07GrooveDepth");
    check(g.set_property(
              gd_attr, "Attribute",
              SocketValue::string(craft.use_mesh_attrs ? "hf_mesh_groove" : "hf:groove_depth")),
          "hat07_groove_depth");
    const float grv_ref = (craft.groove_pool_ref_m > 1.0e-5f) ? craft.groove_pool_ref_m : 0.018f;
    const auto grv_norm = make_map_range(g, {gd_attr, "Fac"}, 0.0f, grv_ref, 0.0f, 1.0f, true, "LINEAR");

    // leeward_preserve = clamp(1.0 - 1.4 * weather_env.R, 0, 1)
    const auto lee_raw = make_clamp01(
        g, make_math_binary(g, node_type::subtract_float,
                            make_const_float(g, 1.0f), make_math_scale(g, env.exposure, 1.4f)));

    out_zones = {
        .exposure = make_clamp01(g, env.exposure),
        .grip = make_clamp01(g, wear.exposure), // wear.R = grip_polish
        .groove = grv_norm,
        .leeward = lee_raw};
    out_hist = {
        .runoff_center = make_clamp01(g, env.grip),        // env.G = runoff_center
        .runoff_rim = make_clamp01(g, env.groove),         // env.B = runoff_rim
        .grip_rub = make_clamp01(g, wear.grip),            // wear.G = grip_rub_through
        .crevice_deposit = make_clamp01(g, wear.groove),   // wear.B = crevice_deposit
        .ink_paint = make_clamp01(g, env.leeward)};        // env.A = ceramic ink brush mask
}

[[nodiscard]] OutputRef build_coupon_zone_uv(
    ShaderGraph &g, OutputRef sep_x, OutputRef sep_z, const AgedGlaze06Params &p) {
    const float u0 = p.zone_u_bounds.x;
    const float u1 = std::max(p.zone_u_bounds.y, u0 + 0.01f);
    const float v0 = p.zone_v_bounds.x;
    const float v1 = std::max(p.zone_v_bounds.y, v0 + 0.01f);
    const auto u_tex = make_map_range(g, sep_x, u0, u1, 0.0f, 1.0f, true, "LINEAR");
    const auto v_tex = make_map_range(g, sep_z, v0, v1, 0.0f, 1.0f, true, "LINEAR");
    const auto uv = g.add_node(node_type::combine_xyz, "ZoneUV06");
    check(g.connect(u_tex, uv, "X") &&
              g.connect(v_tex, uv, "Y") &&
              g.set_input(uv, "Z", SocketValue::floating(0.0f)),
          "zone_uv_06");
    return {uv, "Vector"};
}

[[nodiscard]] SampledZoneRgba sample_zone_map_06(
    ShaderGraph &g, OutputRef uv, std::uint64_t image_id) {
    const auto img = g.add_node(node_type::image_texture, "ZoneMap06Tex");
    const auto sep = g.add_node(node_type::separate_color, "ZoneMap06Sep");
    check(g.connect(uv, img, "Vector") &&
              g.set_property(img, "Image", SocketValue::unsigned_integer(image_id)) &&
              g.set_property(img, "Interpolation", SocketValue::string("Linear")) &&
              g.set_property(img, "Extension", SocketValue::string("EXTEND")) &&
              g.set_property(img, "Projection", SocketValue::string("FLAT")) &&
              g.set_property(img, "ProjectionBlend", SocketValue::floating(0.0f)) &&
              g.set_property(img, "ColorSpace", SocketValue::string("Non-Color")) &&
              g.set_property(img, "UnassociateAlpha", SocketValue::boolean(false)) &&
              g.set_property(sep, "Mode", SocketValue::string("RGB")) &&
              g.connect({img, "Color"}, sep, "Color"),
          "zone_map_06");
    return {{sep, "R"}, {sep, "G"}, {sep, "B"}, {img, "Alpha"}};
}

struct AgedGlaze06Eval {
    OutputRef base_color;
    OutputRef body_rough;
    OutputRef coat_rough;
    OutputRef coat_weight;
    OutputRef body_normal;
    OutputRef coat_normal;
};

// Shared evaluator powering BOTH beauty BSDF and exact BSDF diagnostic pass (`--mode glaze06_bsdf`).
// Supports isolated 06 coupon (`MAT_AGED_GLAZE_06`) and 07 full-hat confluence (`MAT_GOLDEN_GLAZE_07`).
[[nodiscard]] AgedGlaze06Eval eval_aged_glaze_06_fields(
    ShaderGraph &g, const AgedGlaze06Params &p, const CeramicMaterialParams *craft, bool need_normals) {
    const auto obj_attr = g.add_node(node_type::attribute, "HFObjectP06");
    check(g.set_property(obj_attr, "Attribute", SocketValue::string("hf:object_p")), "obj_p_06");
    const OutputRef obj_p{obj_attr, "Vector"};

    // Pixel footprint w_px = ViewDistance * pixel_rad (meters/pixel in object space)
    OutputRef w_px = make_const_float(g, 0.0f);
    if (p.pixel_rad > 1.0e-7f && p.footprint_filter_scale > 1.0e-5f) {
        const auto cam_d = g.add_node(node_type::camera_data, "CamData06");
        w_px = make_math_scale(g, {cam_d, "View Distance"}, p.pixel_rad);
    }

    // Spatial zone mask: explicit 07 full-hat meridian sampling OR 06 coupon XZ map (never mixed!)
    const bool is_hat_07 = (p.archetype == "MAT_GOLDEN_GLAZE_07");
    std::optional<SampledZoneRgba> zone;
    std::optional<SampledHat07History> hat_hist;
    std::optional<OutputRef> obj_y_ref;
    if (is_hat_07) {
        if (!craft) {
            throw std::runtime_error{"MAT_GOLDEN_GLAZE_07 requires craft parameters"};
        }
        const auto sep_p = g.add_node(node_type::separate_xyz, "ObjPXYZ07");
        check(g.connect({obj_attr, "Color"}, sep_p, "Vector"), "sep_xyz_07");
        obj_y_ref = OutputRef{sep_p, "Y"};
        SampledZoneRgba z07{};
        SampledHat07History h07{};
        sample_hat_07_zones_once(g, {sep_p, "X"}, {sep_p, "Y"}, {sep_p, "Z"}, *craft, z07, h07);
        zone = z07;
        hat_hist = h07;
    } else {
        const bool has_zones =
            p.zone_map_image_id != 0u &&
            (p.zone_exposure_strength > 1.0e-4f || p.zone_grip_strength > 1.0e-4f ||
             p.zone_groove_strength > 1.0e-4f || p.zone_leeward_strength > 1.0e-4f);
        if (has_zones) {
            const auto sep_p = g.add_node(node_type::separate_xyz, "ObjPXYZ06");
            check(g.connect({obj_attr, "Color"}, sep_p, "Vector"), "sep_xyz_06");
            obj_y_ref = OutputRef{sep_p, "Y"};
            const auto z_uv = build_coupon_zone_uv(g, {sep_p, "X"}, {sep_p, "Z"}, p);
            zone = sample_zone_map_06(g, z_uv, p.zone_map_image_id);
        }
    }

    // 1. Broad kiln thickness & subtle clay-under-glaze carrier (matches real pottery macro flow)
    const auto flow_map = g.add_node(node_type::mapping, "GlazeFlowMap06");
    check(g.connect(obj_p, flow_map, "Vector") &&
              g.set_input(flow_map, "Scale", SocketValue::vector({1.35f, 0.72f, 1.35f})),
          "flow_map_06");
    const auto macro_n = make_noise(g, {flow_map, "Vector"}, 7.5f, 4.0f, 0.56f, 0.24f);
    const auto melt_mod = make_noise(g, obj_p, 22.0f, 3.0f, 0.55f, 0.22f);

    // Symmetric kiln depth variation around target base_color (preserves nominal delta-EV!)
    auto col = make_const_color(g, p.base_color);
    if (p.kiln_mottle_strength > 1.0e-4f) {
        const Vec3f deeper_amber = p.mottle_deep_color.value_or(Vec3f{
            p.base_color.x * 0.76f,
            p.base_color.y * 0.64f,
            p.base_color.z * 0.42f});
        const Vec3f warmer_honey = p.mottle_light_color.value_or(Vec3f{
            std::min(p.base_color.x * 1.14f, 1.0f),
            std::min(p.base_color.y * 1.14f, 1.0f),
            std::min(p.base_color.z * 1.05f, 1.0f)});
        const auto deep_w = make_math_scale(
            g, make_map_range(g, macro_n, 0.48f, 0.14f, 0.0f, 1.0f),
            std::clamp(p.kiln_mottle_strength, 0.0f, 0.65f));
        const auto warm_w = make_math_scale(
            g, make_map_range(g, macro_n, 0.52f, 0.86f, 0.0f, 1.0f),
            std::clamp(p.kiln_mottle_strength * 0.65f, 0.0f, 0.50f));
        col = make_mix_color_const_b(g, deep_w, col, deeper_amber);
        col = make_mix_color_const_b(g, warm_w, col, warmer_honey);
    }

    // 2. Ordered, UNCLAMPED base roughness & coat weight (NO 0.22 ceiling!)
    const auto fine_var = make_noise(g, obj_p, 38.0f, 4.0f, 0.58f);
    const float br_lo = std::clamp(p.roughness - p.body_rough_spread, 0.04f, 0.92f);
    const float br_hi = std::clamp(p.roughness + p.body_rough_spread, br_lo + 0.01f, 0.96f);
    auto body_rough = make_map_range(g, fine_var, 0.0f, 1.0f, br_lo, br_hi, true, "LINEAR");

    const float cr_lo = std::clamp(p.coat_roughness * p.coat_rough_lo_mul, 0.02f, 0.90f);
    const float cr_hi = std::clamp(p.coat_roughness * p.coat_rough_hi_mul, cr_lo + 0.01f, 0.94f);
    auto coat_rough = make_map_range(g, macro_n, 0.0f, 1.0f, cr_lo, cr_hi, true, "LINEAR");

    auto coat_weight = make_const_float(g, std::clamp(p.coat_weight, 0.0f, 1.0f));

    // Macro pottery wobble & wheel rings (baseline ceramic body waviness)
    const auto ring_map = g.add_node(node_type::mapping, "WheelRingMap06");
    check(g.connect(obj_p, ring_map, "Vector") &&
              g.set_input(ring_map, "Scale", SocketValue::vector({1.0f, 8.0f, 1.0f})),
          "ring_map_06");
    const auto wheel_rings = make_noise(g, {ring_map, "Vector"}, 11.0f, 3.0f, 0.45f);
    const auto clay_wobble = make_noise(g, obj_p, 13.0f, 3.0f, 0.46f);

    auto h_body = make_math_binary(
        g, node_type::add_float,
        make_math_scale(g, clay_wobble, 0.52f),
        make_math_binary(g, node_type::add_float,
                         make_math_scale(g, wheel_rings, 0.24f),
                         make_math_scale(g, fine_var, 0.16f)));
    auto h_coat = make_math_binary(
        g, node_type::add_float,
        make_math_scale(g, clay_wobble, 0.72f),
        make_math_scale(g, wheel_rings, 0.18f));

    // Pre-compute 06C zone effective fields (exposure suppressed by grip; leeward preserves quiet glass)
    OutputRef z_exp = make_const_float(g, 0.0f);
    OutputRef z_grip = make_const_float(g, 0.0f);
    OutputRef z_groove = make_const_float(g, 0.0f);
    OutputRef z_leeward = make_const_float(g, 0.0f);
    if (zone) {
        z_grip = make_clamp01(g, make_math_scale(g, zone->grip, p.zone_grip_strength));
        OutputRef grv_raw = zone->groove;
        if (!is_hat_07 && obj_y_ref && p.zone_groove_y_max < 0.90f) {
            const auto grv_y_gate = make_map_range(
                g, *obj_y_ref, p.zone_groove_y_max - 0.012f, p.zone_groove_y_max, 1.0f, 0.0f);
            grv_raw = make_math_binary(g, node_type::multiply_float, grv_raw, grv_y_gate);
        }
        z_groove = make_clamp01(g, make_math_scale(g, grv_raw, p.zone_groove_strength));
        z_leeward = make_clamp01(g, make_math_scale(g, zone->leeward, p.zone_leeward_strength));
        OutputRef exp_base = zone->exposure;
        // Single grip suppression (07-golden-hat.md Sec 2.2: grip suppression applied ONCE!)
        if (p.zone_grip_strength > 1.0e-4f) {
            const auto grip_suppress = make_map_range(g, z_grip, 0.0f, 1.0f, 1.0f, 0.12f, true, "LINEAR");
            exp_base = make_math_binary(g, node_type::multiply_float, exp_base, grip_suppress);
        }
        if (hat_hist && p.hat07_runoff_strength > 1.0e-4f) {
            const auto wash_keep = make_map_range(
                g, make_math_scale(g, hat_hist->runoff_center, std::clamp(p.hat07_runoff_strength, 0.0f, 1.2f)),
                0.0f, 1.0f, 1.0f, 0.22f);
            exp_base = make_math_binary(g, node_type::multiply_float, exp_base, wash_keep);
        }
        z_exp = make_clamp01(g, make_math_scale(g, exp_base, p.zone_exposure_strength));
    }

    // Track Toksvig sub-pixel roughness variance (alpha_lost^2) folded back into BSDF roughness
    OutputRef toksvig_coat_var = make_const_float(g, 0.0f);
    OutputRef toksvig_body_var = make_const_float(g, 0.0f);

    // 3. Shared mineral/iron field (0.1-0.8 mm under-glaze specks; bursts sparsely into pinholes)
    std::optional<OutputRef> iron_v_shared;
    if (p.iron_strength > 1.0e-4f || p.pinhole_strength > 1.0e-4f) {
        iron_v_shared = make_voronoi(g, obj_p, std::max(p.iron_scale, 80.0f), "F1", 0.96f);
    }

    if (p.iron_strength > 1.0e-4f && iron_v_shared) {
        const auto keep_iron = make_footprint_keep(g, w_px, p.iron_feature_m, p.footprint_filter_scale);
        const auto iron_gate = make_map_range(
            g, make_noise(g, obj_p, 65.0f, 3.0f, 0.60f), 0.34f, 0.72f, 0.18f, 1.0f);
        const auto iron_dot = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, *iron_v_shared, 0.0f, 0.165f, 1.0f, 0.0f),
            iron_gate);
        // Energy-conserving footprint filter: lerp(mean_area=0.018, iron_dot, keep_iron)
        const auto iron_filt = make_mix_float(
            g, keep_iron, make_const_float(g, 0.018f), iron_dot);
        const auto iron_w = make_clamp01(g, make_math_scale(g, iron_filt, p.iron_strength));
        // Warm kiln iron-oxide under-glaze tint (NO normal dimple -> stays beneath glossy coat!)
        const Vec3f iron_col{
            p.base_color.x * 0.24f,
            p.base_color.y * 0.16f,
            p.base_color.z * 0.12f};
        col = make_mix_color_const_b(g, iron_w, col, iron_col);
    }

    // 4. Firing bubbles & pinholes (0.2-1.5 mm): sparse independent bubbles + tiny fraction of deep iron bursts
    if (p.pinhole_strength > 1.0e-4f) {
        const auto keep_pin = make_footprint_keep(g, w_px, p.pinhole_feature_m, p.footprint_filter_scale);
        const auto pin_v = make_voronoi(g, obj_p, std::max(p.pinhole_scale, 50.0f), "F1", 0.97f);
        const auto pin_sparse = make_map_range(
            g, make_noise(g, obj_p, 42.0f, 3.0f, 0.58f), 0.54f, 0.70f, 0.0f, 1.0f);
        auto pin_raw = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, pin_v, 0.0f, 0.12f, 1.0f, 0.0f),
            pin_sparse);
        if (iron_v_shared) {
            // Only the rare deepest iron pockets (<0.05) burst into surface micro-pinholes
            const auto iron_burst = make_math_binary(
                g, node_type::multiply_float,
                make_map_range(g, *iron_v_shared, 0.0f, 0.052f, 1.0f, 0.0f),
                make_map_range(g, melt_mod, 0.56f, 0.78f, 0.0f, 0.85f));
            pin_raw = make_math_binary(g, node_type::maximum_float, pin_raw, iron_burst);
        }
        // Energy-conserving color core
        const auto pin_col_m = make_clamp01(
            g, make_math_scale(
                   g, make_mix_float(g, keep_pin, make_const_float(g, 0.006f), pin_raw),
                   p.pinhole_strength));
        const Vec3f pin_dark{
            p.base_color.x * 0.15f,
            p.base_color.y * 0.10f,
            p.base_color.z * 0.08f};
        col = make_mix_color_const_b(g, make_math_scale(g, pin_col_m, 0.85f), col, pin_dark);

        // Local coat break & concave micro-crater normal deflection
        const auto pin_vis = make_math_scale(
            g, make_math_binary(g, node_type::multiply_float, pin_raw, keep_pin),
            p.pinhole_strength);
        coat_weight = make_math_binary(
            g, node_type::multiply_float, coat_weight,
            make_map_range(g, pin_col_m, 0.0f, 1.0f, 1.0f, 0.15f));
        if (p.pinhole_bump_strength > 1.0e-4f) {
            h_coat = make_math_binary(
                g, node_type::subtract_float, h_coat,
                make_math_scale(g, pin_vis, p.pinhole_bump_strength));
            h_body = make_math_binary(
                g, node_type::subtract_float, h_body,
                make_math_scale(g, pin_vis, p.pinhole_bump_strength * 1.15f));
            const auto keep2 = make_math_binary(g, node_type::multiply_float, keep_pin, keep_pin);
            const auto lost = make_math_binary(g, node_type::subtract_float, make_const_float(g, 1.0f), keep2);
            const float v2 = (p.toksvig_pin_rough * p.pinhole_strength) * (p.toksvig_pin_rough * p.pinhole_strength);
            toksvig_coat_var = make_math_binary(
                g, node_type::add_float, toksvig_coat_var, make_math_scale(g, lost, v2));
        }
    }

    // 5. Glaze orange-peel undulation (0.5-3 mm) — bends softbox edges into natural ceramic glints!
    if (p.peel_coat_bump > 1.0e-4f || p.peel_body_bump > 1.0e-4f || p.peel_rough_var > 1.0e-4f) {
        const auto keep_peel = make_footprint_keep(g, w_px, p.peel_feature_m, p.footprint_filter_scale);
        const auto peel_coarse = make_noise(g, obj_p, std::max(p.peel_scale, 60.0f), 2.2f, 0.46f, 0.18f);
        const auto peel_fine = make_noise(g, obj_p, std::max(p.peel_scale * 2.15f, 120.0f), 2.0f, 0.42f, 0.10f);
        const auto peel_h_raw = make_math_binary(
            g, node_type::add_float,
            make_math_scale(g, peel_coarse, 0.68f),
            make_math_scale(g, peel_fine, 0.32f));
        // Spatially varied melt amplitude (never sterile wallpaper!) and polished smoother in grip band
        auto peel_mod = make_map_range(g, melt_mod, 0.18f, 0.85f, 0.58f, 1.25f);
        if (zone && p.zone_grip_strength > 1.0e-4f) {
            const auto grip_smooth = make_map_range(g, z_grip, 0.0f, 1.0f, 1.0f, 0.42f, true, "LINEAR");
            peel_mod = make_math_binary(g, node_type::multiply_float, peel_mod, grip_smooth);
        }
        const auto peel_amp = make_math_binary(g, node_type::multiply_float, peel_mod, keep_peel);
        const auto peel_h = make_math_binary(g, node_type::multiply_float, peel_h_raw, peel_amp);

        if (p.peel_coat_bump > 1.0e-4f) {
            h_coat = make_math_binary(
                g, node_type::add_float, h_coat, make_math_scale(g, peel_h, p.peel_coat_bump));
            const auto keep2 = make_math_binary(g, node_type::multiply_float, keep_peel, keep_peel);
            const auto lost = make_math_binary(g, node_type::subtract_float, make_const_float(g, 1.0f), keep2);
            const float s_norm = std::min(p.peel_coat_bump / 0.80f, 2.0f);
            const float v2 = (p.toksvig_peel_rough * s_norm) * (p.toksvig_peel_rough * s_norm);
            toksvig_coat_var = make_math_binary(
                g, node_type::add_float, toksvig_coat_var, make_math_scale(g, lost, v2));
        }
        if (p.peel_body_bump > 1.0e-4f) {
            h_body = make_math_binary(
                g, node_type::add_float, h_body, make_math_scale(g, peel_h, p.peel_body_bump));
            const auto keep2 = make_math_binary(g, node_type::multiply_float, keep_peel, keep_peel);
            const auto lost = make_math_binary(g, node_type::subtract_float, make_const_float(g, 1.0f), keep2);
            const float s_norm = std::min(p.peel_body_bump / 0.80f, 2.0f);
            const float v2 = (p.toksvig_peel_rough * 0.7f * s_norm) * (p.toksvig_peel_rough * 0.7f * s_norm);
            toksvig_body_var = make_math_binary(
                g, node_type::add_float, toksvig_body_var, make_math_scale(g, lost, v2));
        }
        if (p.peel_rough_var > 1.0e-4f) {
            const auto r_delta = make_math_scale(
                g, make_math_binary(g, node_type::multiply_float,
                                    make_map_range(g, peel_h_raw, 0.20f, 0.80f, -1.0f, 1.0f),
                                    keep_peel),
                p.peel_rough_var);
            coat_rough = make_clamp_range(
                g, make_math_binary(g, node_type::add_float, coat_rough, r_delta), 0.02f, 0.94f);
        }
    }

    // 6. Clustered weathering micro-pits (1-5 mm): eroded patches leaving quiet intact zones!
    if (p.pit_strength > 1.0e-4f) {
        const auto keep_pit = make_footprint_keep(g, w_px, p.pit_feature_m, p.footprint_filter_scale);
        const auto cluster_n = make_noise(g, obj_p, std::max(p.pit_cluster_scale, 8.0f), 3.0f, 0.55f, 0.20f);
        auto cluster_m = make_map_range(g, cluster_n, 0.46f, 0.72f, 0.0f, 1.0f);
        if (zone) {
            if (p.zone_exposure_strength > 1.0e-4f) {
                cluster_m = make_clamp01(
                    g, make_math_binary(
                           g, node_type::add_float, cluster_m,
                           make_math_scale(g, z_exp, 0.58f)));
            }
            if (p.zone_leeward_strength > 1.0e-4f) {
                cluster_m = make_math_binary(
                    g, node_type::multiply_float, cluster_m,
                    make_map_range(g, z_leeward, 0.0f, 1.0f, 1.0f, 0.28f, true, "LINEAR"));
            }
            if (p.zone_grip_strength > 1.0e-4f) {
                cluster_m = make_math_binary(
                    g, node_type::multiply_float, cluster_m,
                    make_map_range(g, z_grip, 0.0f, 1.0f, 1.0f, 0.22f, true, "LINEAR"));
            }
        }
        // Slightly organic warp on pit positions so erosion pits aren't perfect circles
        const auto warp_n = make_noise(g, obj_p, 140.0f, 2.0f, 0.55f);
        const auto warp_v = g.add_node(node_type::combine_xyz, "PitWarpV");
        const auto warp_sc = g.add_node(node_type::vector_math, "PitWarpSc");
        const auto pit_p = g.add_node(node_type::vector_math, "PitPos");
        check(g.connect(warp_n, warp_v, "X") &&
                  g.connect(warp_n, warp_v, "Y") &&
                  g.connect(warp_n, warp_v, "Z") &&
                  g.set_property(warp_sc, "Operation", SocketValue::string("SCALE")) &&
                  g.connect({warp_v, "Vector"}, warp_sc, "A") &&
                  g.set_input(warp_sc, "Scale", SocketValue::floating(0.0022f)) &&
                  g.set_property(pit_p, "Operation", SocketValue::string("ADD")) &&
                  g.connect(obj_p, pit_p, "A") &&
                  g.connect({warp_sc, "Vector"}, pit_p, "B"),
              "pit_warp_06");
        const auto pit_v = make_voronoi(g, {pit_p, "Vector"}, std::max(p.pit_scale, 40.0f), "F1", 0.95f);
        const auto pit_raw = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, pit_v, 0.0f, 0.29f, 1.0f, 0.0f),
            cluster_m);
        // Energy-conserving average pit mask (mean inside clusters ~0.13)
        const auto pit_mean = make_math_scale(g, cluster_m, 0.13f);
        const auto pit_filt = make_clamp01(
            g, make_math_scale(g, make_mix_float(g, keep_pit, pit_mean, pit_raw), p.pit_strength));
        const auto pit_vis = make_math_scale(
            g, make_math_binary(g, node_type::multiply_float, pit_raw, keep_pit), p.pit_strength);

        // Warm weathered umber-ochre oxidation inside shallow erosion pits (never bright chalk!)
        const Vec3f pit_col{
            p.base_color.x * 0.56f,
            p.base_color.y * 0.48f,
            p.base_color.z * 0.42f + 0.0045f};
        col = make_mix_color_const_b(g, make_math_scale(g, pit_filt, 0.55f), col, pit_col);

        // Matte roughness & coat reduction inside eroded pits
        if (p.pit_rough_boost > 1.0e-4f) {
            coat_rough = make_clamp_range(
                g, make_math_binary(g, node_type::add_float, coat_rough,
                                    make_math_scale(g, pit_filt, p.pit_rough_boost)),
                0.02f, 0.94f);
            body_rough = make_clamp_range(
                g, make_math_binary(g, node_type::add_float, body_rough,
                                    make_math_scale(g, pit_filt, p.pit_rough_boost * 0.85f)),
                0.04f, 0.96f);
        }
        coat_weight = make_math_binary(
            g, node_type::multiply_float, coat_weight,
            make_map_range(g, pit_filt, 0.0f, 1.0f, 1.0f, 0.42f));

        if (p.pit_coat_bump > 1.0e-4f) {
            h_coat = make_math_binary(
                g, node_type::subtract_float, h_coat,
                make_math_scale(g, pit_vis, p.pit_coat_bump));
            h_body = make_math_binary(
                g, node_type::subtract_float, h_body,
                make_math_scale(g, pit_vis, p.pit_coat_bump * 0.85f));
            const auto keep2 = make_math_binary(g, node_type::multiply_float, keep_pit, keep_pit);
            const auto lost = make_math_binary(g, node_type::subtract_float, make_const_float(g, 1.0f), keep2);
            const float s_norm = std::min(p.pit_coat_bump / 0.65f, 2.0f);
            const float v2 = (p.toksvig_pit_rough * p.pit_strength * s_norm) *
                             (p.toksvig_pit_rough * p.pit_strength * s_norm);
            toksvig_coat_var = make_math_binary(
                g, node_type::add_float, toksvig_coat_var,
                make_math_binary(g, node_type::multiply_float, make_math_scale(g, lost, v2), cluster_m));
        }
    }

    // 7. Patchy devitrification / matte fogging (10-60 mm) + 06C zoned exposure/leeward/grip/groove
    const auto fog_n = make_noise(g, obj_p, std::max(p.fog_scale, 6.0f), 3.8f, 0.58f, 0.25f);
    if (p.fog_strength > 1.0e-4f || (zone && p.zone_exposure_strength > 1.0e-4f)) {
        auto fog_m = make_math_scale(
            g, make_map_range(g, fog_n, 0.42f, 0.78f, 0.0f, 1.0f),
            std::clamp(p.fog_strength, 0.0f, 1.0f));
        if (zone && p.zone_exposure_strength > 1.0e-4f) {
            const auto exp_break = make_math_binary(
                g, node_type::multiply_float, z_exp,
                make_map_range(g, fog_n, 0.22f, 0.78f, 0.52f, 1.15f));
            fog_m = make_clamp01(
                g, make_math_binary(g, node_type::add_float, fog_m, exp_break));
        }
        if (zone && p.zone_leeward_strength > 1.0e-4f) {
            fog_m = make_math_binary(
                g, node_type::multiply_float, fog_m,
                make_map_range(g, z_leeward, 0.0f, 1.0f, 1.0f, 0.15f, true, "LINEAR"));
        }
        if (zone && p.zone_grip_strength > 1.0e-4f) {
            fog_m = make_math_binary(
                g, node_type::multiply_float, fog_m,
                make_map_range(g, z_grip, 0.0f, 1.0f, 1.0f, 0.10f, true, "LINEAR"));
        }
        // Weathered coastal matte glaze patina: slightly desaturated, NEVER bleached creamy white!
        const float y_base = 0.2126f * p.base_color.x + 0.7152f * p.base_color.y + 0.0722f * p.base_color.z;
        const Vec3f fog_col = p.fog_color.value_or(Vec3f{
            p.base_color.x * 0.62f + y_base * 0.34f,
            p.base_color.y * 0.62f + y_base * 0.32f,
            p.base_color.z * 0.55f + y_base * 0.24f});
        col = make_mix_color_const_b(g, make_math_scale(g, fog_m, 0.38f), col, fog_col);
        coat_weight = make_math_binary(
            g, node_type::multiply_float, coat_weight,
            make_map_range(g, fog_m, 0.0f, 1.0f, 1.0f, 0.32f));
        coat_rough = make_clamp_range(
            g, make_math_binary(g, node_type::add_float, coat_rough, make_math_scale(g, fog_m, 0.16f)),
            0.02f, 0.94f);
        body_rough = make_clamp_range(
            g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, fog_m, 0.14f)),
            0.04f, 0.96f);
    }

    // 7b. 06C Sheltered leeward intact deeper-gloss old glaze
    if (zone && p.zone_leeward_strength > 1.0e-4f) {
        const Vec3f lee_col{
            p.base_color.x * 0.90f,
            p.base_color.y * 0.84f,
            p.base_color.z * 0.70f};
        col = make_mix_color_const_b(g, make_math_scale(g, z_leeward, 0.26f), col, lee_col);
        coat_weight = make_mix_float_const_b(
            g, make_math_scale(g, z_leeward, 0.65f), coat_weight,
            std::min(p.coat_weight + 0.18f, 0.84f));
        coat_rough = make_mix_float_const_b(
            g, make_math_scale(g, z_leeward, 0.60f), coat_rough,
            std::max(p.coat_roughness * 0.72f, 0.115f));
    }

    // 7c. 06C Narrow hand-grip burnished polish patch (pure gloss & smoothness contrast, zero dark tape stripe!)
    if (zone && p.zone_grip_strength > 1.0e-4f) {
        const Vec3f grip_col{
            std::min(p.base_color.x * 1.04f, 1.0f),
            std::min(p.base_color.y * 1.01f, 1.0f),
            p.base_color.z * 0.90f};
        col = make_mix_color_const_b(g, make_math_scale(g, z_grip, 0.16f), col, grip_col);
        coat_weight = make_mix_float_const_b(
            g, make_math_scale(g, z_grip, 0.85f), coat_weight,
            std::clamp(p.zone_grip_coat_weight, 0.40f, 0.96f));
        coat_rough = make_mix_float_const_b(
            g, make_math_scale(g, z_grip, 0.88f), coat_rough,
            std::clamp(p.zone_grip_coat_rough, 0.05f, 0.24f));
        body_rough = make_mix_float_const_b(
            g, make_math_scale(g, z_grip, 0.65f), body_rough,
            std::max(p.roughness * 0.72f, 0.22f));
    }

    // 7d. 06C Concave groove warm Beer-Lambert under-glaze amber pooling (NOT a black line!)
    if (zone && p.zone_groove_strength > 1.0e-4f) {
        const auto er = make_exp_neg(g, z_groove, p.zone_groove_tau_rgb.x, "Grv06ExpR");
        const auto eg = make_exp_neg(g, z_groove, p.zone_groove_tau_rgb.y, "Grv06ExpG");
        const auto eb = make_exp_neg(g, z_groove, p.zone_groove_tau_rgb.z, "Grv06ExpB");
        const auto att = g.add_node(node_type::combine_color, "Grv06Atten");
        const auto mul_c = g.add_node(node_type::multiply_color, "Grv06Mul");
        check(g.connect(er, att, "R") && g.connect(eg, att, "G") && g.connect(eb, att, "B") &&
                  g.connect(col, mul_c, "A") && g.connect({att, "Color"}, mul_c, "B") &&
                  g.set_input(mul_c, "Factor", SocketValue::floating(1.0f)),
              "groove_pool_06");
        col = {mul_c, "Color"};
        // Viscous pooled glaze in trough stays warm & slightly richer in coat
        coat_weight = make_mix_float_const_b(
            g, make_math_scale(g, z_groove, 0.45f), coat_weight,
            std::min(p.coat_weight + 0.14f, 0.85f));
        coat_rough = make_mix_float_const_b(
            g, make_math_scale(g, z_groove, 0.40f), coat_rough,
            std::max(p.coat_roughness * 0.80f, 0.12f));
    }

    // 7e. Experiment 07 non-overlapping craft history overlays (04C cracks, 04D fracture walls,
    //     05 rain runoff / grip rub-through / localized root-groove silt). Applied ONCE on yellow glaze!
    if (is_hat_07 && craft && obj_y_ref) {
        std::optional<OutputRef> crown_uv;
        std::optional<OutputRef> crown_y_gate;
        auto ensure_crown_uv_07 = [&]() {
            if (!crown_uv) {
                crown_uv = build_crown_map_uv_07(g, obj_p, *craft);
                crown_y_gate = make_map_range(
                    g, *obj_y_ref, craft->crown_map_y_min, craft->crown_map_y_min + 0.025f, 0.0f, 1.0f);
            }
        };

        // 04C: Structured 114 old + 20 post-impact extension cracks (ZERO legacy Voronoi crazing!)
        if (craft->crack_map_image_id != 0u) {
            ensure_crown_uv_07();
            const auto cm = sample_data_rgba_07(g, *crown_uv, craft->crack_map_image_id, "Hat07CrackMap");
            const auto cm_mask = make_math_binary(g, node_type::multiply_float, cm.exposure, *crown_y_gate);
            const auto cm_height = make_math_binary(g, node_type::multiply_float, cm.grip, *crown_y_gate);
            const auto depth_mod = make_math_add_const(g, make_math_scale(g, cm.leeward, 0.55f), 0.45f);
            const auto base_crack_w = make_math_scale(
                g, make_math_binary(g, node_type::multiply_float, cm_mask, depth_mod),
                std::clamp(craft->crack_map_darken, 0.0f, 0.75f));
            col = make_mix_color_const_b(g, base_crack_w, col, {0.115f, 0.056f, 0.010f});
            if (craft->fracture_crack_deposit > 1.0e-4f) {
                const auto old_gate = make_map_range(g, cm.groove, 0.30f, 0.65f, 0.0f, 1.0f);
                const auto dep_w = make_math_scale(
                    g, make_math_binary(g, node_type::multiply_float, cm_mask, old_gate),
                    std::clamp(craft->fracture_crack_deposit, 0.0f, 0.85f));
                col = make_mix_color_const_b(g, dep_w, col, {0.048f, 0.026f, 0.008f});
                body_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, dep_w, 0.32f)),
                    0.04f, 0.96f);
            }
            if (craft->crack_map_bump_strength > 1.0e-4f) {
                h_body = make_math_binary(
                    g, node_type::subtract_float, h_body,
                    make_math_scale(g, cm_height, craft->crack_map_bump_strength));
            }
            if (craft->crack_map_coat_bump_strength > 1.0e-4f) {
                h_coat = make_math_binary(
                    g, node_type::subtract_float, h_coat,
                    make_math_scale(g, cm_height, craft->crack_map_coat_bump_strength));
            }
        }

        // 04D: Localized crown fracture sidewall roughness/coat/tint, foot crevice deposit & convex abrasion
        const bool has_04d =
            craft->fracture_attr_map_image_id != 0u &&
            (std::fabs(craft->fracture_sidewall_rough_delta) > 1.0e-4f ||
             std::fabs(craft->fracture_sidewall_coat_scale - 1.0f) > 1.0e-4f ||
             craft->fracture_sidewall_tint > 1.0e-4f ||
             craft->fracture_deposition > 1.0e-4f ||
             craft->fracture_abrasion > 1.0e-4f);
        if (has_04d) {
            ensure_crown_uv_07();
            const auto am = sample_data_rgba_07(g, *crown_uv, craft->fracture_attr_map_image_id, "Hat07FracAttr");
            const auto in_roi = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, am.leeward, 0.12f, 0.38f, 0.0f, 1.0f), *crown_y_gate);
            const auto is_frag = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, am.leeward, 0.78f, 0.92f, 0.0f, 1.0f), *crown_y_gate);
            const auto d2d_m = make_map_range(g, am.exposure, 0.0f, 1.0f, -0.012f, 0.012f, false, "LINEAR");
            const auto abs_d2d = make_abs_float_06(g, d2d_m);
            const auto near_wall = make_map_range(g, abs_d2d, 0.0028f, 0.0068f, 1.0f, 0.0f);
            const auto non_top = make_map_range(g, build_geom_normal_z_06(g), 0.74f, 0.94f, 1.0f, 0.0f);
            const auto sidewall_mask = make_math_binary(
                g, node_type::multiply_float, non_top, make_math_binary(g, node_type::multiply_float, in_roi, near_wall));
            const auto y_bis = make_map_range(g, am.groove, 0.0f, 1.0f, 0.390f, 0.425f, false, "LINEAR");
            const auto depth_ratio = make_map_range(
                g, make_math_binary(g, node_type::subtract_float, make_math_add_const(g, y_bis, 0.006f), *obj_y_ref),
                0.0f, 0.006f, 0.0f, 1.0f, true, "LINEAR");
            const auto foot_crevice = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, depth_ratio, 0.52f, 0.95f, 0.0f, 1.0f), sidewall_mask);
            const auto concave_m = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, am.grip, 0.20f, 0.47f, 1.0f, 0.0f), in_roi);
            const auto convex_m = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, am.grip, 0.53f, 0.80f, 0.0f, 1.0f), in_roi);
            const auto lip_band = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, abs_d2d, 0.0008f, 0.0042f, 1.0f, 0.0f),
                make_math_binary(g, node_type::multiply_float, make_map_range(g, depth_ratio, 0.0f, 0.38f, 1.0f, 0.0f), in_roi));

            coat_weight = make_math_binary(
                g, node_type::multiply_float, coat_weight,
                make_map_range(g, sidewall_mask, 0.0f, 1.0f, 1.0f, std::clamp(craft->fracture_sidewall_coat_scale, 0.0f, 1.0f), true, "LINEAR"));
            if (std::fabs(craft->fracture_sidewall_rough_delta) > 1.0e-4f) {
                body_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, body_rough,
                                        make_math_scale(g, sidewall_mask, craft->fracture_sidewall_rough_delta)),
                    0.04f, 0.96f);
            }
            if (craft->fracture_sidewall_tint > 1.0e-4f) {
                col = make_mix_color_const_b(
                    g, make_math_scale(g, sidewall_mask, std::clamp(craft->fracture_sidewall_tint, 0.0f, 0.65f)),
                    col, {0.52f, 0.36f, 0.13f});
            }
            if (craft->fracture_deposition > 1.0e-4f) {
                const auto trap_raw = make_clamp01(
                    g, make_math_binary(g, node_type::add_float, make_math_scale(g, foot_crevice, 0.92f),
                                        make_math_scale(g, make_math_binary(g, node_type::multiply_float, concave_m, near_wall), 0.85f)));
                const auto dep_m = make_math_scale(g, trap_raw, std::clamp(craft->fracture_deposition, 0.0f, 1.0f));
                col = make_mix_color_const_b(g, make_math_scale(g, dep_m, 0.68f), col, {0.11f, 0.075f, 0.036f});
                body_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, dep_m, 0.34f)),
                    0.04f, 0.96f);
                coat_weight = make_math_binary(
                    g, node_type::multiply_float, coat_weight, make_map_range(g, dep_m, 0.0f, 1.0f, 1.0f, 0.14f));
            }
            if (craft->fracture_abrasion > 1.0e-4f) {
                const auto wear_raw = make_clamp01(
                    g, make_math_binary(g, node_type::add_float,
                                        make_math_binary(g, node_type::multiply_float, convex_m, lip_band),
                                        make_math_scale(g, make_math_binary(g, node_type::multiply_float, is_frag, lip_band), 0.72f)));
                const auto wear_m = make_math_scale(g, wear_raw, std::clamp(craft->fracture_abrasion, 0.0f, 1.0f));
                col = make_mix_color_const_b(g, make_math_scale(g, wear_m, 0.42f), col, {0.48f, 0.36f, 0.20f});
                body_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, wear_m, 0.26f)),
                    0.04f, 0.96f);
                coat_weight = make_math_binary(
                    g, node_type::multiply_float, coat_weight, make_map_range(g, wear_m, 0.0f, 1.0f, 1.0f, 0.18f));
            }
        }

        // 05 Non-overlapping history: Rain runoff washed track + mineral tide-lines, grip rub-through, crevice silt
        if (hat_hist) {
            const auto fine_break = make_noise(g, obj_p, 38.0f, 4.0f, 0.62f, 0.18f);
            if (p.hat07_runoff_strength > 1.0e-4f) {
                const auto r_ctr = make_clamp01(g, make_math_scale(g, hat_hist->runoff_center, p.hat07_runoff_strength));
                const auto r_rim = make_clamp01(
                    g, make_math_scale(
                           g, make_math_binary(g, node_type::multiply_float, hat_hist->runoff_rim,
                                               make_map_range(g, fine_break, 0.22f, 0.78f, 0.45f, 1.15f)),
                           p.hat07_runoff_strength));
                // Washed stream center slightly cleans glaze sheen (kept authentic aged ceramic, NOT fresh wax!)
                coat_rough = make_mix_float_const_b(
                    g, make_math_scale(g, r_ctr, 0.55f), coat_rough, std::max(p.coat_roughness * 0.70f, 0.14f));
                coat_weight = make_mix_float_const_b(
                    g, make_math_scale(g, r_ctr, 0.50f), coat_weight, std::min(p.coat_weight + 0.18f, 0.72f));
                // Dark mineral tide-line borders & runoff silt fans (matte)
                const Vec3f rim_col = p.runoff_rim_color.value_or(Vec3f{0.105f, 0.065f, 0.026f});
                col = make_mix_color_const_b(g, make_math_scale(g, r_rim, 0.72f), col, rim_col);
                body_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, r_rim, 0.44f)),
                    0.04f, 0.96f);
                coat_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, coat_rough, make_math_scale(g, r_rim, 0.32f)),
                    0.02f, 0.94f);
                coat_weight = make_math_binary(
                    g, node_type::multiply_float, coat_weight, make_map_range(g, r_rim, 0.0f, 1.0f, 1.0f, 0.10f));
            }
            if (p.hat07_rub_strength > 1.0e-4f) {
                const auto g_rub = make_clamp01(
                    g, make_math_scale(
                           g, make_math_binary(g, node_type::multiply_float, hat_hist->grip_rub,
                                               make_map_range(g, fine_break, 0.25f, 0.78f, 0.55f, 1.15f)),
                           p.hat07_rub_strength));
                const Vec3f rub_col = p.rub_color.value_or(Vec3f{0.50f, 0.36f, 0.17f});
                col = make_mix_color_const_b(g, make_math_scale(g, g_rub, 0.62f), col, rub_col);
                body_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, g_rub, 0.42f)),
                    0.04f, 0.96f);
                coat_weight = make_math_binary(
                    g, node_type::multiply_float, coat_weight, make_map_range(g, g_rub, 0.0f, 1.0f, 1.0f, 0.16f));
            }
            if (p.hat07_deposit_strength > 1.0e-4f) {
                auto dep_w = hat_hist->crevice_deposit;
                if (p.zone_grip_strength > 1.0e-4f) {
                    dep_w = make_math_binary(
                        g, node_type::multiply_float, dep_w,
                        make_map_range(g, z_grip, 0.0f, 1.0f, 1.0f, 0.12f));
                }
                if (p.hat07_runoff_strength > 1.0e-4f) {
                    dep_w = make_math_binary(
                        g, node_type::multiply_float, dep_w,
                        make_map_range(g, make_math_scale(g, hat_hist->runoff_center, p.hat07_runoff_strength),
                                       0.0f, 1.0f, 1.0f, 0.22f));
                }
                const auto dep_m = make_clamp01(
                    g, make_math_scale(
                           g, make_math_binary(g, node_type::multiply_float, dep_w,
                                               make_map_range(g, fine_break, 0.22f, 0.78f, 0.50f, 1.15f)),
                           p.hat07_deposit_strength));
                // Warm coastal grey-brown matte ash/silt (distinct from glassy groove_depth amber pooling!)
                const Vec3f dep_col = p.deposit_color.value_or(Vec3f{0.165f, 0.125f, 0.072f});
                col = make_mix_color_const_b(g, make_math_scale(g, dep_m, 0.78f), col, dep_col);
                body_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, dep_m, 0.52f)),
                    0.04f, 0.96f);
                coat_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, coat_rough, make_math_scale(g, dep_m, 0.38f)),
                    0.02f, 0.94f);
                coat_weight = make_math_binary(
                    g, node_type::multiply_float, coat_weight, make_map_range(g, dep_m, 0.0f, 1.0f, 1.0f, 0.05f));
            }
            if (p.ink_strength > 1.0e-4f) {
                const auto ink_w = make_clamp01(
                    g, make_math_scale(g, hat_hist->ink_paint, std::clamp(p.ink_strength, 0.0f, 1.0f)));
                col = make_mix_color_const_b(g, ink_w, col, p.ink_color);
                body_rough = make_mix_float_const_b(g, ink_w, body_rough, std::clamp(p.ink_roughness, 0.04f, 0.96f));
                coat_weight = make_math_binary(
                    g, node_type::multiply_float, coat_weight,
                    make_map_range(g, ink_w, 0.0f, 1.0f, 1.0f, std::clamp(p.ink_coat_scale, 0.0f, 1.0f), true, "LINEAR"));
            }
        }
    }

    // 8. Fold analytical Toksvig sub-pixel bump variance into effective roughness
    const auto cr2 = make_math_binary(g, node_type::multiply_float, coat_rough, coat_rough);
    coat_rough = make_clamp_range(
        g, make_sqrt(g, make_math_binary(g, node_type::add_float, cr2, toksvig_coat_var), "ToksvigCR"),
        0.02f, 0.94f);
    const auto br2 = make_math_binary(g, node_type::multiply_float, body_rough, body_rough);
    body_rough = make_clamp_range(
        g, make_sqrt(g, make_math_binary(g, node_type::add_float, br2, toksvig_body_var), "ToksvigBR"),
        0.04f, 0.96f);
    coat_weight = make_clamp01(g, coat_weight);

    OutputRef body_n = make_const_float(g, 0.0f);
    OutputRef coat_n = make_const_float(g, 0.0f);
    if (need_normals) {
        body_n = make_bump(
            g, h_body, std::clamp(p.macro_body_bump_strength, 0.02f, 0.45f),
            std::max(p.macro_bump_distance, 0.0008f));
        coat_n = make_bump(
            g, h_coat, std::clamp(p.macro_coat_bump_strength, 0.02f, 0.35f),
            std::max(p.macro_bump_distance * 0.85f, 0.0008f));
    }

    return {
        .base_color = col,
        .body_rough = body_rough,
        .coat_rough = coat_rough,
        .coat_weight = coat_weight,
        .body_normal = body_n,
        .coat_normal = coat_n};
}

// --- Spike 2C: Runtime Material Uniform Buffer helpers (32x1 RGBA16-UNORM -> FLOAT4) ---

[[nodiscard]] OutputRef make_noise_dyn(
    ShaderGraph &g, OutputRef pos_vec, OutputRef scale_ref, float detail,
    float roughness, float distortion = 0.0f) {
    const auto n = g.add_node(node_type::noise_texture, "Noise3DDyn");
    check(g.set_property(n, "Dimensions", SocketValue::unsigned_integer(3u)) &&
              g.set_property(n, "Normalize", SocketValue::boolean(true)) &&
              g.set_property(n, "NoiseType", SocketValue::string("FBM")) &&
              g.connect(pos_vec, n, "Vector") &&
              g.connect(scale_ref, n, "Scale") &&
              g.set_input(n, "Detail", SocketValue::floating(detail)) &&
              g.set_input(n, "Roughness", SocketValue::floating(roughness)) &&
              g.set_input(n, "Distortion", SocketValue::floating(distortion)),
          "noise_texture_dyn");
    return {n, "Factor"};
}

[[nodiscard]] OutputRef make_voronoi_dyn(
    ShaderGraph &g, OutputRef pos_vec, OutputRef scale_ref, const char *feature,
    float randomness = 1.0f) {
    const auto n = g.add_node(node_type::voronoi_texture, "Voronoi3DDyn");
    check(g.set_property(n, "Dimensions", SocketValue::unsigned_integer(3u)) &&
              g.set_property(n, "Feature", SocketValue::string(feature)) &&
              g.set_property(n, "DistanceMetric", SocketValue::string("EUCLIDEAN")) &&
              g.connect(pos_vec, n, "Vector") &&
              g.connect(scale_ref, n, "Scale") &&
              g.set_input(n, "Randomness", SocketValue::floating(randomness)),
          "voronoi_texture_dyn");
    return {n, "Distance"};
}

[[nodiscard]] OutputRef make_exp_neg_dyn(
    ShaderGraph &g, OutputRef w, OutputRef tau_ref, const char *label) {
    const auto neg = make_math_binary(
        g, node_type::multiply_float, w, make_math_scale(g, tau_ref, -1.0f));
    const auto n = g.add_node(node_type::math, label);
    check(g.set_property(n, "Operation", SocketValue::string("EXPONENT")) &&
              g.set_property(n, "Clamp", SocketValue::boolean(false)) &&
              g.connect(neg, n, "A"),
          label);
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_bump_dyn(
    ShaderGraph &g, OutputRef height, OutputRef strength_ref, OutputRef distance_ref) {
    const auto n = g.add_node(node_type::bump, "Bump06Dyn");
    check(g.connect(height, n, "Height") &&
              g.connect(strength_ref, n, "Strength") &&
              g.connect(distance_ref, n, "Distance") &&
              g.set_input(n, "FilterWidth", SocketValue::floating(0.1f)),
          "bump06_dyn");
    return {n, "Normal"};
}

[[nodiscard]] OutputRef make_footprint_keep_dyn(
    ShaderGraph &g, OutputRef w_px, OutputRef inv_l_ref) {
    const auto r = make_math_binary(g, node_type::multiply_float, w_px, inv_l_ref);
    const auto r2 = make_math_binary(g, node_type::multiply_float, r, r);
    const auto denom = make_math_add_const(g, r2, 1.0f);
    return make_divide(g, make_const_float(g, 1.0f), denom, "FootprintKeepDyn");
}

[[nodiscard]] OutputRef build_hat_meridian_disk_uv_07_dyn(
    ShaderGraph &g, OutputRef sep_x, OutputRef sep_y, OutputRef sep_z, OutputRef half_inv_rm) {
    const auto r2 = make_math_binary(
        g, node_type::add_float,
        make_math_binary(g, node_type::multiply_float, sep_x, sep_x),
        make_math_binary(g, node_type::multiply_float, sep_z, sep_z));
    const auto r = make_sqrt(g, r2, "Hat07DiskRDyn");
    const auto t_crown = make_map_range(g, sep_y, 0.355f, 0.405f, 0.0f, 1.0f, true, "SMOOTHSTEP");
    const auto r_floor = make_map_range(g, t_crown, 0.0f, 1.0f, 0.165f, 0.0f, true, "LINEAR");
    const auto add_r = make_math_binary(
        g, node_type::maximum_float,
        make_math_binary(g, node_type::subtract_float, r_floor, r),
        make_const_float(g, 0.0f));
    const auto add_y = make_map_range(g, sep_y, 0.375f, -0.225f, 0.0f, 0.600f, true, "LINEAR");
    const auto s_extra = make_math_binary(g, node_type::add_float, add_r, add_y);
    const auto r_safe = make_math_binary(g, node_type::maximum_float, r, make_const_float(g, 1.0e-4f));
    const auto scale = make_math_add_const(g, make_divide(g, s_extra, r_safe, "Hat07DiskRatioDyn"), 1.0f);
    const auto u_tex = make_math_add_const(
        g, make_math_binary(g, node_type::multiply_float,
                            make_math_binary(g, node_type::multiply_float, sep_x, scale), half_inv_rm),
        0.5f);
    const auto v_tex = make_math_add_const(
        g, make_math_binary(g, node_type::multiply_float,
                            make_math_binary(g, node_type::multiply_float, sep_z, scale), half_inv_rm),
        0.5f);
    const auto uv = g.add_node(node_type::combine_xyz, "Hat07MeridianUVDyn");
    check(g.connect(u_tex, uv, "X") && g.connect(v_tex, uv, "Y") &&
              g.set_input(uv, "Z", SocketValue::floating(0.0f)),
          "hat07_meridian_uv_dyn");
    return {uv, "Vector"};
}

[[nodiscard]] OutputRef build_crown_map_uv_07_dyn(
    ShaderGraph &g, OutputRef sep_x, OutputRef sep_z,
    OutputRef eu_x, OutputRef eu_z, OutputRef ev_x, OutputRef ev_z, OutputRef half_inv_ext) {
    const auto du = make_math_binary(
        g, node_type::add_float,
        make_math_binary(g, node_type::multiply_float, sep_x, eu_x),
        make_math_binary(g, node_type::multiply_float, sep_z, eu_z));
    const auto dv = make_math_binary(
        g, node_type::add_float,
        make_math_binary(g, node_type::multiply_float, sep_x, ev_x),
        make_math_binary(g, node_type::multiply_float, sep_z, ev_z));
    const auto u_tex = make_math_add_const(
        g, make_math_binary(g, node_type::multiply_float, du, half_inv_ext), 0.5f);
    const auto v_tex = make_math_add_const(
        g, make_math_binary(g, node_type::multiply_float, dv, half_inv_ext), 0.5f);
    const auto uv = g.add_node(node_type::combine_xyz, "CrownMapUV07Dyn");
    check(g.connect(u_tex, uv, "X") && g.connect(v_tex, uv, "Y") &&
              g.set_input(uv, "Z", SocketValue::floating(0.0f)),
          "crown_map_uv_07_dyn");
    return {uv, "Vector"};
}

[[nodiscard]] AgedGlaze06Eval eval_aged_glaze_06_fields_uniform(
    ShaderGraph &g, const AgedGlaze06Params &p, const CeramicMaterialParams *craft, bool need_normals) {
    const std::uint64_t uid = p.uniform_image_id;
    const auto obj_attr = g.add_node(node_type::attribute, "HFObjectP06U");
    check(g.set_property(obj_attr, "Attribute", SocketValue::string("hf:object_p")), "obj_p_06_u");
    const OutputRef obj_p{obj_attr, "Vector"};

    // Pixel footprint w_px = ViewDistance * u_pixel_rad (always connected -> zero topology change on res/FOV!)
    const auto t9 = sample_uniform_texel(g, uid, 9u);
    const auto u_pixel_rad = decode_uniform_range(g, t9.a, 0.0f, 0.05f);
    const auto cam_d = g.add_node(node_type::camera_data, "CamData06U");
    const auto w_px = make_math_binary(g, node_type::multiply_float, {cam_d, "View Distance"}, u_pixel_rad);

    const auto sep_p = g.add_node(node_type::separate_xyz, "ObjPXYZ06U");
    check(g.connect({obj_attr, "Color"}, sep_p, "Vector"), "sep_xyz_06_u");
    const OutputRef sep_x{sep_p, "X"};
    const OutputRef sep_y{sep_p, "Y"};
    const OutputRef sep_z{sep_p, "Z"};

    // Spatial zone mask: explicit 07 full-hat meridian sampling OR 06 coupon XZ map
    const bool is_hat_07 = (p.archetype == "MAT_GOLDEN_GLAZE_07");
    std::optional<SampledZoneRgba> zone;
    std::optional<SampledHat07History> hat_hist;
    if (is_hat_07) {
        if (!craft || craft->weather_env_map_image_id == 0u || craft->weather_wear_map_image_id == 0u) {
            throw std::runtime_error{
                "MAT_GOLDEN_GLAZE_07 requires weather_env_map_path and weather_wear_map_path (never falls back to coupon)"};
        }
        const auto t24 = sample_uniform_texel(g, uid, 24u);
        const auto t25 = sample_uniform_texel(g, uid, 25u);
        const auto u_grv_ref_inv = decode_uniform_range(g, t24.a, 0.0f, 256.0f);
        const auto u_half_inv_rm = decode_uniform_range(g, t25.b, 0.0f, 8.0f);
        const bool is_mesh_uv = (craft->weather_uv_mode == "mesh_uv") ||
                                (craft->use_mesh_attrs && craft->weather_uv_mode == "revolve_parametric");
        const bool is_rev_uv = (craft->weather_uv_mode == "revolve_parametric") || is_mesh_uv;
        const auto w_uv = is_mesh_uv
            ? build_mesh_uv_07(g)
            : (craft->weather_uv_mode == "revolve_parametric"
                   ? build_revolve_parametric_uv_07(g)
                   : build_hat_meridian_disk_uv_07_dyn(g, sep_x, sep_y, sep_z, u_half_inv_rm));
        const char *tex_ext = is_rev_uv ? "REPEAT" : "CLIP";
        const auto env = sample_data_rgba_07(g, w_uv, craft->weather_env_map_image_id, "Hat07WeatherEnvU", tex_ext);
        const auto wear = sample_data_rgba_07(g, w_uv, craft->weather_wear_map_image_id, "Hat07WeatherWearU", tex_ext);
        const auto gd_attr = g.add_node(node_type::attribute, "Hat07GrooveDepthU");
        check(g.set_property(
                  gd_attr, "Attribute",
                  SocketValue::string(craft->use_mesh_attrs ? "hf_mesh_groove" : "hf:groove_depth")),
              "hat07_gd_u");
        const auto grv_norm = make_clamp01(
            g, make_math_binary(g, node_type::multiply_float, {gd_attr, "Fac"}, u_grv_ref_inv));
        const auto lee_raw = make_clamp01(
            g, make_math_binary(g, node_type::subtract_float,
                                make_const_float(g, 1.0f), make_math_scale(g, env.exposure, 1.4f)));
        zone = SampledZoneRgba{
            .exposure = make_clamp01(g, env.exposure),
            .grip = make_clamp01(g, wear.exposure),
            .groove = grv_norm,
            .leeward = lee_raw};
        hat_hist = SampledHat07History{
            .runoff_center = make_clamp01(g, env.grip),
            .runoff_rim = make_clamp01(g, env.groove),
            .grip_rub = make_clamp01(g, wear.grip),
            .crevice_deposit = make_clamp01(g, wear.groove),
            .ink_paint = make_clamp01(g, env.leeward)};
    } else if (p.zone_map_image_id != 0u) {
        const auto t26 = sample_uniform_texel(g, uid, 26u);
        const auto u0 = decode_uniform_range(g, t26.r, -1.0f, 1.0f);
        const auto u_inv = decode_uniform_range(g, t26.g, 0.0f, 16.0f);
        const auto v0 = decode_uniform_range(g, t26.b, -1.0f, 1.0f);
        const auto v_inv = decode_uniform_range(g, t26.a, 0.0f, 16.0f);
        const auto u_tex = make_clamp01(
            g, make_math_binary(g, node_type::multiply_float,
                                make_math_binary(g, node_type::subtract_float, sep_x, u0), u_inv));
        const auto v_tex = make_clamp01(
            g, make_math_binary(g, node_type::multiply_float,
                                make_math_binary(g, node_type::subtract_float, sep_z, v0), v_inv));
        const auto uv = g.add_node(node_type::combine_xyz, "ZoneUV06U");
        check(g.connect(u_tex, uv, "X") && g.connect(v_tex, uv, "Y") &&
                  g.set_input(uv, "Z", SocketValue::floating(0.0f)),
              "zone_uv_06_u");
        zone = sample_zone_map_06(g, {uv, "Vector"}, p.zone_map_image_id);
    }

    // 1. Macro flow + symmetric kiln depth mottling (branch-free)
    const auto flow_map = g.add_node(node_type::mapping, "GlazeFlowMap06U");
    check(g.connect(obj_p, flow_map, "Vector") &&
              g.set_input(flow_map, "Scale", SocketValue::vector({1.35f, 0.72f, 1.35f})),
          "flow_map_06_u");
    const auto macro_n = make_noise(g, {flow_map, "Vector"}, 7.5f, 4.0f, 0.56f, 0.24f);
    const auto melt_mod = make_noise(g, obj_p, 22.0f, 3.0f, 0.55f, 0.22f);

    const auto t0 = sample_uniform_texel(g, uid, 0u);
    const auto t1 = sample_uniform_texel(g, uid, 1u);
    const auto t2 = sample_uniform_texel(g, uid, 2u);
    const auto t3 = sample_uniform_texel(g, uid, 3u);
    const auto t4 = sample_uniform_texel(g, uid, 4u);
    const auto t7 = sample_uniform_texel(g, uid, 7u);
    const auto t8 = sample_uniform_texel(g, uid, 8u);

    auto col = t0.color;
    {
        const auto deep_w = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, macro_n, 0.48f, 0.14f, 0.0f, 1.0f), t7.a);
        const auto warm_w = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, macro_n, 0.52f, 0.86f, 0.0f, 1.0f), t8.a);
        col = make_dyn_mix_color(g, deep_w, col, t1.color);
        col = make_dyn_mix_color(g, warm_w, col, t2.color);
    }

    // 2. Unclamped base roughness & coat weight
    const auto fine_var = make_noise(g, obj_p, 38.0f, 4.0f, 0.58f);
    auto body_rough = make_dyn_lerp_float(g, make_clamp01(g, fine_var), t0.a, t1.a);
    auto coat_rough = make_dyn_lerp_float(g, make_clamp01(g, macro_n), t2.a, t3.a);
    auto coat_weight = t4.a;

    // Macro pottery wobble & wheel rings
    const auto ring_map = g.add_node(node_type::mapping, "WheelRingMap06U");
    check(g.connect(obj_p, ring_map, "Vector") &&
              g.set_input(ring_map, "Scale", SocketValue::vector({1.0f, 8.0f, 1.0f})),
          "ring_map_06_u");
    const auto wheel_rings = make_noise(g, {ring_map, "Vector"}, 11.0f, 3.0f, 0.45f);
    const auto clay_wobble = make_noise(g, obj_p, 13.0f, 3.0f, 0.46f);

    auto h_body = make_math_binary(
        g, node_type::add_float,
        make_math_scale(g, clay_wobble, 0.52f),
        make_math_binary(g, node_type::add_float,
                         make_math_scale(g, wheel_rings, 0.24f),
                         make_math_scale(g, fine_var, 0.16f)));
    auto h_coat = make_math_binary(
        g, node_type::add_float,
        make_math_scale(g, clay_wobble, 0.72f),
        make_math_scale(g, wheel_rings, 0.18f));

    // Pre-compute 06C / 07 zone effective fields (branch-free)
    const auto t17 = sample_uniform_texel(g, uid, 17u);
    const auto t18 = sample_uniform_texel(g, uid, 18u);
    const auto t21 = sample_uniform_texel(g, uid, 21u);
    const auto u_z_exp_str = decode_uniform_range(g, t17.a, 0.0f, 2.0f);
    const auto u_z_grip_str = decode_uniform_range(g, t18.r, 0.0f, 2.0f);
    const auto u_z_grv_str = decode_uniform_range(g, t18.g, 0.0f, 2.0f);
    const auto u_z_lee_str = decode_uniform_range(g, t18.b, 0.0f, 2.0f);
    const auto u_hat07_runoff = decode_uniform_range(g, t21.g, 0.0f, 2.0f);

    OutputRef z_exp = make_const_float(g, 0.0f);
    OutputRef z_grip = make_const_float(g, 0.0f);
    OutputRef z_groove = make_const_float(g, 0.0f);
    OutputRef z_leeward = make_const_float(g, 0.0f);
    if (zone) {
        z_grip = make_clamp01(g, make_math_binary(g, node_type::multiply_float, zone->grip, u_z_grip_str));
        OutputRef grv_raw = zone->groove;
        if (!is_hat_07) {
            const auto t27 = sample_uniform_texel(g, uid, 27u);
            const auto u_grv_ymax = decode_uniform_range(g, t27.r, -1.0f, 1.0f);
            const auto dy_grv = make_math_binary(g, node_type::subtract_float, sep_y, u_grv_ymax);
            const auto grv_y_gate = make_map_range(g, dy_grv, -0.012f, 0.0f, 1.0f, 0.0f);
            grv_raw = make_math_binary(g, node_type::multiply_float, grv_raw, grv_y_gate);
        }
        z_groove = make_clamp01(g, make_math_binary(g, node_type::multiply_float, grv_raw, u_z_grv_str));
        z_leeward = make_clamp01(g, make_math_binary(g, node_type::multiply_float, zone->leeward, u_z_lee_str));
        const auto grip_suppress = make_map_range(g, z_grip, 0.0f, 1.0f, 1.0f, 0.12f, true, "LINEAR");
        OutputRef exp_base = make_math_binary(g, node_type::multiply_float, zone->exposure, grip_suppress);
        if (hat_hist) {
            const auto r_clamped = make_clamp01(
                g, make_math_binary(g, node_type::multiply_float, hat_hist->runoff_center, u_hat07_runoff));
            const auto wash_keep = make_map_range(g, r_clamped, 0.0f, 1.0f, 1.0f, 0.22f);
            exp_base = make_math_binary(g, node_type::multiply_float, exp_base, wash_keep);
        }
        z_exp = make_clamp01(g, make_math_binary(g, node_type::multiply_float, exp_base, u_z_exp_str));
    }

    OutputRef toksvig_coat_var = make_const_float(g, 0.0f);
    OutputRef toksvig_body_var = make_const_float(g, 0.0f);

    // 3. Under-glaze iron specks (branch-free)
    const auto t11 = sample_uniform_texel(g, uid, 11u);
    const auto t12 = sample_uniform_texel(g, uid, 12u);
    const auto u_iron_scale = decode_uniform_range(g, t11.b, 0.0f, 1024.0f);
    const auto u_iron_str = decode_uniform_range(g, t11.a, 0.0f, 2.0f);
    const auto u_inv_l_iron = decode_uniform_range(g, t12.r, 0.0f, 4096.0f);
    const auto iron_v_shared = make_voronoi_dyn(g, obj_p, u_iron_scale, "F1", 0.96f);
    {
        const auto keep_iron = make_footprint_keep_dyn(g, w_px, u_inv_l_iron);
        const auto iron_gate = make_map_range(
            g, make_noise(g, obj_p, 65.0f, 3.0f, 0.60f), 0.34f, 0.72f, 0.18f, 1.0f);
        const auto iron_dot = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, iron_v_shared, 0.0f, 0.165f, 1.0f, 0.0f),
            iron_gate);
        const auto iron_filt = make_mix_float(g, keep_iron, make_const_float(g, 0.018f), iron_dot);
        const auto iron_w = make_clamp01(g, make_math_binary(g, node_type::multiply_float, iron_filt, u_iron_str));
        col = make_dyn_mix_color(g, iron_w, col, t4.color);
    }

    // 4. Firing bubbles & pinholes (branch-free)
    {
        const auto t5 = sample_uniform_texel(g, uid, 5u);
        const auto t13 = sample_uniform_texel(g, uid, 13u);
        const auto u_pin_scale = decode_uniform_range(g, t12.g, 0.0f, 1024.0f);
        const auto u_pin_str = decode_uniform_range(g, t12.b, 0.0f, 2.0f);
        const auto u_pin_bump = decode_uniform_range(g, t12.a, 0.0f, 4.0f);
        const auto u_inv_l_pin = decode_uniform_range(g, t13.r, 0.0f, 4096.0f);
        const auto keep_pin = make_footprint_keep_dyn(g, w_px, u_inv_l_pin);
        const auto pin_v = make_voronoi_dyn(g, obj_p, u_pin_scale, "F1", 0.97f);
        const auto pin_sparse = make_map_range(
            g, make_noise(g, obj_p, 42.0f, 3.0f, 0.58f), 0.54f, 0.70f, 0.0f, 1.0f);
        auto pin_raw = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, pin_v, 0.0f, 0.12f, 1.0f, 0.0f),
            pin_sparse);
        const auto iron_burst = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, iron_v_shared, 0.0f, 0.052f, 1.0f, 0.0f),
            make_map_range(g, melt_mod, 0.56f, 0.78f, 0.0f, 0.85f));
        pin_raw = make_math_binary(g, node_type::maximum_float, pin_raw, iron_burst);

        const auto pin_col_m = make_clamp01(
            g, make_math_binary(
                   g, node_type::multiply_float,
                   make_mix_float(g, keep_pin, make_const_float(g, 0.006f), pin_raw), u_pin_str));
        col = make_dyn_mix_color(g, make_math_scale(g, pin_col_m, 0.85f), col, t5.color);

        const auto pin_vis = make_math_binary(
            g, node_type::multiply_float,
            make_math_binary(g, node_type::multiply_float, pin_raw, keep_pin), u_pin_str);
        coat_weight = make_math_binary(
            g, node_type::multiply_float, coat_weight,
            make_map_range(g, pin_col_m, 0.0f, 1.0f, 1.0f, 0.15f));
        const auto pin_dh = make_math_binary(g, node_type::multiply_float, pin_vis, u_pin_bump);
        h_coat = make_math_binary(g, node_type::subtract_float, h_coat, pin_dh);
        h_body = make_math_binary(g, node_type::subtract_float, h_body, make_math_scale(g, pin_dh, 1.15f));
        const auto keep2 = make_math_binary(g, node_type::multiply_float, keep_pin, keep_pin);
        const auto lost = make_math_binary(g, node_type::subtract_float, make_const_float(g, 1.0f), keep2);
        toksvig_coat_var = make_math_binary(
            g, node_type::add_float, toksvig_coat_var,
            make_math_binary(g, node_type::multiply_float, lost, t13.g));
    }

    // 5. Glaze orange-peel undulation (branch-free)
    {
        const auto t13 = sample_uniform_texel(g, uid, 13u);
        const auto t14 = sample_uniform_texel(g, uid, 14u);
        const auto t15 = sample_uniform_texel(g, uid, 15u);
        const auto u_peel_scale = decode_uniform_range(g, t13.b, 0.0f, 1024.0f);
        const auto u_peel_fine_scale = decode_uniform_range(g, t13.a, 0.0f, 2048.0f);
        const auto u_inv_l_peel = decode_uniform_range(g, t14.r, 0.0f, 4096.0f);
        const auto u_peel_coat_bump = decode_uniform_range(g, t14.g, 0.0f, 4.0f);
        const auto u_peel_body_bump = decode_uniform_range(g, t14.b, 0.0f, 4.0f);
        const auto keep_peel = make_footprint_keep_dyn(g, w_px, u_inv_l_peel);
        const auto peel_coarse = make_noise_dyn(g, obj_p, u_peel_scale, 2.2f, 0.46f, 0.18f);
        const auto peel_fine = make_noise_dyn(g, obj_p, u_peel_fine_scale, 2.0f, 0.42f, 0.10f);
        const auto peel_h_raw = make_math_binary(
            g, node_type::add_float,
            make_math_scale(g, peel_coarse, 0.68f),
            make_math_scale(g, peel_fine, 0.32f));
        auto peel_mod = make_map_range(g, melt_mod, 0.18f, 0.85f, 0.58f, 1.25f);
        if (zone) {
            const auto grip_smooth = make_map_range(g, z_grip, 0.0f, 1.0f, 1.0f, 0.42f, true, "LINEAR");
            peel_mod = make_math_binary(g, node_type::multiply_float, peel_mod, grip_smooth);
        }
        const auto peel_amp = make_math_binary(g, node_type::multiply_float, peel_mod, keep_peel);
        const auto peel_h = make_math_binary(g, node_type::multiply_float, peel_h_raw, peel_amp);

        h_coat = make_math_binary(
            g, node_type::add_float, h_coat,
            make_math_binary(g, node_type::multiply_float, peel_h, u_peel_coat_bump));
        h_body = make_math_binary(
            g, node_type::add_float, h_body,
            make_math_binary(g, node_type::multiply_float, peel_h, u_peel_body_bump));
        const auto keep2 = make_math_binary(g, node_type::multiply_float, keep_peel, keep_peel);
        const auto lost = make_math_binary(g, node_type::subtract_float, make_const_float(g, 1.0f), keep2);
        toksvig_coat_var = make_math_binary(
            g, node_type::add_float, toksvig_coat_var,
            make_math_binary(g, node_type::multiply_float, lost, t15.r));
        toksvig_body_var = make_math_binary(
            g, node_type::add_float, toksvig_body_var,
            make_math_binary(g, node_type::multiply_float, lost, t15.g));
        const auto r_delta = make_math_binary(
            g, node_type::multiply_float,
            make_math_binary(g, node_type::multiply_float,
                             make_map_range(g, peel_h_raw, 0.20f, 0.80f, -1.0f, 1.0f), keep_peel),
            t14.a);
        coat_rough = make_clamp_range(
            g, make_math_binary(g, node_type::add_float, coat_rough, r_delta), 0.02f, 0.94f);
    }

    // 6. Clustered weathering micro-pits (branch-free)
    {
        const auto t6 = sample_uniform_texel(g, uid, 6u);
        const auto t15 = sample_uniform_texel(g, uid, 15u);
        const auto t16 = sample_uniform_texel(g, uid, 16u);
        const auto u_pit_scale = decode_uniform_range(g, t15.b, 0.0f, 1024.0f);
        const auto u_pit_c_scale = decode_uniform_range(g, t15.a, 0.0f, 1024.0f);
        const auto u_inv_l_pit = decode_uniform_range(g, t16.r, 0.0f, 4096.0f);
        const auto u_pit_str = decode_uniform_range(g, t16.g, 0.0f, 2.0f);
        const auto u_pit_bump = decode_uniform_range(g, t16.b, 0.0f, 4.0f);
        const auto u_pit_rboost = decode_uniform_range(g, t16.a, 0.0f, 2.0f);

        const auto keep_pit = make_footprint_keep_dyn(g, w_px, u_inv_l_pit);
        const auto cluster_n = make_noise_dyn(g, obj_p, u_pit_c_scale, 3.0f, 0.55f, 0.20f);
        auto cluster_m = make_map_range(g, cluster_n, 0.46f, 0.72f, 0.0f, 1.0f);
        if (zone) {
            cluster_m = make_clamp01(
                g, make_math_binary(g, node_type::add_float, cluster_m, make_math_scale(g, z_exp, 0.58f)));
            cluster_m = make_math_binary(
                g, node_type::multiply_float, cluster_m,
                make_map_range(g, z_leeward, 0.0f, 1.0f, 1.0f, 0.28f, true, "LINEAR"));
            cluster_m = make_math_binary(
                g, node_type::multiply_float, cluster_m,
                make_map_range(g, z_grip, 0.0f, 1.0f, 1.0f, 0.22f, true, "LINEAR"));
        }
        const auto warp_n = make_noise(g, obj_p, 140.0f, 2.0f, 0.55f);
        const auto warp_v = g.add_node(node_type::combine_xyz, "PitWarpVU");
        const auto warp_sc = g.add_node(node_type::vector_math, "PitWarpScU");
        const auto pit_p = g.add_node(node_type::vector_math, "PitPosU");
        check(g.connect(warp_n, warp_v, "X") && g.connect(warp_n, warp_v, "Y") && g.connect(warp_n, warp_v, "Z") &&
                  g.set_property(warp_sc, "Operation", SocketValue::string("SCALE")) &&
                  g.connect({warp_v, "Vector"}, warp_sc, "A") &&
                  g.set_input(warp_sc, "Scale", SocketValue::floating(0.0022f)) &&
                  g.set_property(pit_p, "Operation", SocketValue::string("ADD")) &&
                  g.connect(obj_p, pit_p, "A") && g.connect({warp_sc, "Vector"}, pit_p, "B"),
              "pit_warp_06_u");
        const auto pit_v = make_voronoi_dyn(g, {pit_p, "Vector"}, u_pit_scale, "F1", 0.95f);
        const auto pit_raw = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, pit_v, 0.0f, 0.29f, 1.0f, 0.0f),
            cluster_m);
        const auto pit_mean = make_math_scale(g, cluster_m, 0.13f);
        const auto pit_filt = make_clamp01(
            g, make_math_binary(g, node_type::multiply_float,
                                make_mix_float(g, keep_pit, pit_mean, pit_raw), u_pit_str));
        const auto pit_vis = make_math_binary(
            g, node_type::multiply_float,
            make_math_binary(g, node_type::multiply_float, pit_raw, keep_pit), u_pit_str);

        col = make_dyn_mix_color(g, make_math_scale(g, pit_filt, 0.55f), col, t6.color);
        const auto pit_rb = make_math_binary(g, node_type::multiply_float, pit_filt, u_pit_rboost);
        coat_rough = make_clamp_range(g, make_math_binary(g, node_type::add_float, coat_rough, pit_rb), 0.02f, 0.94f);
        body_rough = make_clamp_range(
            g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, pit_rb, 0.85f)), 0.04f, 0.96f);
        coat_weight = make_math_binary(
            g, node_type::multiply_float, coat_weight,
            make_map_range(g, pit_filt, 0.0f, 1.0f, 1.0f, 0.42f));
        const auto pit_dh = make_math_binary(g, node_type::multiply_float, pit_vis, u_pit_bump);
        h_coat = make_math_binary(g, node_type::subtract_float, h_coat, pit_dh);
        h_body = make_math_binary(g, node_type::subtract_float, h_body, make_math_scale(g, pit_dh, 0.85f));
        const auto keep2 = make_math_binary(g, node_type::multiply_float, keep_pit, keep_pit);
        const auto lost = make_math_binary(g, node_type::subtract_float, make_const_float(g, 1.0f), keep2);
        toksvig_coat_var = make_math_binary(
            g, node_type::add_float, toksvig_coat_var,
            make_math_binary(g, node_type::multiply_float,
                             make_math_binary(g, node_type::multiply_float, lost, t17.r), cluster_m));
    }

    // 7. Patchy devitrification / fogging + zoned exposure/leeward/grip/groove (branch-free)
    {
        const auto u_fog_scale = decode_uniform_range(g, t17.g, 0.0f, 1024.0f);
        const auto fog_n = make_noise_dyn(g, obj_p, u_fog_scale, 3.8f, 0.58f, 0.25f);
        auto fog_m = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, fog_n, 0.42f, 0.78f, 0.0f, 1.0f), t17.b);
        if (zone) {
            const auto exp_break = make_math_binary(
                g, node_type::multiply_float, z_exp,
                make_map_range(g, fog_n, 0.22f, 0.78f, 0.52f, 1.15f));
            fog_m = make_clamp01(g, make_math_binary(g, node_type::add_float, fog_m, exp_break));
            fog_m = make_math_binary(
                g, node_type::multiply_float, fog_m,
                make_map_range(g, z_leeward, 0.0f, 1.0f, 1.0f, 0.15f, true, "LINEAR"));
            fog_m = make_math_binary(
                g, node_type::multiply_float, fog_m,
                make_map_range(g, z_grip, 0.0f, 1.0f, 1.0f, 0.10f, true, "LINEAR"));
        }
        col = make_dyn_mix_color(g, make_math_scale(g, fog_m, 0.38f), col, t7.color);
        coat_weight = make_math_binary(
            g, node_type::multiply_float, coat_weight,
            make_map_range(g, fog_m, 0.0f, 1.0f, 1.0f, 0.32f));
        coat_rough = make_clamp_range(
            g, make_math_binary(g, node_type::add_float, coat_rough, make_math_scale(g, fog_m, 0.16f)), 0.02f, 0.94f);
        body_rough = make_clamp_range(
            g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, fog_m, 0.14f)), 0.04f, 0.96f);
    }

    if (zone) {
        const auto t19 = sample_uniform_texel(g, uid, 19u);
        const auto t20 = sample_uniform_texel(g, uid, 20u);
        // 7b. Leeward
        col = make_dyn_mix_color(g, make_math_scale(g, z_leeward, 0.26f), col, t8.color);
        coat_weight = make_mix_float(g, make_math_scale(g, z_leeward, 0.65f), coat_weight, t19.g);
        coat_rough = make_mix_float(g, make_math_scale(g, z_leeward, 0.60f), coat_rough, t19.b);
        // 7c. Grip polish
        col = make_dyn_mix_color(g, make_math_scale(g, z_grip, 0.16f), col, t9.color);
        coat_weight = make_mix_float(g, make_math_scale(g, z_grip, 0.85f), coat_weight, t19.r);
        coat_rough = make_mix_float(g, make_math_scale(g, z_grip, 0.88f), coat_rough, t18.a);
        body_rough = make_mix_float(g, make_math_scale(g, z_grip, 0.65f), body_rough, t19.a);
        // 7d. Concave groove Beer-Lambert pooling
        const auto u_tau_r = decode_uniform_range(g, t20.r, 0.0f, 4.0f);
        const auto u_tau_g = decode_uniform_range(g, t20.g, 0.0f, 4.0f);
        const auto u_tau_b = decode_uniform_range(g, t20.b, 0.0f, 4.0f);
        const auto er = make_exp_neg_dyn(g, z_groove, u_tau_r, "Grv06ExpRU");
        const auto eg = make_exp_neg_dyn(g, z_groove, u_tau_g, "Grv06ExpGU");
        const auto eb = make_exp_neg_dyn(g, z_groove, u_tau_b, "Grv06ExpBU");
        const auto att = g.add_node(node_type::combine_color, "Grv06AttenU");
        const auto mul_c = g.add_node(node_type::multiply_color, "Grv06MulU");
        check(g.connect(er, att, "R") && g.connect(eg, att, "G") && g.connect(eb, att, "B") &&
                  g.connect(col, mul_c, "A") && g.connect({att, "Color"}, mul_c, "B") &&
                  g.set_input(mul_c, "Factor", SocketValue::floating(1.0f)),
              "groove_pool_06_u");
        col = {mul_c, "Color"};
        coat_weight = make_mix_float(g, make_math_scale(g, z_groove, 0.45f), coat_weight, t20.a);
        coat_rough = make_mix_float(g, make_math_scale(g, z_groove, 0.40f), coat_rough, t21.r);
    }

    // 7e. Experiment 07 craft history overlays (cracks, fracture walls, rain runoff / grip rub / silt)
    if (is_hat_07 && craft) {
        std::optional<OutputRef> crown_uv;
        std::optional<OutputRef> crown_y_gate;
        auto ensure_crown_uv_u = [&]() {
            if (!crown_uv) {
                const auto t25 = sample_uniform_texel(g, uid, 25u);
                const auto t28 = sample_uniform_texel(g, uid, 28u);
                const auto u_cy_min = decode_uniform_range(g, t25.r, -1.0f, 1.0f);
                const auto u_half_inv_ext = decode_uniform_range(g, t25.g, 0.0f, 16.0f);
                const auto eu_x = decode_uniform_range(g, t28.r, -1.0f, 1.0f);
                const auto eu_z = decode_uniform_range(g, t28.g, -1.0f, 1.0f);
                const auto ev_x = decode_uniform_range(g, t28.b, -1.0f, 1.0f);
                const auto ev_z = decode_uniform_range(g, t28.a, -1.0f, 1.0f);
                crown_uv = build_crown_map_uv_07_dyn(g, sep_x, sep_z, eu_x, eu_z, ev_x, ev_z, u_half_inv_ext);
                crown_y_gate = make_map_range(
                    g, make_math_binary(g, node_type::subtract_float, sep_y, u_cy_min),
                    0.0f, 0.025f, 0.0f, 1.0f);
            }
        };

        if (craft->crack_map_image_id != 0u) {
            ensure_crown_uv_u();
            const auto t22 = sample_uniform_texel(g, uid, 22u);
            const auto t23 = sample_uniform_texel(g, uid, 23u);
            const auto u_crack_bump = decode_uniform_range(g, t23.r, 0.0f, 2.0f);
            const auto u_crack_cbump = decode_uniform_range(g, t23.g, 0.0f, 2.0f);
            const auto cm = sample_data_rgba_07(g, *crown_uv, craft->crack_map_image_id, "Hat07CrackMapU");
            const auto cm_mask = make_math_binary(g, node_type::multiply_float, cm.exposure, *crown_y_gate);
            const auto cm_height = make_math_binary(g, node_type::multiply_float, cm.grip, *crown_y_gate);
            const auto depth_mod = make_math_add_const(g, make_math_scale(g, cm.leeward, 0.55f), 0.45f);
            const auto base_crack_w = make_math_binary(
                g, node_type::multiply_float,
                make_math_binary(g, node_type::multiply_float, cm_mask, depth_mod), t22.b);
            col = make_mix_color_const_b(g, base_crack_w, col, {0.115f, 0.056f, 0.010f});

            const auto old_gate = make_map_range(g, cm.groove, 0.30f, 0.65f, 0.0f, 1.0f);
            const auto dep_w = make_math_binary(
                g, node_type::multiply_float,
                make_math_binary(g, node_type::multiply_float, cm_mask, old_gate), t22.a);
            col = make_mix_color_const_b(g, dep_w, col, {0.048f, 0.026f, 0.008f});
            body_rough = make_clamp_range(
                g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, dep_w, 0.32f)), 0.04f, 0.96f);
            h_body = make_math_binary(
                g, node_type::subtract_float, h_body,
                make_math_binary(g, node_type::multiply_float, cm_height, u_crack_bump));
            h_coat = make_math_binary(
                g, node_type::subtract_float, h_coat,
                make_math_binary(g, node_type::multiply_float, cm_height, u_crack_cbump));
        }

        if (craft->fracture_attr_map_image_id != 0u) {
            ensure_crown_uv_u();
            const auto t23 = sample_uniform_texel(g, uid, 23u);
            const auto t24 = sample_uniform_texel(g, uid, 24u);
            const auto u_sw_rdelta = decode_uniform_range(g, t23.b, -1.0f, 1.0f);
            const auto u_sw_coat = t23.a;
            const auto u_sw_tint = t24.r;
            const auto u_f_dep = t24.g;
            const auto u_f_abr = t24.b;

            const auto am = sample_data_rgba_07(g, *crown_uv, craft->fracture_attr_map_image_id, "Hat07FracAttrU");
            const auto in_roi = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, am.leeward, 0.12f, 0.38f, 0.0f, 1.0f), *crown_y_gate);
            const auto is_frag = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, am.leeward, 0.78f, 0.92f, 0.0f, 1.0f), *crown_y_gate);
            const auto d2d_m = make_map_range(g, am.exposure, 0.0f, 1.0f, -0.012f, 0.012f, false, "LINEAR");
            const auto abs_d2d = make_abs_float_06(g, d2d_m);
            const auto near_wall = make_map_range(g, abs_d2d, 0.0028f, 0.0068f, 1.0f, 0.0f);
            const auto non_top = make_map_range(g, build_geom_normal_z_06(g), 0.74f, 0.94f, 1.0f, 0.0f);
            const auto sidewall_mask = make_math_binary(
                g, node_type::multiply_float, non_top,
                make_math_binary(g, node_type::multiply_float, in_roi, near_wall));
            const auto y_bis = make_map_range(g, am.groove, 0.0f, 1.0f, 0.390f, 0.425f, false, "LINEAR");
            const auto depth_ratio = make_map_range(
                g, make_math_binary(g, node_type::subtract_float, make_math_add_const(g, y_bis, 0.006f), sep_y),
                0.0f, 0.006f, 0.0f, 1.0f, true, "LINEAR");
            const auto foot_crevice = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, depth_ratio, 0.52f, 0.95f, 0.0f, 1.0f), sidewall_mask);
            const auto concave_m = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, am.grip, 0.20f, 0.47f, 1.0f, 0.0f), in_roi);
            const auto convex_m = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, am.grip, 0.53f, 0.80f, 0.0f, 1.0f), in_roi);
            const auto lip_band = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, abs_d2d, 0.0008f, 0.0042f, 1.0f, 0.0f),
                make_math_binary(g, node_type::multiply_float, make_map_range(g, depth_ratio, 0.0f, 0.38f, 1.0f, 0.0f), in_roi));

            coat_weight = make_math_binary(
                g, node_type::multiply_float, coat_weight,
                make_dyn_lerp_float(g, make_clamp01(g, sidewall_mask), make_const_float(g, 1.0f), u_sw_coat));
            body_rough = make_clamp_range(
                g, make_math_binary(g, node_type::add_float, body_rough,
                                    make_math_binary(g, node_type::multiply_float, sidewall_mask, u_sw_rdelta)),
                0.04f, 0.96f);
            col = make_mix_color_const_b(
                g, make_math_binary(g, node_type::multiply_float, sidewall_mask, u_sw_tint),
                col, {0.52f, 0.36f, 0.13f});
            const auto trap_raw = make_clamp01(
                g, make_math_binary(g, node_type::add_float, make_math_scale(g, foot_crevice, 0.92f),
                                    make_math_scale(g, make_math_binary(g, node_type::multiply_float, concave_m, near_wall), 0.85f)));
            const auto dep_m = make_math_binary(g, node_type::multiply_float, trap_raw, u_f_dep);
            col = make_mix_color_const_b(g, make_math_scale(g, dep_m, 0.68f), col, {0.11f, 0.075f, 0.036f});
            body_rough = make_clamp_range(
                g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, dep_m, 0.34f)), 0.04f, 0.96f);
            coat_weight = make_math_binary(
                g, node_type::multiply_float, coat_weight, make_map_range(g, dep_m, 0.0f, 1.0f, 1.0f, 0.14f));
            const auto wear_raw = make_clamp01(
                g, make_math_binary(g, node_type::add_float,
                                    make_math_binary(g, node_type::multiply_float, convex_m, lip_band),
                                    make_math_scale(g, make_math_binary(g, node_type::multiply_float, is_frag, lip_band), 0.72f)));
            const auto wear_m = make_math_binary(g, node_type::multiply_float, wear_raw, u_f_abr);
            col = make_mix_color_const_b(g, make_math_scale(g, wear_m, 0.42f), col, {0.48f, 0.36f, 0.20f});
            body_rough = make_clamp_range(
                g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, wear_m, 0.26f)), 0.04f, 0.96f);
            coat_weight = make_math_binary(
                g, node_type::multiply_float, coat_weight, make_map_range(g, wear_m, 0.0f, 1.0f, 1.0f, 0.18f));
        }

        if (hat_hist) {
            const auto t22 = sample_uniform_texel(g, uid, 22u);
            const auto t29 = sample_uniform_texel(g, uid, 29u);
            const auto t30 = sample_uniform_texel(g, uid, 30u);
            const auto t31 = sample_uniform_texel(g, uid, 31u);
            const auto u_hat07_dep = decode_uniform_range(g, t21.b, 0.0f, 2.0f);
            const auto u_hat07_rub = decode_uniform_range(g, t21.a, 0.0f, 2.0f);
            const auto fine_break = make_noise(g, obj_p, 38.0f, 4.0f, 0.62f, 0.18f);

            const auto r_ctr = make_clamp01(
                g, make_math_binary(g, node_type::multiply_float, hat_hist->runoff_center, u_hat07_runoff));
            const auto r_rim = make_clamp01(
                g, make_math_binary(
                       g, node_type::multiply_float,
                       make_math_binary(g, node_type::multiply_float, hat_hist->runoff_rim,
                                        make_map_range(g, fine_break, 0.22f, 0.78f, 0.45f, 1.15f)),
                       u_hat07_runoff));
            coat_rough = make_mix_float(g, make_math_scale(g, r_ctr, 0.55f), coat_rough, t22.r);
            coat_weight = make_mix_float(g, make_math_scale(g, r_ctr, 0.50f), coat_weight, t22.g);
            col = make_dyn_mix_color(g, make_math_scale(g, r_rim, 0.72f), col, t29.color);
            body_rough = make_clamp_range(
                g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, r_rim, 0.44f)), 0.04f, 0.96f);
            coat_rough = make_clamp_range(
                g, make_math_binary(g, node_type::add_float, coat_rough, make_math_scale(g, r_rim, 0.32f)), 0.02f, 0.94f);
            coat_weight = make_math_binary(
                g, node_type::multiply_float, coat_weight, make_map_range(g, r_rim, 0.0f, 1.0f, 1.0f, 0.10f));

            const auto g_rub = make_clamp01(
                g, make_math_binary(
                       g, node_type::multiply_float,
                       make_math_binary(g, node_type::multiply_float, hat_hist->grip_rub,
                                        make_map_range(g, fine_break, 0.25f, 0.78f, 0.55f, 1.15f)),
                       u_hat07_rub));
            col = make_dyn_mix_color(g, make_math_scale(g, g_rub, 0.62f), col, t30.color);
            body_rough = make_clamp_range(
                g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, g_rub, 0.42f)), 0.04f, 0.96f);
            coat_weight = make_math_binary(
                g, node_type::multiply_float, coat_weight, make_map_range(g, g_rub, 0.0f, 1.0f, 1.0f, 0.16f));

            auto dep_w = hat_hist->crevice_deposit;
            dep_w = make_math_binary(
                g, node_type::multiply_float, dep_w, make_map_range(g, z_grip, 0.0f, 1.0f, 1.0f, 0.12f));
            dep_w = make_math_binary(
                g, node_type::multiply_float, dep_w, make_map_range(g, r_ctr, 0.0f, 1.0f, 1.0f, 0.22f));
            const auto dep_m = make_clamp01(
                g, make_math_binary(
                       g, node_type::multiply_float,
                       make_math_binary(g, node_type::multiply_float, dep_w,
                                        make_map_range(g, fine_break, 0.22f, 0.78f, 0.50f, 1.15f)),
                       u_hat07_dep));
            col = make_dyn_mix_color(g, make_math_scale(g, dep_m, 0.78f), col, t31.color);
            body_rough = make_clamp_range(
                g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, dep_m, 0.52f)), 0.04f, 0.96f);
            coat_rough = make_clamp_range(
                g, make_math_binary(g, node_type::add_float, coat_rough, make_math_scale(g, dep_m, 0.38f)), 0.02f, 0.94f);
            coat_weight = make_math_binary(
                g, node_type::multiply_float, coat_weight, make_map_range(g, dep_m, 0.0f, 1.0f, 1.0f, 0.05f));

            const auto t32 = sample_uniform_texel(g, uid, 32u);
            const auto t33 = sample_uniform_texel(g, uid, 33u);
            const auto ink_w = make_clamp01(
                g, make_math_binary(g, node_type::multiply_float, hat_hist->ink_paint, t32.a));
            col = make_dyn_mix_color(g, ink_w, col, t32.color);
            body_rough = make_mix_float(g, ink_w, body_rough, t33.r);
            coat_weight = make_math_binary(
                g, node_type::multiply_float, coat_weight,
                make_dyn_lerp_float(g, ink_w, make_const_float(g, 1.0f), t33.g));
        }
    }

    // 8. Toksvig sub-pixel bump variance -> effective roughness
    const auto cr2 = make_math_binary(g, node_type::multiply_float, coat_rough, coat_rough);
    coat_rough = make_clamp_range(
        g, make_sqrt(g, make_math_binary(g, node_type::add_float, cr2, toksvig_coat_var), "ToksvigCRU"),
        0.02f, 0.94f);
    const auto br2 = make_math_binary(g, node_type::multiply_float, body_rough, body_rough);
    body_rough = make_clamp_range(
        g, make_sqrt(g, make_math_binary(g, node_type::add_float, br2, toksvig_body_var), "ToksvigBRU"),
        0.04f, 0.96f);
    coat_weight = make_clamp01(g, coat_weight);

    OutputRef body_n = make_const_float(g, 0.0f);
    OutputRef coat_n = make_const_float(g, 0.0f);
    if (need_normals) {
        const auto t10 = sample_uniform_texel(g, uid, 10u);
        const auto u_mb_dist = decode_uniform_range(g, t11.r, 0.0f, 0.05f);
        const auto u_mc_dist = decode_uniform_range(g, t11.g, 0.0f, 0.05f);
        body_n = make_bump_dyn(g, h_body, t10.b, u_mb_dist);
        coat_n = make_bump_dyn(g, h_coat, t10.a, u_mc_dist);
    }

    return {
        .base_color = col,
        .body_rough = body_rough,
        .coat_rough = coat_rough,
        .coat_weight = coat_weight,
        .body_normal = body_n,
        .coat_normal = coat_n};
}

} // namespace

MaterialUniformStrip pack_aged_glaze_06_uniforms(
    const AgedGlaze06Params &p, const CeramicMaterialParams *craft) {
    MaterialUniformStrip s;
    const Vec3f deeper_amber = p.mottle_deep_color.value_or(
        Vec3f{p.base_color.x * 0.76f, p.base_color.y * 0.64f, p.base_color.z * 0.42f});
    const Vec3f warmer_honey = p.mottle_light_color.value_or(Vec3f{
        std::min(p.base_color.x * 1.14f, 1.0f),
        std::min(p.base_color.y * 1.14f, 1.0f),
        std::min(p.base_color.z * 1.05f, 1.0f)});
    const Vec3f iron_col{p.base_color.x * 0.24f, p.base_color.y * 0.16f, p.base_color.z * 0.12f};
    const Vec3f pin_dark{p.base_color.x * 0.15f, p.base_color.y * 0.10f, p.base_color.z * 0.08f};
    const Vec3f pit_col{p.base_color.x * 0.56f, p.base_color.y * 0.48f, p.base_color.z * 0.42f + 0.0045f};
    const float y_base = 0.2126f * p.base_color.x + 0.7152f * p.base_color.y + 0.0722f * p.base_color.z;
    const Vec3f fog_col = p.fog_color.value_or(Vec3f{
        p.base_color.x * 0.62f + y_base * 0.34f,
        p.base_color.y * 0.62f + y_base * 0.32f,
        p.base_color.z * 0.55f + y_base * 0.24f});
    const Vec3f lee_col{p.base_color.x * 0.90f, p.base_color.y * 0.84f, p.base_color.z * 0.70f};
    const Vec3f grip_col{
        std::min(p.base_color.x * 1.04f, 1.0f),
        std::min(p.base_color.y * 1.01f, 1.0f),
        p.base_color.z * 0.90f};

    const float br_lo = std::clamp(p.roughness - p.body_rough_spread, 0.04f, 0.92f);
    const float br_hi = std::clamp(p.roughness + p.body_rough_spread, br_lo + 0.01f, 0.96f);
    const float cr_lo = std::clamp(p.coat_roughness * p.coat_rough_lo_mul, 0.02f, 0.90f);
    const float cr_hi = std::clamp(p.coat_roughness * p.coat_rough_hi_mul, cr_lo + 0.01f, 0.94f);

    const bool filter_on = (p.pixel_rad > 1.0e-7f && p.footprint_filter_scale > 1.0e-5f);
    auto calc_inv_l = [&](float feat_m) -> float {
        return (filter_on && feat_m > 1.0e-6f) ? ((0.75f * p.footprint_filter_scale) / feat_m) : 0.0f;
    };

    const float pin_v2 = (p.pinhole_strength > 1.0e-4f && p.pinhole_bump_strength > 1.0e-4f)
        ? (p.toksvig_pin_rough * p.pinhole_strength) * (p.toksvig_pin_rough * p.pinhole_strength)
        : 0.0f;
    const float peel_c_sn = std::min(p.peel_coat_bump / 0.80f, 2.0f);
    const float peel_c_v2 = (p.peel_coat_bump > 1.0e-4f)
        ? (p.toksvig_peel_rough * peel_c_sn) * (p.toksvig_peel_rough * peel_c_sn) : 0.0f;
    const float peel_b_sn = std::min(p.peel_body_bump / 0.80f, 2.0f);
    const float peel_b_v2 = (p.peel_body_bump > 1.0e-4f)
        ? (p.toksvig_peel_rough * 0.7f * peel_b_sn) * (p.toksvig_peel_rough * 0.7f * peel_b_sn) : 0.0f;
    const float pit_sn = std::min(p.pit_coat_bump / 0.65f, 2.0f);
    const float pit_v2 = (p.pit_strength > 1.0e-4f && p.pit_coat_bump > 1.0e-4f)
        ? (p.toksvig_pit_rough * p.pit_strength * pit_sn) * (p.toksvig_pit_rough * p.pit_strength * pit_sn) : 0.0f;

    s.set_rgb_a(0u, p.base_color, pack_u01(br_lo));
    s.set_rgb_a(1u, deeper_amber, pack_u01(br_hi));
    s.set_rgb_a(2u, warmer_honey, pack_u01(cr_lo));
    s.set_rgb_a(3u, p.coat_tint, pack_u01(cr_hi));
    s.set_rgb_a(4u, iron_col, pack_u01(p.coat_weight));
    s.set_rgb_a(5u, pin_dark, pack_u01(p.metallic));
    s.set_rgb_a(6u, pit_col, pack_u01(p.specular_ior_level));
    s.set_rgb_a(7u, fog_col, pack_u01(std::clamp(p.kiln_mottle_strength, 0.0f, 0.65f)));
    s.set_rgb_a(8u, lee_col, pack_u01(std::clamp(p.kiln_mottle_strength * 0.65f, 0.0f, 0.50f)));
    s.set_rgb_a(9u, grip_col, pack_range(filter_on ? p.pixel_rad : 0.0f, 0.0f, 0.05f));

    s.set_texel(10u,
        pack_range(p.ior, 0.0f, 4.0f),
        pack_range(p.coat_ior, 0.0f, 4.0f),
        pack_u01(std::clamp(p.macro_body_bump_strength, 0.02f, 0.45f)),
        pack_u01(std::clamp(p.macro_coat_bump_strength, 0.02f, 0.35f)));
    s.set_texel(11u,
        pack_range(std::max(p.macro_bump_distance, 0.0008f), 0.0f, 0.05f),
        pack_range(std::max(p.macro_bump_distance * 0.85f, 0.0008f), 0.0f, 0.05f),
        pack_range(std::max(p.iron_scale, 80.0f), 0.0f, 1024.0f),
        pack_range(std::max(p.iron_strength, 0.0f), 0.0f, 2.0f));
    s.set_texel(12u,
        pack_range(calc_inv_l(p.iron_feature_m), 0.0f, 4096.0f),
        pack_range(std::max(p.pinhole_scale, 50.0f), 0.0f, 1024.0f),
        pack_range(std::max(p.pinhole_strength, 0.0f), 0.0f, 2.0f),
        pack_range(std::max(p.pinhole_bump_strength, 0.0f), 0.0f, 4.0f));
    s.set_texel(13u,
        pack_range(calc_inv_l(p.pinhole_feature_m), 0.0f, 4096.0f),
        pack_u01(pin_v2),
        pack_range(std::max(p.peel_scale, 60.0f), 0.0f, 1024.0f),
        pack_range(std::max(p.peel_scale * 2.15f, 120.0f), 0.0f, 2048.0f));
    s.set_texel(14u,
        pack_range(calc_inv_l(p.peel_feature_m), 0.0f, 4096.0f),
        pack_range(std::max(p.peel_coat_bump, 0.0f), 0.0f, 4.0f),
        pack_range(std::max(p.peel_body_bump, 0.0f), 0.0f, 4.0f),
        pack_u01(std::max(p.peel_rough_var, 0.0f)));
    s.set_texel(15u,
        pack_u01(peel_c_v2),
        pack_u01(peel_b_v2),
        pack_range(std::max(p.pit_scale, 40.0f), 0.0f, 1024.0f),
        pack_range(std::max(p.pit_cluster_scale, 8.0f), 0.0f, 1024.0f));
    s.set_texel(16u,
        pack_range(calc_inv_l(p.pit_feature_m), 0.0f, 4096.0f),
        pack_range(std::max(p.pit_strength, 0.0f), 0.0f, 2.0f),
        pack_range(std::max(p.pit_coat_bump, 0.0f), 0.0f, 4.0f),
        pack_range(std::max(p.pit_rough_boost, 0.0f), 0.0f, 2.0f));
    s.set_texel(17u,
        pack_u01(pit_v2),
        pack_range(std::max(p.fog_scale, 6.0f), 0.0f, 1024.0f),
        pack_u01(std::clamp(p.fog_strength, 0.0f, 1.0f)),
        pack_range(std::max(p.zone_exposure_strength, 0.0f), 0.0f, 2.0f));
    s.set_texel(18u,
        pack_range(std::max(p.zone_grip_strength, 0.0f), 0.0f, 2.0f),
        pack_range(std::max(p.zone_groove_strength, 0.0f), 0.0f, 2.0f),
        pack_range(std::max(p.zone_leeward_strength, 0.0f), 0.0f, 2.0f),
        pack_u01(std::clamp(p.zone_grip_coat_rough, 0.05f, 0.24f)));
    s.set_texel(19u,
        pack_u01(std::clamp(p.zone_grip_coat_weight, 0.40f, 0.96f)),
        pack_u01(std::min(p.coat_weight + 0.18f, 0.84f)),
        pack_u01(std::max(p.coat_roughness * 0.72f, 0.115f)),
        pack_u01(std::max(p.roughness * 0.72f, 0.22f)));
    s.set_texel(20u,
        pack_range(std::max(p.zone_groove_tau_rgb.x, 0.0f), 0.0f, 4.0f),
        pack_range(std::max(p.zone_groove_tau_rgb.y, 0.0f), 0.0f, 4.0f),
        pack_range(std::max(p.zone_groove_tau_rgb.z, 0.0f), 0.0f, 4.0f),
        pack_u01(std::min(p.coat_weight + 0.14f, 0.85f)));
    s.set_texel(21u,
        pack_u01(std::max(p.coat_roughness * 0.80f, 0.12f)),
        pack_range(std::max(p.hat07_runoff_strength, 0.0f), 0.0f, 2.0f),
        pack_range(std::max(p.hat07_deposit_strength, 0.0f), 0.0f, 2.0f),
        pack_range(std::max(p.hat07_rub_strength, 0.0f), 0.0f, 2.0f));

    const float crack_darken = craft ? std::clamp(craft->crack_map_darken, 0.0f, 0.75f) : 0.0f;
    const float crack_dep = craft ? std::clamp(craft->fracture_crack_deposit, 0.0f, 0.85f) : 0.0f;
    const float crack_bump = craft ? std::max(craft->crack_map_bump_strength, 0.0f) : 0.0f;
    const float crack_cbump = craft ? std::max(craft->crack_map_coat_bump_strength, 0.0f) : 0.0f;
    const float sw_rdelta = craft ? craft->fracture_sidewall_rough_delta : 0.0f;
    const float sw_coat = craft ? std::clamp(craft->fracture_sidewall_coat_scale, 0.0f, 1.0f) : 1.0f;
    const float sw_tint = craft ? std::clamp(craft->fracture_sidewall_tint, 0.0f, 0.65f) : 0.0f;
    const float f_dep = craft ? std::clamp(craft->fracture_deposition, 0.0f, 1.0f) : 0.0f;
    const float f_abr = craft ? std::clamp(craft->fracture_abrasion, 0.0f, 1.0f) : 0.0f;
    const float grv_ref = (craft && craft->groove_pool_ref_m > 1.0e-5f) ? craft->groove_pool_ref_m : 0.018f;
    const float cy_min = craft ? craft->crown_map_y_min : 0.32f;
    const float c_ext = craft ? std::max(craft->crown_map_extent_m, 0.01f) : 0.185f;
    const float w_rmax = craft ? std::max(craft->weather_map_r_max_m, 0.25f) : 0.60f;
    const Vec3f eu = craft ? craft->crown_map_eu : Vec3f{0.9612617f, 0.0f, 0.2756374f};
    const Vec3f ev = craft ? craft->crown_map_ev : Vec3f{-0.2756374f, 0.0f, 0.9612617f};

    s.set_texel(22u,
        pack_u01(std::max(p.coat_roughness * 0.70f, 0.14f)),
        pack_u01(std::min(p.coat_weight + 0.18f, 0.72f)),
        pack_u01(crack_darken),
        pack_u01(crack_dep));
    s.set_texel(23u,
        pack_range(crack_bump, 0.0f, 2.0f),
        pack_range(crack_cbump, 0.0f, 2.0f),
        pack_range(sw_rdelta, -1.0f, 1.0f),
        pack_u01(sw_coat));
    s.set_texel(24u,
        pack_u01(sw_tint),
        pack_u01(f_dep),
        pack_u01(f_abr),
        pack_range(1.0f / grv_ref, 0.0f, 256.0f));
    s.set_texel(25u,
        pack_range(cy_min, -1.0f, 1.0f),
        pack_range(0.5f / c_ext, 0.0f, 16.0f),
        pack_range(0.5f / w_rmax, 0.0f, 8.0f),
        0.0f);

    const float u0 = p.zone_u_bounds.x;
    const float u1 = std::max(p.zone_u_bounds.y, u0 + 0.01f);
    const float v0 = p.zone_v_bounds.x;
    const float v1 = std::max(p.zone_v_bounds.y, v0 + 0.01f);
    s.set_texel(26u,
        pack_range(u0, -1.0f, 1.0f),
        pack_range(1.0f / (u1 - u0), 0.0f, 16.0f),
        pack_range(v0, -1.0f, 1.0f),
        pack_range(1.0f / (v1 - v0), 0.0f, 16.0f));
    s.set_texel(27u,
        pack_range(p.zone_groove_y_max, -1.0f, 1.0f),
        0.0f, 0.0f, 0.0f);
    s.set_texel(28u,
        pack_range(eu.x, -1.0f, 1.0f),
        pack_range(eu.z, -1.0f, 1.0f),
        pack_range(ev.x, -1.0f, 1.0f),
        pack_range(ev.z, -1.0f, 1.0f));
    s.set_rgb_a(29u, p.runoff_rim_color.value_or(Vec3f{0.105f, 0.065f, 0.026f}), 0.0f);
    s.set_rgb_a(30u, p.rub_color.value_or(Vec3f{0.50f, 0.36f, 0.17f}), 0.0f);
    s.set_rgb_a(31u, p.deposit_color.value_or(Vec3f{0.165f, 0.125f, 0.072f}), 0.0f);
    s.set_rgb_a(32u, p.ink_color, pack_u01(std::clamp(p.ink_strength, 0.0f, 1.0f)));
    s.set_texel(33u,
        pack_u01(std::clamp(p.ink_roughness, 0.04f, 0.96f)),
        pack_u01(std::clamp(p.ink_coat_scale, 0.0f, 1.0f)),
        0.0f, 0.0f);
    return s;
}

ShaderGraph build_aged_glaze_06_graph(
    const AgedGlaze06Params &p, const CeramicMaterialParams *craft) {
    ShaderGraph g;
    const auto bsdf = g.add_node(node_type::principled_bsdf, "AgedGlaze06Principled");
    if (p.uniform_image_id != 0u) {
        const auto ev = eval_aged_glaze_06_fields_uniform(g, p, craft, true);
        const auto t3 = sample_uniform_texel(g, p.uniform_image_id, 3u);
        const auto t5 = sample_uniform_texel(g, p.uniform_image_id, 5u);
        const auto t6 = sample_uniform_texel(g, p.uniform_image_id, 6u);
        const auto t10 = sample_uniform_texel(g, p.uniform_image_id, 10u);
        const auto u_ior = decode_uniform_range(g, t10.r, 0.0f, 4.0f);
        const auto u_coat_ior = decode_uniform_range(g, t10.g, 0.0f, 4.0f);
        check(g.connect(ev.base_color, bsdf, "BaseColor") &&
                  g.connect(t5.a, bsdf, "Metallic") &&
                  g.connect(ev.body_rough, bsdf, "Roughness") &&
                  g.set_input(bsdf, "DiffuseRoughness", SocketValue::floating(0.40f)) &&
                  g.set_input(bsdf, "SubsurfaceWeight", SocketValue::floating(0.0f)) &&
                  g.connect(u_ior, bsdf, "IOR") &&
                  g.connect(t6.a, bsdf, "SpecularIORLevel") &&
                  g.connect(ev.coat_weight, bsdf, "CoatWeight") &&
                  g.connect(ev.coat_rough, bsdf, "CoatRoughness") &&
                  g.connect(u_coat_ior, bsdf, "CoatIOR") &&
                  g.connect(t3.color, bsdf, "CoatTint") &&
                  g.connect(ev.body_normal, bsdf, "Normal") &&
                  g.connect(ev.coat_normal, bsdf, "CoatNormal"),
              "aged_glaze_06_bsdf_uniform");
        g.set_root(ShaderDomain::surface, OutputRef{bsdf, "Closure"});
        return g;
    }
    const auto ev = eval_aged_glaze_06_fields(g, p, craft, true);
    check(g.connect(ev.base_color, bsdf, "BaseColor") &&
              g.set_input(bsdf, "Metallic", SocketValue::floating(p.metallic)) &&
              g.connect(ev.body_rough, bsdf, "Roughness") &&
              g.set_input(bsdf, "DiffuseRoughness", SocketValue::floating(0.40f)) &&
              g.set_input(bsdf, "SubsurfaceWeight", SocketValue::floating(0.0f)) &&
              g.set_input(bsdf, "IOR", SocketValue::floating(p.ior)) &&
              g.set_input(bsdf, "SpecularIORLevel", SocketValue::floating(p.specular_ior_level)) &&
              g.connect(ev.coat_weight, bsdf, "CoatWeight") &&
              g.connect(ev.coat_rough, bsdf, "CoatRoughness") &&
              g.set_input(bsdf, "CoatIOR", SocketValue::floating(p.coat_ior)) &&
              g.set_input(bsdf, "CoatTint", SocketValue::color(p.coat_tint)) &&
              g.connect(ev.body_normal, bsdf, "Normal") &&
              g.connect(ev.coat_normal, bsdf, "CoatNormal"),
          "aged_glaze_06_bsdf");
    g.set_root(ShaderDomain::surface, OutputRef{bsdf, "Closure"});
    return g;
}

ShaderGraph build_aged_glaze_06_bsdf_diag_graph(
    const AgedGlaze06Params &p, bool is_legacy_a0, const CeramicMaterialParams *craft) {
    ShaderGraph g;
    const auto em = g.add_node(node_type::emission, "Glaze06BsdfDiagOut");
    if (p.archetype == "MAT_STUDIO_SWEEP") {
        check(g.set_input(em, "Color", SocketValue::color({0.0f, 0.0f, 0.0f})) &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "bsdf_diag_floor");
        g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
        return g;
    }

    if (is_legacy_a0) {
        // Exact mirror of ceramic_materials.cpp A0 base roughness / coat mapping (historical inputs OFF)
        const auto obj_attr = g.add_node(node_type::attribute, "HFObjectPA0");
        check(g.set_property(obj_attr, "Attribute", SocketValue::string("hf:object_p")), "a0_obj_p");
        const OutputRef obj_p{obj_attr, "Vector"};
        const auto prox_attr = g.add_node(node_type::attribute, "HFPhaseProxA0");
        check(g.set_property(prox_attr, "Attribute", SocketValue::string("hf:phase_proximity")), "a0_prox");

        const auto flow_map = g.add_node(node_type::mapping, "A0FlowMap");
        check(g.connect(obj_p, flow_map, "Vector") &&
                  g.set_input(flow_map, "Scale", SocketValue::vector({1.35f, 0.72f, 1.35f})),
              "a0_flow_map");
        const auto macro_n = make_noise(g, {flow_map, "Vector"}, 7.5f, 4.0f, 0.56f, 0.24f);
        const auto fine_brush = make_noise(g, obj_p, std::max(p.a0_brush_scale, 30.0f), 4.0f, 0.58f);
        const auto edge_patina = make_map_range(
            g, {prox_attr, "Fac"}, 0.0004f, std::max(p.a0_edge_patina_width, 0.005f),
            std::clamp(p.a0_edge_patina_strength, 0.0f, 0.55f), 0.0f);

        const auto body_rough = make_map_range(
            g, make_math_binary(g, node_type::add_float,
                                make_math_scale(g, fine_brush, 0.6f),
                                make_math_scale(g, edge_patina, 0.45f)),
            0.0f, 1.0f, std::max(p.roughness - 0.06f, 0.12f), std::min(p.roughness + 0.12f, 0.56f));
        const auto coat_rough = make_map_range(
            g, make_math_binary(g, node_type::add_float,
                                make_math_scale(g, macro_n, 0.60f),
                                make_math_scale(g, edge_patina, 0.45f)),
            0.0f, 1.0f, std::max(p.coat_roughness * 0.72f, 0.055f),
            std::min(p.coat_roughness * 1.65f, 0.22f));
        const auto cw = make_const_float(g, std::clamp(p.coat_weight, 0.0f, 1.0f));
        const auto comb = g.add_node(node_type::combine_color, "A0BsdfComb");
        check(g.connect(body_rough, comb, "R") &&
                  g.connect(coat_rough, comb, "G") &&
                  g.connect(cw, comb, "B") &&
                  g.connect({comb, "Color"}, em, "Color") &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "a0_bsdf_diag");
        g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
        return g;
    }

    const auto ev = eval_aged_glaze_06_fields(g, p, craft, false);
    const auto comb = g.add_node(node_type::combine_color, "G06BsdfComb");
    check(g.connect(ev.body_rough, comb, "R") &&
              g.connect(ev.coat_rough, comb, "G") &&
              g.connect(ev.coat_weight, comb, "B") &&
              g.connect({comb, "Color"}, em, "Color") &&
              g.set_input(em, "Strength", SocketValue::floating(1.0f)),
          "g06_bsdf_diag");
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    return g;
}

ShaderGraph build_aged_glaze_06_zones_diag_graph(
    const AgedGlaze06Params &p, const CeramicMaterialParams *craft) {
    ShaderGraph g;
    const auto em = g.add_node(node_type::emission, "Glaze06ZonesDiagOut");
    const bool is_hat_07 = (p.archetype == "MAT_GOLDEN_GLAZE_07");
    if (p.archetype == "MAT_STUDIO_SWEEP" || (!is_hat_07 && p.zone_map_image_id == 0u)) {
        check(g.set_input(em, "Color", SocketValue::color({0.04f, 0.04f, 0.045f})) &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "zones_diag_bg");
        g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
        return g;
    }
    const auto obj_attr = g.add_node(node_type::attribute, "HFObjectPZ06");
    check(g.set_property(obj_attr, "Attribute", SocketValue::string("hf:object_p")), "z_obj_p");
    const auto sep_p = g.add_node(node_type::separate_xyz, "Z06XYZ");
    check(g.connect({obj_attr, "Color"}, sep_p, "Vector"), "z06_sep");
    SampledZoneRgba z{};
    if (is_hat_07) {
        if (!craft) {
            throw std::runtime_error{"MAT_GOLDEN_GLAZE_07 zones diag requires craft parameters"};
        }
        SampledHat07History dummy_hist{};
        sample_hat_07_zones_once(g, {sep_p, "X"}, {sep_p, "Y"}, {sep_p, "Z"}, *craft, z, dummy_hist);
    } else {
        const auto uv = build_coupon_zone_uv(g, {sep_p, "X"}, {sep_p, "Z"}, p);
        z = sample_zone_map_06(g, uv, p.zone_map_image_id);
        if (p.zone_groove_y_max < 0.90f) {
            const auto y_gate = make_map_range(
                g, {sep_p, "Y"}, p.zone_groove_y_max - 0.012f, p.zone_groove_y_max, 1.0f, 0.0f);
            z.groove = make_math_binary(g, node_type::multiply_float, z.groove, y_gate);
        }
    }
    const auto comb = g.add_node(node_type::combine_color, "Z06Comb");
    check(g.connect(z.exposure, comb, "R") &&
              g.connect(z.grip, comb, "G") &&
              g.connect(z.groove, comb, "B") &&
              g.connect({comb, "Color"}, em, "Color") &&
              g.set_input(em, "Strength", SocketValue::floating(1.0f)),
          "z06_em");
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    return g;
}

} // namespace psycles::apps::hf
