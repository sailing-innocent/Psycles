#include "env_materials.h"

#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace psycles::apps::hf {
namespace {

using namespace psycles::compiler;
using namespace psycles::scene;

void check(bool ok, const char *ctx) {
    if (!ok) {
        throw std::runtime_error{std::string{"EnvCraft ShaderGraph build failed: "} + ctx};
    }
}

[[nodiscard]] OutputRef make_math_bin(ShaderGraph &g, const char *nt, OutputRef a, OutputRef b) {
    const auto n = g.add_node(nt, "EMath");
    check(g.connect(a, n, "A") && g.connect(b, n, "B"), nt);
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_math_const_b(ShaderGraph &g, const char *nt, OutputRef a, float b) {
    const auto n = g.add_node(nt, "EMathC");
    check(g.connect(a, n, "A") && g.set_input(n, "B", SocketValue::floating(b)), nt);
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_map_range(
    ShaderGraph &g, OutputRef val, float fmin, float fmax, float tmin, float tmax,
    bool clamp_out = true, const char *interp = "SMOOTHSTEP") {
    const auto n = g.add_node(node_type::map_range, "EMap");
    check(g.set_property(n, "DataType", SocketValue::string("FLOAT")) &&
              g.set_property(n, "Interpolation", SocketValue::string(interp)) &&
              g.set_property(n, "Clamp", SocketValue::boolean(clamp_out)) &&
              g.connect(val, n, "Value") &&
              g.set_input(n, "FromMin", SocketValue::floating(fmin)) &&
              g.set_input(n, "FromMax", SocketValue::floating(fmax)) &&
              g.set_input(n, "ToMin", SocketValue::floating(tmin)) &&
              g.set_input(n, "ToMax", SocketValue::floating(tmax)),
          "emap");
    return {n, "Result"};
}

[[nodiscard]] OutputRef make_clamp01(ShaderGraph &g, OutputRef x) {
    return make_map_range(g, x, 0.0f, 1.0f, 0.0f, 1.0f, true, "LINEAR");
}

[[nodiscard]] OutputRef make_abs_float(ShaderGraph &g, OutputRef x) {
    return make_math_bin(g, node_type::maximum_float, x, make_math_const_b(g, node_type::multiply_float, x, -1.0f));
}

[[nodiscard]] OutputRef make_noise(
    ShaderGraph &g, OutputRef vec, OutputRef scale, float detail, float roughness, float dist = 0.0f) {
    const auto n = g.add_node(node_type::noise_texture, "ENoise");
    check(g.set_property(n, "Dimensions", SocketValue::unsigned_integer(3u)) &&
              g.set_property(n, "NoiseType", SocketValue::string("FBM")) &&
              g.set_property(n, "Normalize", SocketValue::boolean(true)) &&
              g.connect(vec, n, "Vector") &&
              g.connect(scale, n, "Scale") &&
              g.set_input(n, "Detail", SocketValue::floating(detail)) &&
              g.set_input(n, "Roughness", SocketValue::floating(roughness)) &&
              g.set_input(n, "Distortion", SocketValue::floating(dist)),
          "enoise");
    return {n, "Factor"};
}

[[nodiscard]] OutputRef make_noise_const(
    ShaderGraph &g, OutputRef vec, float scale, float detail, float roughness, float dist = 0.0f) {
    const auto n = g.add_node(node_type::noise_texture, "ENoiseC");
    check(g.set_property(n, "Dimensions", SocketValue::unsigned_integer(3u)) &&
              g.set_property(n, "NoiseType", SocketValue::string("FBM")) &&
              g.set_property(n, "Normalize", SocketValue::boolean(true)) &&
              g.connect(vec, n, "Vector") &&
              g.set_input(n, "Scale", SocketValue::floating(scale)) &&
              g.set_input(n, "Detail", SocketValue::floating(detail)) &&
              g.set_input(n, "Roughness", SocketValue::floating(roughness)) &&
              g.set_input(n, "Distortion", SocketValue::floating(dist)),
          "enoisec");
    return {n, "Factor"};
}

struct SampledAtlasRgba {
    OutputRef color;
    OutputRef r;
    OutputRef g;
    OutputRef b;
    OutputRef a;
};

[[nodiscard]] OutputRef build_mesh_uv(ShaderGraph &g) {
    const auto uvm = g.add_node(node_type::uv_map, "EnvUVMap");
    const auto p2v = g.add_node(node_type::point_to_vector, "EnvUVP2V");
    check(g.connect({uvm, "UV"}, p2v, "Point"), "env_uv_p2v");
    return {p2v, "Vector"};
}

struct ObjectPosRefs {
    OutputRef vec;
    OutputRef col;
};

[[nodiscard]] ObjectPosRefs build_object_pos_yup(ShaderGraph &g) {
    // Intrinsic HF Y-up object-space position with full Bump derivatives on meshes & PhaseTrees.
    const auto attr = g.add_node(node_type::attribute, "EnvHFObjP");
    check(g.set_property(attr, "Attribute", SocketValue::string("hf:object_p")), "env_hf_object_p");
    return {{attr, "Vector"}, {attr, "Color"}};
}

[[nodiscard]] SampledAtlasRgba sample_env_atlas(
    ShaderGraph &g, OutputRef uv, std::uint64_t image_id, const char *label) {
    const auto img = g.add_node(node_type::image_texture, label);
    const auto sep = g.add_node(node_type::separate_color, "EnvSepRGBA");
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
          label);
    return {
        .color = {img, "Color"},
        .r = {sep, "R"},
        .g = {sep, "G"},
        .b = {sep, "B"},
        .a = {img, "Alpha"}};
}

[[nodiscard]] OutputRef make_const_color(ShaderGraph &g, Vec3f c) {
    const auto n = g.add_node(node_type::constant_color, "EConstCol");
    check(g.set_input(n, "Color", SocketValue::color(c)), "econstcol");
    return {n, "Color"};
}

[[nodiscard]] OutputRef make_scale_color(ShaderGraph &g, OutputRef col, float s) {
    const auto n = g.add_node(node_type::mix_color, "EScaleCol");
    check(g.set_property(n, "BlendMode", SocketValue::string("MULTIPLY")) &&
              g.set_property(n, "ClampFactor", SocketValue::boolean(true)) &&
              g.set_property(n, "ClampResult", SocketValue::boolean(false)) &&
              g.set_input(n, "Factor", SocketValue::floating(1.0f)) &&
              g.connect(col, n, "A") &&
              g.set_input(n, "B", SocketValue::color({s, s, s})),
          "escalecol");
    return {n, "Color"};
}

// Compute evaluated (base_color, roughness, specular, coat_w, coat_r, metallic, normal, emission, ao_out)
// for a single consolidated EnvCraft material family.
struct EnvEvalOutputs {
    OutputRef base_color;
    OutputRef roughness;
    OutputRef specular;
    OutputRef coat_weight;
    OutputRef coat_roughness;
    OutputRef metallic;
    OutputRef normal;
    OutputRef emission_color;
    OutputRef emission_strength;
    OutputRef ao_channel;
};

[[nodiscard]] OutputRef make_env_bump(
    ShaderGraph &g, OutputRef height, OutputRef strength, OutputRef dist_m, bool disable_micro) {
    const auto b = g.add_node(node_type::bump, "EnvBump");
    if (disable_micro) {
        check(g.set_input(b, "Height", SocketValue::floating(0.0f)) &&
                  g.set_input(b, "Strength", SocketValue::floating(0.0f)) &&
                  g.set_input(b, "Distance", SocketValue::floating(0.001f)) &&
                  g.set_input(b, "FilterWidth", SocketValue::floating(0.1f)),
              "ebump_off");
    } else {
        check(g.connect(height, b, "Height") &&
                  g.connect(strength, b, "Strength") &&
                  g.connect(dist_m, b, "Distance") &&
                  g.set_input(b, "FilterWidth", SocketValue::floating(0.1f)),
              "ebump");
    }
    return {b, "Normal"};
}

[[nodiscard]] EnvEvalOutputs build_timber_eval(
    ShaderGraph &g, const EnvCraftMaterialParams &p, bool disable_micro) {
    const auto uv = build_mesh_uv(g);
    const auto obj_p = build_object_pos_yup(g);
    const auto ha = sample_env_atlas(g, uv, p.hist_a_image_id, "TimberHistA");
    const auto hb = sample_env_atlas(g, uv, p.hist_b_image_id, "TimberHistB");

    // Uniform strip slots (exact 1:1 with pack_env_craft_uniforms)
    const auto u0 = sample_uniform_texel(g, p.uniform_image_id, 0u); // color_a (lacquer light), a=rough_a
    const auto u1 = sample_uniform_texel(g, p.uniform_image_id, 1u); // color_b (lacquer dark),  a=rough_b
    const auto u2 = sample_uniform_texel(g, p.uniform_image_id, 2u); // color_c (bare elm light),a=rough_burnish
    const auto u3 = sample_uniform_texel(g, p.uniform_image_id, 3u); // color_d (bare elm dark), a=specular
    const auto u4 = sample_uniform_texel(g, p.uniform_image_id, 4u); // color_e (clay dust),     a=history_enable
    const auto u5 = sample_uniform_texel(g, p.uniform_image_id, 5u); // color_f (bleach/water),  a=end_grain_strength
    const auto u6 = sample_uniform_texel(g, p.uniform_image_id, 6u); // color_g (stain/scorch),  a=grain_axis/2
    const auto u7 = sample_uniform_texel(g, p.uniform_image_id, 7u); // r=ring_freq/64, g=detail/128, b=bump_str, a=bump_dist/0.02
    const auto u8 = sample_uniform_texel(g, p.uniform_image_id, 8u); // r=groove_depth/0.02, g=coat_w, b=coat_r, a=metallic

    const auto hist_en = u4.a;
    const auto ring_freq = decode_uniform_range(g, u7.r, 0.0f, 64.0f);
    const auto detail_sc = decode_uniform_range(g, u7.g, 0.0f, 128.0f);
    const auto bump_str = u7.b;
    const auto bump_dist = decode_uniform_range(g, u7.a, 0.0f, 0.02f);

    // Axis-aware grain stretch (grain_axis: 0=X, 0.5=Y, 1.0=Z)
    const auto sep_p = g.add_node(node_type::separate_xyz, "TSepP");
    check(g.connect(obj_p.col, sep_p, "Vector"), "t_sep_p");

    // Select axis weights smoothly from u6.a in {0.0 (X), 0.5 (Y), 1.0 (Z)}
    const auto w_x = make_map_range(g, u6.a, 0.25f, 0.0f, 0.0f, 1.0f, true, "LINEAR");
    const auto w_z = make_map_range(g, u6.a, 0.75f, 1.0f, 0.0f, 1.0f, true, "LINEAR");
    const auto one_minus_x = make_map_range(g, w_x, 0.0f, 1.0f, 1.0f, 0.0f, true, "LINEAR");
    const auto wy_clean = make_clamp01(g, make_math_bin(g, node_type::subtract_float, one_minus_x, w_z));

    // Anisotropic coordinate for wood fiber: low freq along grain axis (1.6), high across (15.0)
    const auto sx_c = make_map_range(g, w_x, 0.0f, 1.0f, 15.0f, 1.6f, true, "LINEAR");
    const auto sy = make_map_range(g, wy_clean, 0.0f, 1.0f, 15.0f, 1.6f, true, "LINEAR");
    const auto sz = make_map_range(g, w_z, 0.0f, 1.0f, 15.0f, 1.6f, true, "LINEAR");

    const auto p_grain = g.add_node(node_type::combine_xyz, "TPGrain");
    check(g.connect(make_math_bin(g, node_type::multiply_float, {sep_p, "X"}, sx_c), p_grain, "X") &&
              g.connect(make_math_bin(g, node_type::multiply_float, {sep_p, "Y"}, sy), p_grain, "Y") &&
              g.connect(make_math_bin(g, node_type::multiply_float, {sep_p, "Z"}, sz), p_grain, "Z"),
          "t_pgrain");

    // 3D cylindrical annual-ring + cathedral grain & fine wood pores
    const auto ring_warp = make_noise_const(g, obj_p.vec, 3.2f, 3.0f, 0.55f, 0.25f);
    const auto grain_n = make_noise(g, {p_grain, "Vector"}, make_math_const_b(g, node_type::multiply_float, ring_freq, 0.12f), 5.0f, 0.62f, 0.65f);
    const auto pore_n = make_noise(g, {p_grain, "Vector"}, make_math_const_b(g, node_type::multiply_float, detail_sc, 0.22f), 4.0f, 0.68f, 0.10f);
    const auto ring_t = make_clamp01(g, make_math_bin(g, node_type::add_float,
                                                      make_math_const_b(g, node_type::multiply_float, grain_n, 0.78f),
                                                      make_math_const_b(g, node_type::multiply_float, ring_warp, 0.22f)));

    // End-grain detection: abs(dot(N_geom_world_yup, grain_axis)) in [0.60, 0.80] (§4.1.1)
    // Note: in Psycles world Z-up, HF (X, Y, Z) -> Psycles (X, -Z, Y), so:
    //   |N_hf.x| == |N_psy.x|, |N_hf.y| == |N_psy.z|, |N_hf.z| == |N_psy.y|!
    const auto geom = g.add_node(node_type::geometry, "TGeom");
    const auto n2v = g.add_node(node_type::normal_to_vector, "TN2V");
    const auto n_v2c = g.add_node(node_type::vector_to_color, "TNV2C");
    const auto sep_n = g.add_node(node_type::separate_xyz, "TSepN");
    check(g.connect({geom, "GeometricNormal"}, n2v, "Normal") &&
              g.connect({n2v, "Vector"}, n_v2c, "Vector") &&
              g.connect({n_v2c, "Color"}, sep_n, "Vector"),
          "t_sep_n");

    const auto anx = make_abs_float(g, {sep_n, "X"});
    const auto any = make_abs_float(g, {sep_n, "Z"});
    const auto anz = make_abs_float(g, {sep_n, "Y"});
    const auto dot_grain = make_math_bin(
        g, node_type::add_float,
        make_math_bin(g, node_type::multiply_float, anx, w_x),
        make_math_bin(
            g, node_type::add_float,
            make_math_bin(g, node_type::multiply_float, any, wy_clean),
            make_math_bin(g, node_type::multiply_float, anz, w_z)));
    const auto end_mask = make_math_bin(
        g, node_type::multiply_float,
        make_map_range(g, dot_grain, 0.60f, 0.80f, 0.0f, 1.0f, true, "SMOOTHSTEP"),
        u5.a);

    // Gate usage history by history_enable (1.0 in S8_Env, 0.0 in S8_NoHist!)
    // When history_enable == 0, lacquer_mask defaults to 0.82 (intact construction lacquer), others -> 0.
    const auto lacquer_m = make_dyn_lerp_float(
        g, hist_en, make_map_range(g, hist_en, 0, 1, 0.82f, 0.82f, true, "LINEAR"), ha.r);
    const auto burnish_m = make_math_bin(g, node_type::multiply_float, ha.g, hist_en);
    const auto groove_m = make_math_bin(g, node_type::multiply_float, ha.b, hist_en);
    const auto bleach_m = make_math_bin(g, node_type::multiply_float, ha.a, hist_en);
    const auto dust_m = make_math_bin(g, node_type::multiply_float, hb.r, hist_en);
    const auto stain_m = make_math_bin(g, node_type::multiply_float, hb.g, hist_en);
    const auto scorch_m = make_math_bin(g, node_type::multiply_float, hb.b, hist_en);

    // Color synthesis (strictly identical to Godot ENV_TIMBER_SHADER!)
    auto bare_col = make_dyn_mix_color(g, ring_t, u3.color, u2.color);
    bare_col = make_dyn_mix_color(g, end_mask, bare_col, make_scale_color(g, bare_col, 0.56f));
    const auto lacq_col = make_dyn_mix_color(
        g, make_map_range(g, ring_t, 0.0f, 1.0f, 0.22f, 0.85f, true, "LINEAR"),
        u1.color, u0.color);
    const auto lacq_eff = make_math_bin(
        g, node_type::multiply_float, lacquer_m,
        make_map_range(g, end_mask, 0.0f, 1.0f, 1.0f, 0.35f, true, "LINEAR"));
    auto col = make_dyn_mix_color(g, lacq_eff, bare_col, lacq_col);

    // Warm hand-oil burnish amber sheen
    col = make_dyn_mix_color(g, make_math_const_b(g, node_type::multiply_float, burnish_m, 0.32f), col, u2.color);
    // Tea-ring / sun-bleach milky haze
    col = make_dyn_mix_color(g, make_math_const_b(g, node_type::multiply_float, bleach_m, 0.54f), col, u5.color);
    // Dark oil/tea stain
    col = make_dyn_mix_color(g, make_math_const_b(g, node_type::multiply_float, stain_m, 0.46f), col, u6.color);
    // Kiln spark scorch / dark hand-rubbed chip
    col = make_dyn_mix_color(g, make_math_const_b(g, node_type::multiply_float, scorch_m, 0.72f), col, make_const_color(g, {0.032f, 0.022f, 0.015f}));
    // White clay / pale glaze powder packed inside grooves & seams
    col = make_dyn_mix_color(g, make_math_const_b(g, node_type::multiply_float, dust_m, 0.86f), col, u4.color);

    // Roughness synthesis
    auto rough = make_dyn_lerp_float(g, lacq_eff, u1.a, u0.a);
    rough = make_math_bin(g, node_type::add_float, rough,
                          make_map_range(g, pore_n, 0.0f, 1.0f, -0.05f, 0.06f, true, "LINEAR"));
    rough = make_dyn_lerp_float(g, make_math_const_b(g, node_type::multiply_float, burnish_m, 0.88f), rough, u2.a);
    rough = make_math_bin(g, node_type::add_float, rough, make_math_const_b(g, node_type::multiply_float, bleach_m, 0.16f));
    rough = make_math_bin(g, node_type::add_float, rough, make_math_const_b(g, node_type::multiply_float, groove_m, 0.14f));
    rough = make_dyn_lerp_float(g, end_mask, rough, make_map_range(g, end_mask, 0, 1, 0.88f, 0.88f, true, "LINEAR"));
    rough = make_dyn_lerp_float(g, make_math_const_b(g, node_type::multiply_float, dust_m, 0.90f),
                                rough, make_map_range(g, dust_m, 0, 1, 0.94f, 0.94f, true, "LINEAR"));
    rough = make_clamp01(g, rough);

    // Specular IOR level
    auto spec = make_dyn_lerp_float(g, burnish_m, u3.a, make_map_range(g, burnish_m, 0, 1, 0.48f, 0.48f, true, "LINEAR"));
    spec = make_math_bin(g, node_type::multiply_float, spec, make_map_range(g, dust_m, 0.0f, 1.0f, 1.0f, 0.25f, true, "LINEAR"));
    spec = make_math_bin(g, node_type::multiply_float, spec, make_map_range(g, end_mask, 0.0f, 1.0f, 1.0f, 0.45f, true, "LINEAR"));

    // Physical height field: positive fiber micro-grain MINUS recessed cut_groove -> CONCAVE grooves!
    const auto fiber_h = make_math_bin(
        g, node_type::add_float,
        make_math_const_b(g, node_type::multiply_float, grain_n, 0.45f),
        make_math_const_b(g, node_type::multiply_float, pore_n, 0.35f));
    const auto groove_neg = make_math_const_b(g, node_type::multiply_float, groove_m, -1.65f);
    const auto h_tot = make_math_bin(g, node_type::add_float, fiber_h, groove_neg);
    const auto nrm = make_env_bump(g, h_tot, bump_str, bump_dist, disable_micro);

    return {
        .base_color = col,
        .roughness = rough,
        .specular = spec,
        .coat_weight = u8.g,
        .coat_roughness = u8.b,
        .metallic = u8.a,
        .normal = nrm,
        .emission_color = make_const_color(g, {0.0f, 0.0f, 0.0f}),
        .emission_strength = make_map_range(g, u8.a, 0, 1, 0.0f, 0.0f, true, "LINEAR"),
        .ao_channel = hb.a,
    };
}

[[nodiscard]] EnvEvalOutputs build_masonry_eval(
    ShaderGraph &g, const EnvCraftMaterialParams &p, bool disable_micro) {
    const auto uv = build_mesh_uv(g);
    const auto obj_p = build_object_pos_yup(g);
    const auto ha = sample_env_atlas(g, uv, p.hist_a_image_id, "KilnHistA");
    const auto hb = sample_env_atlas(g, uv, p.hist_b_image_id, "KilnHistB");

    const auto u0 = sample_uniform_texel(g, p.uniform_image_id, 0u); // brick light, a=rough_a
    const auto u1 = sample_uniform_texel(g, p.uniform_image_id, 1u); // brick dark,  a=rough_b (vitrified)
    const auto u2 = sample_uniform_texel(g, p.uniform_image_id, 2u); // new brick,   a=rough_new
    const auto u3 = sample_uniform_texel(g, p.uniform_image_id, 3u); // thermal vitr,a=specular
    const auto u4 = sample_uniform_texel(g, p.uniform_image_id, 4u); // mortar patch,a=history_enable
    const auto u5 = sample_uniform_texel(g, p.uniform_image_id, 5u); // ash dust
    const auto u6 = sample_uniform_texel(g, p.uniform_image_id, 6u); // soot velvet
    const auto u7 = sample_uniform_texel(g, p.uniform_image_id, 7u); // r=ring_freq/64, g=detail/128, b=bump_str, a=bump_dist/0.02

    const auto hist_en = u4.a;
    const auto bump_str = u7.b;
    const auto bump_dist = decode_uniform_range(g, u7.a, 0.0f, 0.02f);

    const auto grit_n = make_noise_const(g, obj_p.vec, 46.0f, 5.0f, 0.72f, 0.12f);
    const auto mac_n = make_noise_const(g, obj_p.vec, 7.5f, 4.0f, 0.60f, 0.18f);

    // Base brick individual color variation stays ON even in S8_NoHist!
    const auto brick_t = make_clamp01(g, make_math_bin(
        g, node_type::add_float,
        make_math_const_b(g, node_type::multiply_float, hb.r, 0.72f),
        make_math_const_b(g, node_type::multiply_float, mac_n, 0.28f)));
    auto col = make_dyn_mix_color(g, brick_t, u1.color, u0.color);

    // Usage/thermal/maintenance fields gated by history_enable
    const auto thermal_m = make_math_bin(g, node_type::multiply_float, ha.r, hist_en);
    const auto soot_m = make_math_bin(g, node_type::multiply_float, ha.g, hist_en);
    const auto new_brick_m = make_math_bin(g, node_type::multiply_float, ha.b, hist_en);
    const auto mortar_m = make_math_bin(g, node_type::multiply_float, ha.a, hist_en);
    const auto crack_m = make_math_bin(g, node_type::multiply_float, hb.g, hist_en);
    const auto ash_m = make_math_bin(g, node_type::multiply_float, hb.b, hist_en);

    // 1. High-temp vitrification darkens older bricks
    const auto old_gate = make_map_range(g, new_brick_m, 0.0f, 1.0f, 1.0f, 0.10f, true, "LINEAR");
    const auto therm_eff = make_math_bin(g, node_type::multiply_float, thermal_m, old_gate);
    col = make_dyn_mix_color(g, make_math_const_b(g, node_type::multiply_float, therm_eff, 0.78f), col, u3.color);
    // 2. Replacement new bricks (fresh terracotta) & fresh grey mortar patch
    col = make_dyn_mix_color(g, make_math_const_b(g, node_type::multiply_float, new_brick_m, 0.88f), col, u2.color);
    col = make_dyn_mix_color(g, make_math_const_b(g, node_type::multiply_float, mortar_m, 0.90f), col, u4.color);
    // 3. Heat crack darkening
    col = make_dyn_mix_color(g, make_math_const_b(g, node_type::multiply_float, crack_m, 0.65f), col, make_const_color(g, {0.03f, 0.02f, 0.016f}));
    // 4. Velvety soot plume (post-repair bricks already have reduced soot in atlas!)
    col = make_dyn_mix_color(g, make_math_const_b(g, node_type::multiply_float, soot_m, 0.92f), col, u6.color);
    // 5. Light kiln ash settling
    col = make_dyn_mix_color(g, make_math_const_b(g, node_type::multiply_float, ash_m, 0.72f), col, u5.color);

    // Roughness: vitrified sintered bricks drop to ~0.46, soot rises to 0.97!
    auto rough = make_dyn_lerp_float(g, therm_eff, u0.a, u1.a);
    rough = make_dyn_lerp_float(g, new_brick_m, rough, u2.a);
    rough = make_dyn_lerp_float(g, mortar_m, rough, make_map_range(g, mortar_m, 0, 1, 0.94f, 0.94f, true, "LINEAR"));
    rough = make_dyn_lerp_float(g, soot_m, rough, make_map_range(g, soot_m, 0, 1, 0.97f, 0.97f, true, "LINEAR"));
    rough = make_dyn_lerp_float(g, ash_m, rough, make_map_range(g, ash_m, 0, 1, 0.95f, 0.95f, true, "LINEAR"));
    rough = make_clamp01(g, make_math_bin(g, node_type::add_float, rough,
                                          make_map_range(g, grit_n, 0.0f, 1.0f, -0.04f, 0.05f, true, "LINEAR")));

    auto spec = make_dyn_lerp_float(g, therm_eff, u3.a, make_map_range(g, therm_eff, 0, 1, 0.36f, 0.36f, true, "LINEAR"));
    spec = make_math_bin(g, node_type::multiply_float, spec, make_map_range(g, soot_m, 0.0f, 1.0f, 1.0f, 0.25f, true, "LINEAR"));

    const auto h_tot = make_math_bin(
        g, node_type::add_float,
        make_math_bin(g, node_type::add_float,
                      make_math_const_b(g, node_type::multiply_float, grit_n, 0.65f),
                      make_math_const_b(g, node_type::multiply_float, mac_n, 0.35f)),
        make_math_const_b(g, node_type::multiply_float, crack_m, -1.80f));
    const auto nrm = make_env_bump(g, h_tot, bump_str, bump_dist, disable_micro);

    return {
        .base_color = col,
        .roughness = rough,
        .specular = spec,
        .coat_weight = make_map_range(g, u0.a, 0, 1, 0.0f, 0.0f, true, "LINEAR"),
        .coat_roughness = make_map_range(g, u0.a, 0, 1, 0.35f, 0.35f, true, "LINEAR"),
        .metallic = make_map_range(g, u0.a, 0, 1, 0.0f, 0.0f, true, "LINEAR"),
        .normal = nrm,
        .emission_color = make_const_color(g, {0.0f, 0.0f, 0.0f}),
        .emission_strength = make_map_range(g, u0.a, 0, 1, 0.0f, 0.0f, true, "LINEAR"),
        .ao_channel = hb.a,
    };
}

[[nodiscard]] EnvEvalOutputs build_plaster_eval(
    ShaderGraph &g, const EnvCraftMaterialParams &p, bool disable_micro) {
    const auto uv = build_mesh_uv(g);
    const auto obj_p = build_object_pos_yup(g);
    const auto ha = sample_env_atlas(g, uv, p.hist_a_image_id, "PlasterHistA");
    const auto hb = sample_env_atlas(g, uv, p.hist_b_image_id, "PlasterHistB");

    const auto u0 = sample_uniform_texel(g, p.uniform_image_id, 0u); // plaster base,   a=rough_a
    const auto u1 = sample_uniform_texel(g, p.uniform_image_id, 1u); // plaster warm2,  a=rough_b
    const auto u2 = sample_uniform_texel(g, p.uniform_image_id, 2u); // repair patch
    const auto u3 = sample_uniform_texel(g, p.uniform_image_id, 3u); // damp base dust, a=specular
    const auto u4 = sample_uniform_texel(g, p.uniform_image_id, 4u); // corner dust,    a=history_enable
    const auto u6 = sample_uniform_texel(g, p.uniform_image_id, 6u); // kiln soot wall
    const auto u7 = sample_uniform_texel(g, p.uniform_image_id, 7u); // b=bump_str, a=bump_dist/0.02

    const auto hist_en = u4.a;
    const auto bump_str = u7.b;
    const auto bump_dist = decode_uniform_range(g, u7.a, 0.0f, 0.02f);

    const auto sand_n = make_noise_const(g, obj_p.vec, 38.0f, 5.0f, 0.70f, 0.10f);
    const auto mac_n = make_noise_const(g, obj_p.vec, 2.4f, 4.0f, 0.58f, 0.22f);

    auto col = make_dyn_mix_color(g, mac_n, u1.color, u0.color);

    const auto trowel_h = make_math_bin(g, node_type::multiply_float,
                                        make_map_range(g, ha.r, 0.0f, 1.0f, -0.5f, 0.5f, true, "LINEAR"),
                                        hist_en);
    const auto patch_m = make_math_bin(g, node_type::multiply_float, ha.g, hist_en);
    const auto damp_m = make_math_bin(g, node_type::multiply_float, ha.b, hist_en);
    const auto soot_m = make_math_bin(g, node_type::multiply_float, ha.a, hist_en);
    const auto crack_m = make_math_bin(g, node_type::multiply_float, hb.g, hist_en);
    const auto corner_m = make_math_bin(g, node_type::multiply_float, hb.b, hist_en);

    col = make_dyn_mix_color(g, make_math_const_b(g, node_type::multiply_float, patch_m, 0.78f), col, u2.color);
    col = make_dyn_mix_color(g, make_math_const_b(g, node_type::multiply_float, damp_m, 0.62f), col, u3.color);
    col = make_dyn_mix_color(g, make_math_const_b(g, node_type::multiply_float, corner_m, 0.58f), col, u4.color);
    col = make_dyn_mix_color(g, make_math_const_b(g, node_type::multiply_float, crack_m, 0.55f), col, make_const_color(g, {0.06f, 0.05f, 0.042f}));
    col = make_dyn_mix_color(g, make_math_const_b(g, node_type::multiply_float, soot_m, 0.90f), col, u6.color);

    auto rough = make_clamp01(g, make_math_bin(
        g, node_type::add_float,
        make_dyn_lerp_float(g, soot_m, u0.a, make_map_range(g, soot_m, 0, 1, 0.97f, 0.97f, true, "LINEAR")),
        make_map_range(g, hb.r, 0.0f, 1.0f, -0.05f, 0.05f, true, "LINEAR")));

    const auto spec = make_math_bin(g, node_type::multiply_float, u3.a,
                                    make_map_range(g, soot_m, 0.0f, 1.0f, 1.0f, 0.30f, true, "LINEAR"));

    const auto h_tot = make_math_bin(
        g, node_type::add_float,
        make_math_bin(g, node_type::add_float,
                      make_math_const_b(g, node_type::multiply_float, trowel_h, 1.40f),
                      make_math_const_b(g, node_type::multiply_float, sand_n, 0.42f)),
        make_math_const_b(g, node_type::multiply_float, crack_m, -1.50f));
    const auto nrm = make_env_bump(g, h_tot, bump_str, bump_dist, disable_micro);

    return {
        .base_color = col,
        .roughness = rough,
        .specular = spec,
        .coat_weight = make_map_range(g, u0.a, 0, 1, 0.0f, 0.0f, true, "LINEAR"),
        .coat_roughness = make_map_range(g, u0.a, 0, 1, 0.40f, 0.40f, true, "LINEAR"),
        .metallic = make_map_range(g, u0.a, 0, 1, 0.0f, 0.0f, true, "LINEAR"),
        .normal = nrm,
        .emission_color = make_const_color(g, {0.0f, 0.0f, 0.0f}),
        .emission_strength = make_map_range(g, u0.a, 0, 1, 0.0f, 0.0f, true, "LINEAR"),
        .ao_channel = hb.a,
    };
}

[[nodiscard]] EnvEvalOutputs build_ember_eval(
    ShaderGraph &g, const EnvCraftMaterialParams &p, bool disable_micro, bool disable_emission) {
    const auto uv = build_mesh_uv(g);
    const auto obj_p = build_object_pos_yup(g);
    const auto ha = sample_env_atlas(g, uv, p.hist_a_image_id, "EmberHistA");
    const auto hb = sample_env_atlas(g, uv, p.hist_b_image_id, "EmberHistB");

    const auto u0 = sample_uniform_texel(g, p.uniform_image_id, 0u); // hot orange-red, a=rough
    const auto u1 = sample_uniform_texel(g, p.uniform_image_id, 1u); // deep red-coal,  a=emission_str/32
    const auto u4 = sample_uniform_texel(g, p.uniform_image_id, 4u); // pale wood ash crust
    const auto u7 = sample_uniform_texel(g, p.uniform_image_id, 7u); // b=bump_str, a=bump_dist/0.02

    const auto crack_n = make_noise_const(g, obj_p.vec, 48.0f, 4.0f, 0.72f, 0.35f);
    // ha.r = ember crevice heat mask (0 on outer char / ash, 1 deep inside charcoal fissures!)
    // ha.g = pale powdery wood-ash crust on charcoal top edges
    const auto heat_m = make_clamp01(g, make_math_bin(
        g, node_type::multiply_float, ha.r,
        make_map_range(g, crack_n, 0.22f, 0.78f, 0.35f, 1.35f, true, "SMOOTHSTEP")));

    auto col = make_dyn_mix_color(g, ha.g, make_const_color(g, {0.020f, 0.017f, 0.015f}), u4.color);
    const auto em_col = make_dyn_mix_color(g, heat_m, u1.color, u0.color);
    const auto em_base = decode_uniform_range(g, u1.a, 0.0f, 32.0f);
    const auto em_str = disable_emission
        ? make_map_range(g, u1.a, 0, 1, 0.0f, 0.0f, true, "LINEAR")
        : make_math_bin(g, node_type::multiply_float, heat_m, em_base);

    const auto nrm = make_env_bump(g, crack_n, u7.b, decode_uniform_range(g, u7.a, 0.0f, 0.02f), disable_micro);
    return {
        .base_color = col,
        .roughness = u0.a,
        .specular = make_map_range(g, u0.a, 0, 1, 0.12f, 0.12f, true, "LINEAR"),
        .coat_weight = make_map_range(g, u0.a, 0, 1, 0.0f, 0.0f, true, "LINEAR"),
        .coat_roughness = make_map_range(g, u0.a, 0, 1, 0.40f, 0.40f, true, "LINEAR"),
        .metallic = make_map_range(g, u0.a, 0, 1, 0.0f, 0.0f, true, "LINEAR"),
        .normal = nrm,
        .emission_color = em_col,
        .emission_strength = em_str,
        .ao_channel = hb.a,
    };
}

[[nodiscard]] EnvEvalOutputs build_simple_craft_eval(
    ShaderGraph &g, const EnvCraftMaterialParams &p, bool disable_micro) {
    // Consolidated uniform-strip graph for blue roof tiles, bamboo, bisque stage hats,
    // glaze chips, mountains, and calibration spheres -> ONE SVM unique group!
    const auto obj_p = build_object_pos_yup(g);
    const auto u0 = sample_uniform_texel(g, p.uniform_image_id, 0u); // color_a, a=rough_a
    const auto u1 = sample_uniform_texel(g, p.uniform_image_id, 1u); // color_b, a=rough_b
    const auto u2 = sample_uniform_texel(g, p.uniform_image_id, 2u); // color_c (patina)
    const auto u3 = sample_uniform_texel(g, p.uniform_image_id, 3u); // a=specular
    const auto u7 = sample_uniform_texel(g, p.uniform_image_id, 7u); // r=ring_freq/64, g=detail/128, b=bump_str, a=bump_dist/0.02
    const auto u8 = sample_uniform_texel(g, p.uniform_image_id, 8u); // g=coat_w, b=coat_r, a=metallic

    const auto n_scale = decode_uniform_range(g, u7.r, 0.0f, 64.0f);
    const auto mott = make_noise(g, obj_p.vec, n_scale, 4.0f, 0.62f, 0.14f);
    auto col = make_dyn_mix_color(g, mott, u1.color, u0.color);
    const auto nrm = make_env_bump(g, mott, u7.b, decode_uniform_range(g, u7.a, 0.0f, 0.02f), disable_micro);

    return {
        .base_color = col,
        .roughness = u0.a,
        .specular = u3.a,
        .coat_weight = u8.g,
        .coat_roughness = u8.b,
        .metallic = u8.a,
        .normal = nrm,
        .emission_color = make_const_color(g, {0.0f, 0.0f, 0.0f}),
        .emission_strength = make_map_range(g, u0.a, 0, 1, 0.0f, 0.0f, true, "LINEAR"),
        .ao_channel = make_map_range(g, u0.a, 0, 1, 1.0f, 1.0f, true, "LINEAR"),
    };
}

[[nodiscard]] EnvEvalOutputs evaluate_env_family(
    ShaderGraph &g, const EnvCraftMaterialParams &p, bool disable_micro, bool disable_emission) {
    if (p.archetype == "MAT_ENV_TIMBER_LACQUER") {
        return build_timber_eval(g, p, disable_micro);
    }
    if (p.archetype == "MAT_ENV_KILN_MASONRY") {
        return build_masonry_eval(g, p, disable_micro);
    }
    if (p.archetype == "MAT_ENV_LIME_PLASTER") {
        return build_plaster_eval(g, p, disable_micro);
    }
    if (p.archetype == "MAT_ENV_KILN_EMBER") {
        return build_ember_eval(g, p, disable_micro, disable_emission);
    }
    return build_simple_craft_eval(g, p, disable_micro);
}

} // namespace

bool is_env_craft_archetype(const std::string &archetype) noexcept {
    return archetype == "MAT_ENV_TIMBER_LACQUER" ||
           archetype == "MAT_ENV_KILN_MASONRY" ||
           archetype == "MAT_ENV_LIME_PLASTER" ||
           archetype == "MAT_ENV_KILN_EMBER" ||
           archetype == "MAT_ENV_SIMPLE_CRAFT";
}

scene::ImageDesc make_neutral_env_atlas_image_desc(
    const std::string &name, Vec3f rgb, float alpha) {
    MaterialUniformStrip strip;
    for (std::uint32_t i = 0u; i < kMaterialUniformStripWidth; ++i) {
        strip.set_rgb_a(i, rgb, alpha);
    }
    return make_uniform_strip_image_desc(name, strip);
}

MaterialUniformStrip pack_env_craft_uniforms(const EnvCraftMaterialParams &p) {
    MaterialUniformStrip s;
    const bool is_ember = (p.archetype == "MAT_ENV_KILN_EMBER");
    s.set_rgb_a(0u, p.color_a, pack_u01(p.roughness_a));
    s.set_rgb_a(1u, p.color_b, is_ember ? pack_range(p.emission_strength, 0.0f, 32.0f) : pack_u01(p.roughness_b));
    s.set_rgb_a(2u, p.color_c, pack_u01(p.roughness_burnish));
    s.set_rgb_a(3u, p.color_d, pack_u01(p.specular_ior_level));
    s.set_rgb_a(4u, p.color_e, pack_u01(p.history_enable));
    s.set_rgb_a(5u, p.color_f, pack_u01(p.end_grain_strength));
    s.set_rgb_a(6u, p.color_g, pack_range(p.grain_axis, 0.0f, 2.0f));
    s.set_texel(7u,
        pack_range(p.ring_freq, 0.0f, 64.0f),
        pack_range(p.detail_scale, 0.0f, 128.0f),
        pack_u01(p.bump_strength),
        pack_range(p.bump_distance_m, 0.0f, 0.02f));
    s.set_texel(8u,
        pack_range(p.groove_depth_m, 0.0f, 0.02f),
        pack_u01(p.coat_weight),
        pack_u01(p.coat_roughness),
        pack_u01(p.metallic));
    return s;
}

ShaderGraph build_env_craft_material_graph(
    const EnvCraftMaterialParams &p,
    bool disable_micro_normals,
    bool disable_emission) {
    ShaderGraph g;
    const auto ev = evaluate_env_family(g, p, disable_micro_normals, disable_emission);
    const auto bsdf = g.add_node(node_type::principled_bsdf, "EnvPrincipled");
    check(g.connect(ev.base_color, bsdf, "BaseColor") &&
              g.connect(ev.metallic, bsdf, "Metallic") &&
              g.connect(ev.roughness, bsdf, "Roughness") &&
              g.set_input(bsdf, "DiffuseRoughness", SocketValue::floating(0.55f)) &&
              g.set_input(bsdf, "IOR", SocketValue::floating(1.50f)) &&
              g.connect(ev.specular, bsdf, "SpecularIORLevel") &&
              g.connect(ev.coat_weight, bsdf, "CoatWeight") &&
              g.connect(ev.coat_roughness, bsdf, "CoatRoughness") &&
              g.connect(ev.normal, bsdf, "Normal"),
          "env_principled");
    if (p.archetype == "MAT_ENV_KILN_EMBER" && !disable_emission) {
        check(g.connect(ev.emission_color, bsdf, "EmissionColor") &&
                  g.connect(ev.emission_strength, bsdf, "EmissionStrength"),
              "env_ember_em");
    }
    g.set_root(ShaderDomain::surface, OutputRef{bsdf, "Closure"});
    return g;
}

ShaderGraph build_env_readback_graph(
    const EnvCraftMaterialParams &p,
    const std::string &mode,
    bool disable_micro_normals) {
    ShaderGraph g;
    const auto em = g.add_node(node_type::emission, "EnvReadbackEm");
    if (mode == "mat_id") {
        return build_mat_id_graph(p.mat_family_id, p.mat_object_tag);
    }
    if (mode == "env_readback_a_rgb" || mode == "env_readback_a_alpha" ||
        mode == "env_readback_b_rgb" || mode == "env_readback_b_alpha") {
        const auto uv = build_mesh_uv(g);
        const bool is_a = (mode == "env_readback_a_rgb" || mode == "env_readback_a_alpha");
        const bool is_alpha = (mode == "env_readback_a_alpha" || mode == "env_readback_b_alpha");
        const auto s = sample_env_atlas(g, uv, is_a ? p.hist_a_image_id : p.hist_b_image_id, "ReadbackTex");
        if (is_alpha) {
            const auto comb = g.add_node(node_type::combine_color, "ReadbackA");
            check(g.set_property(comb, "Mode", SocketValue::string("RGB")) &&
                      g.connect(s.a, comb, "R") &&
                      g.connect(s.a, comb, "G") &&
                      g.connect(s.a, comb, "B") &&
                      g.connect({comb, "Color"}, em, "Color") &&
                      g.set_input(em, "Strength", SocketValue::floating(1.0f)),
                  "rb_alpha");
        } else {
            check(g.connect(s.color, em, "Color") &&
                      g.set_input(em, "Strength", SocketValue::floating(1.0f)),
                  "rb_rgb");
        }
        g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
        return g;
    }

    const auto ev = evaluate_env_family(g, p, disable_micro_normals, true);
    if (mode == "env_albedo") {
        check(g.connect(ev.base_color, em, "Color") &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "rb_albedo");
    } else if (mode == "env_roughness") {
        const auto comb = g.add_node(node_type::combine_color, "RBRough");
        check(g.set_property(comb, "Mode", SocketValue::string("RGB")) &&
                  g.connect(ev.roughness, comb, "R") &&
                  g.connect(ev.coat_roughness, comb, "G") &&
                  g.connect(ev.coat_weight, comb, "B") &&
                  g.connect({comb, "Color"}, em, "Color") &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "rb_rough");
    } else if (mode == "env_ao") {
        const auto comb = g.add_node(node_type::combine_color, "RBAO");
        check(g.set_property(comb, "Mode", SocketValue::string("RGB")) &&
                  g.connect(ev.ao_channel, comb, "R") &&
                  g.connect(ev.ao_channel, comb, "G") &&
                  g.connect(ev.ao_channel, comb, "B") &&
                  g.connect({comb, "Color"}, em, "Color") &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "rb_ao");
    } else {
        // env_normal: convert Psycles Z-up world normal -> HF Y-up normal: (Nx, Nz, -Ny), remap to [0, 1]
        const auto n2v = g.add_node(node_type::normal_to_vector, "RBNN2V");
        const auto v2c = g.add_node(node_type::vector_to_color, "RBNV2C");
        const auto sep = g.add_node(node_type::separate_xyz, "RBNSep");
        const auto comb = g.add_node(node_type::combine_color, "RBNComb");
        check(g.connect(ev.normal, n2v, "Normal") &&
                  g.connect({n2v, "Vector"}, v2c, "Vector") &&
                  g.connect({v2c, "Color"}, sep, "Vector") &&
                  g.set_property(comb, "Mode", SocketValue::string("RGB")) &&
                  g.connect(make_map_range(g, {sep, "X"}, -1.0f, 1.0f, 0.0f, 1.0f, true, "LINEAR"), comb, "R") &&
                  g.connect(make_map_range(g, {sep, "Z"}, -1.0f, 1.0f, 0.0f, 1.0f, true, "LINEAR"), comb, "G") &&
                  g.connect(make_map_range(g, {sep, "Y"}, 1.0f, -1.0f, 0.0f, 1.0f, true, "LINEAR"), comb, "B") &&
                  g.connect({comb, "Color"}, em, "Color") &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "rb_normal");
    }
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    return g;
}

ShaderGraph build_step_a_clay042_graph(bool keep_emission, const EnvCraftMaterialParams *ember_params) {
    if (keep_emission && ember_params != nullptr) {
        return build_env_craft_material_graph(*ember_params, true, false);
    }
    ShaderGraph g;
    const auto bsdf = g.add_node(node_type::principled_bsdf, "StepAClay042");
    check(g.set_input(bsdf, "BaseColor", SocketValue::color({0.42f, 0.42f, 0.42f})) &&
              g.set_input(bsdf, "Metallic", SocketValue::floating(0.0f)) &&
              g.set_input(bsdf, "Roughness", SocketValue::floating(1.0f)) &&
              g.set_input(bsdf, "DiffuseRoughness", SocketValue::floating(0.0f)) &&
              g.set_input(bsdf, "SpecularIORLevel", SocketValue::floating(0.0f)) &&
              g.set_input(bsdf, "CoatWeight", SocketValue::floating(0.0f)),
          "step_a_clay042");
    g.set_root(ShaderDomain::surface, OutputRef{bsdf, "Closure"});
    return g;
}

ShaderGraph build_mat_id_graph(float family_id, float object_tag) {
    ShaderGraph g;
    const auto em = g.add_node(node_type::emission, "MatIdEm");
    check(g.set_input(em, "Color", SocketValue::color({family_id / 8.0f, object_tag / 16.0f, 1.0f})) &&
              g.set_input(em, "Strength", SocketValue::floating(1.0f)),
          "mat_id_em");
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    return g;
}

} // namespace psycles::apps::hf
