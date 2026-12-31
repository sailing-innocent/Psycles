#pragma once

#include "material_uniforms.h"

#include <psycles/core/math.h>
#include <psycles/scene/shader_graph.h>

#include <cstdint>
#include <string>

namespace psycles::apps::hf {

// Spike 08 Environmental Craft material parameters (shared 1:1 with Godot Forward+).
// All per-material scalars pack into MaterialUniformStrip so every instance of a family
// compiles into ONE single Cycles SVM unique group (keeping unique_jit_weight < 9,000!).
struct EnvCraftMaterialParams {
    std::string name;
    std::string archetype; // MAT_ENV_TIMBER_LACQUER | MAT_ENV_KILN_MASONRY | MAT_ENV_LIME_PLASTER | MAT_ENV_KILN_EMBER | MAT_ENV_SIMPLE_CRAFT

    // Core colors (Linear Rec.709)
    Vec3f color_a{0.15f, 0.07f, 0.03f};     // Primary (lacquer light / brick light / plaster base / ember hot / prop base)
    Vec3f color_b{0.08f, 0.035f, 0.015f};   // Secondary (lacquer dark / brick dark / plaster warm / ember deep / prop dark)
    Vec3f color_c{0.24f, 0.145f, 0.068f};   // Exposed bare elm / new replacement brick / repair patch / patinated edge
    Vec3f color_d{0.15f, 0.082f, 0.036f};   // Bare elm dark ring / vitrified thermal brick / damp base plaster
    Vec3f color_e{0.56f, 0.50f, 0.41f};     // Clay & glaze powder / mortar patch / ash dust
    Vec3f color_f{0.34f, 0.24f, 0.14f};     // Water-haze & sun-bleach / soot velvet / scorch tint
    Vec3f color_g{0.11f, 0.065f, 0.025f};   // Tea/oil stain / soot plume / dark crevice

    // Physical PBR scalars
    float roughness_a{0.62f};               // Aged lacquer / brick / plaster base roughness
    float roughness_b{0.56f};               // Bare wood / vitrified brick / patch roughness
    float roughness_burnish{0.25f};         // Burnished palm-oil wear target roughness
    float metallic{0.0f};
    float specular_ior_level{0.32f};
    float coat_weight{0.0f};
    float coat_roughness{0.18f};
    float emission_strength{0.0f};          // Only non-zero for MAT_ENV_KILN_EMBER

    // Micro-geometry & procedural substance parameters
    float grain_axis{0.0f};                 // 0=X, 1=Y, 2=Z fiber axis (for timber end-grain & rings)
    float ring_freq{18.0f};                 // Annual ring / noise spatial frequency
    float detail_scale{42.0f};              // Fine fiber / sand grit scale
    float bump_strength{0.28f};             // Overall micro-normal weight (0 in Step B flat_mat!)
    float bump_distance_m{0.0022f};         // Real physical height scale (m)
    float groove_depth_m{0.0018f};          // Cut groove / heat crack physical depth (m)
    float end_grain_strength{1.0f};         // 1.0 on timber, 0.0 on isotropic materials
    float history_enable{1.0f};             // 1.0 = full S8_Env, 0.0 = S8_NoHist ablation!
    float simple_subkind{0.0f};             // For MAT_ENV_SIMPLE_CRAFT: 0=matte/stone, 1=wood/bamboo, 2=glaze/tile, 3=calib

    // Twin Linear RGBA8 UNORM History Atlases (0 = unused, falls back to neutral 1x1 sentinel)
    std::uint64_t hist_a_image_id{0u};
    std::uint64_t hist_b_image_id{0u};
    std::uint64_t uniform_image_id{0u};

    // Material family ID for §5.3 eroded 4-material mask output
    // 1=ceramic, 2=elm_timber, 3=kiln_brick, 4=lime_plaster, 5=ember, 6=other_prop, 7=exterior
    float mat_family_id{6.0f};
    float mat_object_tag{1.0f};
};

[[nodiscard]] bool is_env_craft_archetype(const std::string &archetype) noexcept;

// Create a 1x1 neutral Linear RGBA8 PNG sentinel so every uniform-driven env shader has identical image bindings.
[[nodiscard]] scene::ImageDesc make_neutral_env_atlas_image_desc(
    const std::string &name, Vec3f rgb, float alpha);

[[nodiscard]] MaterialUniformStrip pack_env_craft_uniforms(const EnvCraftMaterialParams &p);

// Main consolidated SVM shader graphs (1 unique group per family!).
[[nodiscard]] scene::ShaderGraph build_env_craft_material_graph(
    const EnvCraftMaterialParams &p,
    bool disable_micro_normals = false,
    bool disable_emission = false);

// §3.3.5 Dual-backend unlit readback & AOV inspection shaders:
//   mode in {"env_readback_a_rgb", "env_readback_a_alpha", "env_readback_b_rgb", "env_readback_b_alpha",
//            "env_albedo", "env_roughness", "env_normal", "env_ao", "mat_id"}
[[nodiscard]] scene::ShaderGraph build_env_readback_graph(
    const EnvCraftMaterialParams &p,
    const std::string &mode,
    bool disable_micro_normals = false);

// §5.3 Step A pure 0.42 linear diffuse grey clay (with optional kept emission).
[[nodiscard]] scene::ShaderGraph build_step_a_clay042_graph(
    bool keep_emission,
    const EnvCraftMaterialParams *ember_params = nullptr);

// §5.3 Material-ID diagnostic graph for any material (hero or env).
[[nodiscard]] scene::ShaderGraph build_mat_id_graph(float family_id, float object_tag);

} // namespace psycles::apps::hf
