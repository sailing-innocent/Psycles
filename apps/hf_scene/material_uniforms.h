#pragma once

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/core/math.h>
#include <psycles/scene/scene.h>
#include <psycles/scene/shader_graph.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace psycles::apps::hf {

// Fixed-width 32x1 RGBA16-UNORM uniform strip decoded by Psycles into exact
// float32 RGBA (`PixelStorage::FLOAT4`, `ImageColorSpace::data`,
// `ImageAlphaType::channel_packed`) with ZERO core Psycles changes.
// Slot 31 carries a fixed non-gray, non-opaque sentinel `(1.0, 0.5, 0.25, 0.5)`
// so `images_upload.cpp` never compacts the texture to FLOAT1/FLOAT2, guaranteeing
// identical GPU storage layout and 100% invariant SPIR-V across any scalar edit.
inline constexpr std::uint32_t kMaterialUniformStripWidth = 64u;
inline constexpr std::uint32_t kMaterialUniformSentinelSlot = 63u;

struct MaterialUniformStrip {
    std::array<std::array<float, 4u>, kMaterialUniformStripWidth> texels{};

    MaterialUniformStrip() noexcept {
        for (auto &t : texels) { t = {0.0f, 0.0f, 0.0f, 0.0f}; }
        texels[kMaterialUniformSentinelSlot] = {1.0f, 0.5f, 0.25f, 0.5f};
    }

    void set_texel(std::uint32_t slot, float r, float g, float b, float a) noexcept {
        texels[slot] = {r, g, b, a};
    }

    void set_rgb_a(std::uint32_t slot, Vec3f rgb, float a) noexcept {
        texels[slot] = {rgb.x, rgb.y, rgb.z, a};
    }
};

[[nodiscard]] inline float pack_u01(float v) noexcept {
    return std::clamp(v, 0.0f, 1.0f);
}

[[nodiscard]] inline float pack_range(float v, float lo, float hi) noexcept {
    if (hi <= lo) { return 0.0f; }
    return std::clamp((v - lo) / (hi - lo), 0.0f, 1.0f);
}

namespace detail {

[[nodiscard]] inline std::uint32_t crc32_png(std::span<const std::uint8_t> data) noexcept {
    std::uint32_t crc = 0xFFFFFFFFu;
    for (std::uint8_t byte : data) {
        crc ^= static_cast<std::uint32_t>(byte);
        for (int b = 0; b < 8; ++b) {
            const std::uint32_t mask = -(crc & 1u);
            crc = (crc >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

inline void push_be16(std::vector<std::uint8_t> &out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>((v >> 8u) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
}

inline void push_be32(std::vector<std::uint8_t> &out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>((v >> 24u) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 16u) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8u) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
}

inline void push_png_chunk(
    std::vector<std::uint8_t> &out, const char type[4],
    std::span<const std::uint8_t> payload) {
    push_be32(out, static_cast<std::uint32_t>(payload.size()));
    const std::size_t crc_start = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), payload.begin(), payload.end());
    const std::uint32_t crc = crc32_png(
        std::span<const std::uint8_t>{out.data() + crc_start, out.size() - crc_start});
    push_be32(out, crc);
}

} // namespace detail

// Encode a 32x1 RGBA16-UNORM uncompressed PNG in memory (zero external deps,
// natively decoded to float32 RGBA by both stb_image and OpenImageIO).
[[nodiscard]] inline std::vector<std::uint8_t> encode_uniform_strip_png16(
    const MaterialUniformStrip &strip) {
    constexpr std::uint32_t w = kMaterialUniformStripWidth;
    constexpr std::uint32_t h = 1u;

    // Raw PNG scanline: filter_byte(0) + w * 4 * 2 bytes (big-endian uint16)
    std::vector<std::uint8_t> raw;
    raw.reserve(1u + w * 8u);
    raw.push_back(0u);
    for (std::uint32_t i = 0u; i < w; ++i) {
        for (std::uint32_t c = 0u; c < 4u; ++c) {
            const float clamped = std::clamp(strip.texels[i][c], 0.0f, 1.0f);
            const auto q = static_cast<std::uint16_t>(std::lround(clamped * 65535.0f));
            detail::push_be16(raw, q);
        }
    }

    // Zlib wrapper with single uncompressed DEFLATE stored block (BFINAL=1, BTYPE=00)
    std::vector<std::uint8_t> zlib;
    zlib.reserve(2u + 5u + raw.size() + 4u);
    zlib.push_back(0x78u);
    zlib.push_back(0x01u);
    zlib.push_back(0x01u);
    const auto len = static_cast<std::uint16_t>(raw.size());
    const auto nlen = static_cast<std::uint16_t>(~len);
    zlib.push_back(static_cast<std::uint8_t>(len & 0xFFu));
    zlib.push_back(static_cast<std::uint8_t>((len >> 8u) & 0xFFu));
    zlib.push_back(static_cast<std::uint8_t>(nlen & 0xFFu));
    zlib.push_back(static_cast<std::uint8_t>((nlen >> 8u) & 0xFFu));
    zlib.insert(zlib.end(), raw.begin(), raw.end());

    // Adler-32 over raw scanline bytes
    std::uint32_t s1 = 1u;
    std::uint32_t s2 = 0u;
    for (std::uint8_t b : raw) {
        s1 = (s1 + b) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    detail::push_be32(zlib, (s2 << 16u) | s1);

    std::vector<std::uint8_t> png;
    png.reserve(64u + zlib.size());
    static constexpr std::array<std::uint8_t, 8u> kSig{
        0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    png.insert(png.end(), kSig.begin(), kSig.end());

    std::vector<std::uint8_t> ihdr;
    ihdr.reserve(13u);
    detail::push_be32(ihdr, w);
    detail::push_be32(ihdr, h);
    ihdr.push_back(16u); // bit depth = 16
    ihdr.push_back(6u);  // color type = RGBA
    ihdr.push_back(0u);  // compression = deflate
    ihdr.push_back(0u);  // filter = standard
    ihdr.push_back(0u);  // interlace = none
    detail::push_png_chunk(png, "IHDR", ihdr);
    detail::push_png_chunk(png, "IDAT", zlib);
    detail::push_png_chunk(png, "IEND", {});
    return png;
}

[[nodiscard]] inline scene::ImageDesc make_uniform_strip_image_desc(
    const std::string &name, const MaterialUniformStrip &strip) {
    scene::ImageDesc desc{};
    desc.name = name + "_uniforms.png";
    desc.source_format = "png";
    desc.color_space = scene::ImageColorSpace::data;
    desc.alpha_type = scene::ImageAlphaType::channel_packed;
    desc.encoded_data = encode_uniform_strip_png16(strip);
    desc.first_row_at_v_zero = true;
    return desc;
}

// ShaderGraph helpers for reading point-sampled float32 RGBA slots from a uniform strip.
struct SampledUniformTexel {
    scene::OutputRef color;
    scene::OutputRef r;
    scene::OutputRef g;
    scene::OutputRef b;
    scene::OutputRef a;
};

[[nodiscard]] inline SampledUniformTexel sample_uniform_texel(
    scene::ShaderGraph &g, std::uint64_t uniform_image_id, std::uint32_t slot) {
    using namespace psycles::compiler;
    using namespace psycles::scene;
    const float u = (static_cast<float>(slot) + 0.5f) /
                    static_cast<float>(kMaterialUniformStripWidth);
    const auto uv = g.add_node(node_type::combine_xyz, "UniUV");
    const auto img = g.add_node(node_type::image_texture, "UniTex");
    const auto sep = g.add_node(node_type::separate_color, "UniSep");
    const bool ok =
        g.set_input(uv, "X", SocketValue::floating(u)) &&
        g.set_input(uv, "Y", SocketValue::floating(0.5f)) &&
        g.set_input(uv, "Z", SocketValue::floating(0.0f)) &&
        g.connect({uv, "Vector"}, img, "Vector") &&
        g.set_property(img, "Image", SocketValue::unsigned_integer(uniform_image_id)) &&
        g.set_property(img, "Interpolation", SocketValue::string("Closest")) &&
        g.set_property(img, "Extension", SocketValue::string("EXTEND")) &&
        g.set_property(img, "Projection", SocketValue::string("FLAT")) &&
        g.set_property(img, "ProjectionBlend", SocketValue::floating(0.0f)) &&
        g.set_property(img, "ColorSpace", SocketValue::string("Non-Color")) &&
        g.set_property(img, "UnassociateAlpha", SocketValue::boolean(false)) &&
        g.set_property(sep, "Mode", SocketValue::string("RGB")) &&
        g.connect({img, "Color"}, sep, "Color");
    if (!ok) {
        throw std::runtime_error{"Failed building ShaderGraph uniform texel sampler"};
    }
    return {
        .color = {img, "Color"},
        .r = {sep, "R"},
        .g = {sep, "G"},
        .b = {sep, "B"},
        .a = {img, "Alpha"}};
}

[[nodiscard]] inline scene::OutputRef decode_uniform_range(
    scene::ShaderGraph &g, scene::OutputRef raw01, float lo, float hi) {
    using namespace psycles::compiler;
    using namespace psycles::scene;
    if (lo == 0.0f && hi == 1.0f) { return raw01; }
    const auto sc = g.add_node(node_type::multiply_float, "UniScale");
    if (!g.connect(raw01, sc, "A") ||
        !g.set_input(sc, "B", SocketValue::floating(hi - lo))) {
        throw std::runtime_error{"Failed decode_uniform_range scale"};
    }
    if (lo == 0.0f) { return {sc, "Value"}; }
    const auto ad = g.add_node(node_type::add_float, "UniBias");
    if (!g.connect({sc, "Value"}, ad, "A") ||
        !g.set_input(ad, "B", SocketValue::floating(lo))) {
        throw std::runtime_error{"Failed decode_uniform_range bias"};
    }
    return {ad, "Value"};
}

[[nodiscard]] inline scene::OutputRef make_dyn_lerp_float(
    scene::ShaderGraph &g, scene::OutputRef t01,
    scene::OutputRef lo, scene::OutputRef hi) {
    using namespace psycles::compiler;
    using namespace psycles::scene;
    const auto diff = g.add_node(node_type::subtract_float, "DynLerpDiff");
    const auto mul = g.add_node(node_type::multiply_float, "DynLerpMul");
    const auto add = g.add_node(node_type::add_float, "DynLerpAdd");
    if (!g.connect(hi, diff, "A") || !g.connect(lo, diff, "B") ||
        !g.connect(t01, mul, "A") || !g.connect({diff, "Value"}, mul, "B") ||
        !g.connect(lo, add, "A") || !g.connect({mul, "Value"}, add, "B")) {
        throw std::runtime_error{"Failed make_dyn_lerp_float"};
    }
    return {add, "Value"};
}

[[nodiscard]] inline scene::OutputRef make_dyn_mix_color(
    scene::ShaderGraph &g, scene::OutputRef factor,
    scene::OutputRef a, scene::OutputRef b) {
    using namespace psycles::compiler;
    using namespace psycles::scene;
    const auto n = g.add_node(node_type::mix_color, "DynMixColor");
    if (!g.set_property(n, "BlendMode", SocketValue::string("MIX")) ||
        !g.set_property(n, "ClampFactor", SocketValue::boolean(true)) ||
        !g.set_property(n, "ClampResult", SocketValue::boolean(true)) ||
        !g.connect(factor, n, "Factor") ||
        !g.connect(a, n, "A") ||
        !g.connect(b, n, "B")) {
        throw std::runtime_error{"Failed make_dyn_mix_color"};
    }
    return {n, "Color"};
}

} // namespace psycles::apps::hf
