#pragma once

#include <psycles/core/math.h>
#include <yyjson.h>

#include <cctype>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

namespace psycles::apps::hf {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kDeg2Rad = kPi / 180.0f;

// --- Math helpers (HF Y-up -> Psycles Z-up via rigid Rx(+90 deg)) ---

[[nodiscard]] inline Vec3f yup_to_zup(Vec3f p) noexcept {
    return {p.x, -p.z, p.y};
}

[[nodiscard]] inline Vec3f sub3(Vec3f a, Vec3f b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

[[nodiscard]] inline Vec3f cross3(Vec3f a, Vec3f b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

[[nodiscard]] inline float dot3(Vec3f a, Vec3f b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

[[nodiscard]] inline Vec3f norm3(Vec3f v) noexcept {
    const float l = std::sqrt(dot3(v, v));
    return l > 1.0e-12f ? Vec3f{v.x / l, v.y / l, v.z / l} : Vec3f{0.0f, 0.0f, 1.0f};
}

[[nodiscard]] inline Mat4f mul_mat4(const Mat4f &a, const Mat4f &b) noexcept {
    Mat4f out{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) {
                s += a.elements[k * 4 + row] * b.elements[col * 4 + k];
            }
            out.elements[col * 4 + row] = s;
        }
    }
    return out;
}

[[nodiscard]] inline Mat4f make_yup_to_zup_mat4() noexcept {
    Mat4f m{};
    for (auto &e : m.elements) { e = 0.0f; }
    // col0 = (1, 0, 0, 0), col1 = (0, 0, 1, 0), col2 = (0, -1, 0, 0), col3 = (0, 0, 0, 1)
    m.elements[0u] = 1.0f;
    m.elements[6u] = 1.0f;
    m.elements[9u] = -1.0f;
    m.elements[15u] = 1.0f;
    return m;
}

[[nodiscard]] inline Mat4f make_rot_z_mat4(float rad) noexcept {
    const float c = std::cos(rad);
    const float s = std::sin(rad);
    Mat4f m{};
    for (auto &e : m.elements) { e = 0.0f; }
    m.elements[0u] = c;  m.elements[1u] = s;
    m.elements[4u] = -s; m.elements[5u] = c;
    m.elements[10u] = 1.0f;
    m.elements[15u] = 1.0f;
    return m;
}

// Matches HF hf_scene_manager.cpp `make_mat34_trs`: R = Rz * Ry * Rx, column-major
[[nodiscard]] inline Mat4f make_hf_trs(Vec3f pos, Vec3f rot_deg, Vec3f scale) noexcept {
    const float rx = rot_deg.x * kDeg2Rad;
    const float ry = rot_deg.y * kDeg2Rad;
    const float rz = rot_deg.z * kDeg2Rad;
    const float cx = std::cos(rx), sx = std::sin(rx);
    const float cy = std::cos(ry), sy = std::sin(ry);
    const float cz = std::cos(rz), sz = std::sin(rz);

    Mat4f m{};
    // Row 0
    m.elements[0u] = (cz * cy) * scale.x;
    m.elements[4u] = (cz * sy * sx - sz * cx) * scale.y;
    m.elements[8u] = (cz * sy * cx + sz * sx) * scale.z;
    m.elements[12u] = pos.x;
    // Row 1
    m.elements[1u] = (sz * cy) * scale.x;
    m.elements[5u] = (sz * sy * sx + cz * cx) * scale.y;
    m.elements[9u] = (sz * sy * cx - cz * sx) * scale.z;
    m.elements[13u] = pos.y;
    // Row 2
    m.elements[2u] = (-sy) * scale.x;
    m.elements[6u] = (cy * sx) * scale.y;
    m.elements[10u] = (cy * cx) * scale.z;
    m.elements[14u] = pos.z;
    // Row 3
    m.elements[3u] = 0.0f;
    m.elements[7u] = 0.0f;
    m.elements[11u] = 0.0f;
    m.elements[15u] = 1.0f;
    return m;
}

// Camera-to-world (col0=right, col1=up, col2=-fwd, col3=eye)
[[nodiscard]] inline Mat4f make_camera_transform(Vec3f eye, Vec3f target, Vec3f up_hint) noexcept {
    const Vec3f fwd = norm3(sub3(target, eye));
    Vec3f right = cross3(fwd, up_hint);
    if (dot3(right, right) < 1.0e-8f) {
        right = cross3(fwd, {0.0f, 1.0f, 0.0f});
    }
    right = norm3(right);
    const Vec3f up = cross3(right, fwd);
    Mat4f m{};
    m.elements[0u] = right.x; m.elements[1u] = right.y; m.elements[2u] = right.z; m.elements[3u] = 0.0f;
    m.elements[4u] = up.x;    m.elements[5u] = up.y;    m.elements[6u] = up.z;    m.elements[7u] = 0.0f;
    m.elements[8u] = -fwd.x;  m.elements[9u] = -fwd.y;  m.elements[10u] = -fwd.z; m.elements[11u] = 0.0f;
    m.elements[12u] = eye.x;  m.elements[13u] = eye.y;  m.elements[14u] = eye.z;  m.elements[15u] = 1.0f;
    return m;
}

// Area light transform: emits along -axis_z (col2 = -emit_dir)
[[nodiscard]] inline Mat4f make_area_light_transform(Vec3f pos, Vec3f target) noexcept {
    const Vec3f emit_dir = norm3(sub3(target, pos));
    const Vec3f axis_z{-emit_dir.x, -emit_dir.y, -emit_dir.z};
    Vec3f up_ref = std::fabs(axis_z.z) < 0.92f ? Vec3f{0.0f, 0.0f, 1.0f} : Vec3f{0.0f, 1.0f, 0.0f};
    const Vec3f axis_x = norm3(cross3(up_ref, axis_z));
    const Vec3f axis_y = cross3(axis_z, axis_x);
    Mat4f m{};
    m.elements[0u] = axis_x.x; m.elements[1u] = axis_x.y; m.elements[2u] = axis_x.z; m.elements[3u] = 0.0f;
    m.elements[4u] = axis_y.x; m.elements[5u] = axis_y.y; m.elements[6u] = axis_y.z; m.elements[7u] = 0.0f;
    m.elements[8u] = axis_z.x; m.elements[9u] = axis_z.y; m.elements[10u] = axis_z.z; m.elements[11u] = 0.0f;
    m.elements[12u] = pos.x;   m.elements[13u] = pos.y;   m.elements[14u] = pos.z;   m.elements[15u] = 1.0f;
    return m;
}

// --- Strict yyjson helpers ---

[[nodiscard]] inline std::string upper_ascii(std::string_view s) {
    std::string out{s};
    for (char &c : out) { c = static_cast<char>(std::toupper(static_cast<unsigned char>(c))); }
    return out;
}

[[nodiscard]] inline yyjson_val *req_obj(yyjson_val *parent, const char *key, std::string_view ctx) {
    yyjson_val *v = yyjson_obj_get(parent, key);
    if (!v || !yyjson_is_obj(v)) {
        throw std::runtime_error{std::string{ctx} + ": missing required object field '" + key + "'"};
    }
    return v;
}

[[nodiscard]] inline yyjson_val *req_arr(yyjson_val *parent, const char *key, std::string_view ctx) {
    yyjson_val *v = yyjson_obj_get(parent, key);
    if (!v || !yyjson_is_arr(v)) {
        throw std::runtime_error{std::string{ctx} + ": missing required array field '" + key + "'"};
    }
    return v;
}

[[nodiscard]] inline std::string req_str(yyjson_val *parent, const char *key, std::string_view ctx) {
    yyjson_val *v = yyjson_obj_get(parent, key);
    if (!v || !yyjson_is_str(v)) {
        throw std::runtime_error{std::string{ctx} + ": missing required string field '" + key + "'"};
    }
    return std::string{yyjson_get_str(v)};
}

[[nodiscard]] inline float req_float(yyjson_val *parent, const char *key, std::string_view ctx) {
    yyjson_val *v = yyjson_obj_get(parent, key);
    if (!v || !yyjson_is_num(v)) {
        throw std::runtime_error{std::string{ctx} + ": missing required numeric field '" + key + "'"};
    }
    return static_cast<float>(yyjson_get_num(v));
}

[[nodiscard]] inline float opt_float(yyjson_val *parent, const char *key, float fallback) noexcept {
    yyjson_val *v = parent ? yyjson_obj_get(parent, key) : nullptr;
    return (v && yyjson_is_num(v)) ? static_cast<float>(yyjson_get_num(v)) : fallback;
}

[[nodiscard]] inline int opt_int(yyjson_val *parent, const char *key, int fallback) noexcept {
    yyjson_val *v = parent ? yyjson_obj_get(parent, key) : nullptr;
    return (v && yyjson_is_num(v)) ? static_cast<int>(yyjson_get_num(v)) : fallback;
}

[[nodiscard]] inline bool opt_bool(yyjson_val *parent, const char *key, bool fallback) noexcept {
    yyjson_val *v = parent ? yyjson_obj_get(parent, key) : nullptr;
    return (v && yyjson_is_bool(v)) ? yyjson_get_bool(v) : fallback;
}

[[nodiscard]] inline std::string opt_str(yyjson_val *parent, const char *key, std::string_view fallback = {}) {
    yyjson_val *v = parent ? yyjson_obj_get(parent, key) : nullptr;
    return (v && yyjson_is_str(v)) ? std::string{yyjson_get_str(v)} : std::string{fallback};
}

[[nodiscard]] inline Vec3f req_vec3(yyjson_val *parent, const char *key, std::string_view ctx) {
    yyjson_val *a = req_arr(parent, key, ctx);
    if (yyjson_arr_size(a) < 3u) {
        throw std::runtime_error{std::string{ctx} + ": array '" + key + "' needs 3 numbers"};
    }
    return {
        static_cast<float>(yyjson_get_num(yyjson_arr_get(a, 0u))),
        static_cast<float>(yyjson_get_num(yyjson_arr_get(a, 1u))),
        static_cast<float>(yyjson_get_num(yyjson_arr_get(a, 2u)))};
}

[[nodiscard]] inline Vec3f opt_vec3(yyjson_val *parent, const char *key, Vec3f fallback) noexcept {
    yyjson_val *a = parent ? yyjson_obj_get(parent, key) : nullptr;
    if (!a || !yyjson_is_arr(a) || yyjson_arr_size(a) < 3u) { return fallback; }
    return {
        static_cast<float>(yyjson_get_num(yyjson_arr_get(a, 0u))),
        static_cast<float>(yyjson_get_num(yyjson_arr_get(a, 1u))),
        static_cast<float>(yyjson_get_num(yyjson_arr_get(a, 2u)))};
}

inline void read_vec3_into(
    yyjson_val *arr, float dst[3], float d0 = 0.0f, float d1 = 0.0f, float d2 = 0.0f) noexcept {
    dst[0] = d0;
    dst[1] = d1;
    dst[2] = d2;
    if (arr && yyjson_is_arr(arr) && yyjson_arr_size(arr) >= 3u) {
        dst[0] = static_cast<float>(yyjson_get_num(yyjson_arr_get(arr, 0u)));
        dst[1] = static_cast<float>(yyjson_get_num(yyjson_arr_get(arr, 1u)));
        dst[2] = static_cast<float>(yyjson_get_num(yyjson_arr_get(arr, 2u)));
    }
}

} // namespace psycles::apps::hf
