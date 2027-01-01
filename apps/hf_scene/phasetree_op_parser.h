#pragma once

#include <psycles/scene/phasetree.h>
#include <yyjson.h>

#include <cstdint>
#include <string_view>

namespace psycles::apps::hf {

// Strict PhaseTree op parsing: throws std::runtime_error on any unknown opcode.
[[nodiscard]] std::uint32_t parse_op_code(std::string_view name);
[[nodiscard]] std::uint32_t parse_combine_op(std::string_view name);

// Bit-exact match to HF `hf_luisa_renderer.cpp` JSON-to-op packing.
[[nodiscard]] scene::PhaseTreeOpDesc parse_phasetree_op(yyjson_val *od);

} // namespace psycles::apps::hf
