#include "phasetree_op_parser.h"
#include "scene_helpers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace psycles::apps::hf {

using namespace psycles::scene;

std::uint32_t parse_op_code(std::string_view name) {
    const auto s = upper_ascii(name);
    using Op = PhaseTreeOpCode;
    if (s == "SPHERE") return static_cast<std::uint32_t>(Op::sphere);
    if (s == "ELLIPSOID") return static_cast<std::uint32_t>(Op::ellipsoid);
    if (s == "CAPSULE") return static_cast<std::uint32_t>(Op::capsule);
    if (s == "ROUNDED_CONE" || s == "CONE" || s == "CAPPED_CONE") return static_cast<std::uint32_t>(Op::rounded_cone);
    if (s == "ROUNDED_BOX" || s == "BOX") return static_cast<std::uint32_t>(Op::rounded_box);
    if (s == "TORUS") return static_cast<std::uint32_t>(Op::torus);
    if (s == "HEX_PRISM" || s == "HEX") return static_cast<std::uint32_t>(Op::hex_prism);
    if (s == "GEAR_WHEEL" || s == "GEAR") return static_cast<std::uint32_t>(Op::gear_wheel);
    if (s == "SPLINE_TUBE" || s == "SPLINE" || s == "TUBE") return static_cast<std::uint32_t>(Op::spline_tube);
    if (s == "SPLINE_RIBBON" || s == "RIBBON") return static_cast<std::uint32_t>(Op::spline_ribbon);
    if (s == "ARCH_VAULT" || s == "ARCH" || s == "VAULT") return static_cast<std::uint32_t>(Op::arch_vault);
    if (s == "CYLINDER" || s == "CYL") return static_cast<std::uint32_t>(Op::cylinder);
    if (s == "HOLLOW_BELL" || s == "BELL_SKIRT" || s == "ROBE_BELL" || s == "BELL") return static_cast<std::uint32_t>(Op::hollow_bell);
    if (s == "ASYM_WARP" || s == "WARP") return static_cast<std::uint32_t>(Op::asym_warp);
    if (s == "THUMB_INDENT" || s == "INDENT") return static_cast<std::uint32_t>(Op::thumb_indent);
    if (s == "CLAY_ROUND" || s == "ROUND") return static_cast<std::uint32_t>(Op::clay_round);
    if (s == "SHELL_OFFSET" || s == "SHELL") return static_cast<std::uint32_t>(Op::shell_offset);
    if (s == "SYMMETRY_MIRROR" || s == "MIRROR") return static_cast<std::uint32_t>(Op::symmetry_mirror);
    if (s == "POLAR_REPEAT" || s == "POLAR") return static_cast<std::uint32_t>(Op::polar_repeat);
    if (s == "LOCAL_XFORM" || s == "XFORM" || s == "TRANSFORM") return static_cast<std::uint32_t>(Op::local_xform);
    if (s == "SCULPT_PRESS" || s == "PRESS") return static_cast<std::uint32_t>(Op::sculpt_press);
    if (s == "SCULPT_BRIM_GESTURE" || s == "BRIM_GESTURE") return static_cast<std::uint32_t>(Op::sculpt_brim_gesture);
    if (s == "SCULPT_GROOVE_RING" || s == "GROOVE_RING") return static_cast<std::uint32_t>(Op::sculpt_groove_ring);
    if (s == "SCULPT_GLAZE_FRACTURE" || s == "GLAZE_FRACTURE") return static_cast<std::uint32_t>(Op::sculpt_glaze_fracture);
    if (s == "SCULPT_PAINT_PATCH" || s == "PAINT_PATCH") return static_cast<std::uint32_t>(Op::sculpt_paint_patch);
    if (s == "SCULPT_REVOLVE_PROFILE" || s == "REVOLVE_PROFILE") return static_cast<std::uint32_t>(Op::sculpt_revolve_profile);
    if (s == "PT_LAYERED" || s == "LAYERED") return static_cast<std::uint32_t>(Op::pt_layered);
    if (s == "PT_SMOOTH_LAYERED" || s == "SMOOTH_LAYERED") return static_cast<std::uint32_t>(Op::pt_smooth_layered);
    if (s == "PT_SHRINK" || s == "SHRINK") return static_cast<std::uint32_t>(Op::pt_shrink);
    if (s == "PT_REMOVE" || s == "REMOVE_PHASE") return static_cast<std::uint32_t>(Op::pt_remove);
    if (s == "PT_INTERFACE" || s == "INTERFACE") return static_cast<std::uint32_t>(Op::pt_interface);
    if (s == "PT_PUSH" || s == "PUSH_PHASE") return static_cast<std::uint32_t>(Op::pt_push);
    if (s == "PT_POP_OVER" || s == "POP_OVER") return static_cast<std::uint32_t>(Op::pt_pop_over);
    if (s == "PT_POP_UNDER" || s == "POP_UNDER") return static_cast<std::uint32_t>(Op::pt_pop_under);
    if (s == "PT_VORONOI_CHIP" || s == "VORONOI_CHIP" || s == "PT_KINTSUGI_VEINS" || s == "PT_GLAZE_FLAKE") return static_cast<std::uint32_t>(Op::pt_voronoi_chip);
    if (s == "PT_DRIP_MASK" || s == "DRIP_MASK") return static_cast<std::uint32_t>(Op::pt_drip_mask);
    if (s == "PT_BOUND_SKIP" || s == "BOUND_SKIP") return static_cast<std::uint32_t>(Op::pt_bound_skip);
    throw std::runtime_error{"Unsupported PhaseTree op: " + std::string{name}};
}

std::uint32_t parse_combine_op(std::string_view name) {
    const auto s = upper_ascii(name);
    using C = PhaseTreeCombineOp;
    if (s == "UNION" || s == "ADD") return static_cast<std::uint32_t>(C::csg_union);
    if (s == "SUBTRACT" || s == "SUB" || s == "PT_SUBTRACT" || s == "PT_DIFF") return static_cast<std::uint32_t>(C::csg_subtract);
    if (s == "INTERSECT" || s == "PT_INTERSECT") return static_cast<std::uint32_t>(C::csg_intersect);
    if (s == "SMIN" || s == "SMOOTH_UNION") return static_cast<std::uint32_t>(C::csg_smin);
    if (s == "SMAX" || s == "SMOOTH_SUBTRACT" || s == "SSUB") return static_cast<std::uint32_t>(C::csg_smax);
    if (s == "CHAMFER_UNION" || s == "CHAMFER") return static_cast<std::uint32_t>(C::csg_chamfer_union);
    if (s == "SINTERSECT" || s == "SMOOTH_INTERSECT") return static_cast<std::uint32_t>(C::csg_sintersect);
    if (s == "PT_OVER" || s == "OVER") return static_cast<std::uint32_t>(C::pt_over);
    if (s == "PT_UNDER" || s == "UNDER") return static_cast<std::uint32_t>(C::pt_under);
    if (s == "PT_PHASE_SMOOTH_OVER" || s == "PHASE_SMOOTH_OVER" || s == "SMOOTH_OVER") return static_cast<std::uint32_t>(C::pt_phase_smooth_over);
    if (s == "PT_CONTACT_SMOOTH" || s == "CONTACT_SMOOTH") return static_cast<std::uint32_t>(C::pt_contact_smooth);
    if (s == "PT_PHASE_DIFF" || s == "PHASE_DIFF" || s == "PHASE_DIFFERENCE") return static_cast<std::uint32_t>(C::pt_phase_diff);
    if (s == "PT_CHANGE" || s == "CHANGE") return static_cast<std::uint32_t>(C::pt_change);
    if (s == "PT_PHASE_INTERSECT" || s == "PHASE_INTERSECT") return static_cast<std::uint32_t>(C::pt_phase_intersect);
    if (s == "PT_THIN_SHELL" || s == "THIN_SHELL") return static_cast<std::uint32_t>(C::pt_thin_shell);
    return static_cast<std::uint32_t>(C::csg_union);
}

PhaseTreeOpDesc parse_phasetree_op(yyjson_val *od) {
    if (!yyjson_is_obj(od)) {
        throw std::runtime_error{"PhaseTree op entry must be an object"};
    }
    PhaseTreeOpDesc op{};
    op.op_code = parse_op_code(req_str(od, "op", "phasetree.op"));

    const auto comb_str = opt_str(od, "combine", opt_str(od, "csg", opt_str(od, "pt_op", "")));
    if (!comb_str.empty()) {
        op.combine_op = parse_combine_op(comb_str);
    }

    // Phase encoding in aux (bits 0..3 = phase, bits 4..7 = phase2, bits 8..15 = extra)
    std::uint32_t ph = 0u, ph2 = 0u;
    if (yyjson_obj_get(od, "phase")) {
        ph = static_cast<std::uint32_t>(std::clamp(opt_int(od, "phase", 0), 0, 7));
    } else if (yyjson_obj_get(od, "target_phase")) {
        ph = static_cast<std::uint32_t>(std::clamp(opt_int(od, "target_phase", 0), 0, 7));
    } else if (yyjson_obj_get(od, "from_phase")) {
        ph = static_cast<std::uint32_t>(std::clamp(opt_int(od, "from_phase", 0), 0, 7));
    }
    if (yyjson_obj_get(od, "to_phase")) {
        ph2 = static_cast<std::uint32_t>(std::clamp(opt_int(od, "to_phase", 0), 0, 7));
    } else if (yyjson_obj_get(od, "phase2")) {
        ph2 = static_cast<std::uint32_t>(std::clamp(opt_int(od, "phase2", 0), 0, 7));
    } else if (yyjson_obj_get(od, "inner_phase")) {
        const int iph = opt_int(od, "inner_phase", -1);
        ph2 = iph < 0 ? 8u : static_cast<std::uint32_t>(std::clamp(iph, 0, 7));
    }
    op.aux = (ph & 0xFu) | ((ph2 & 0xFu) << 4u);
    if (yyjson_obj_get(od, "contact_c")) {
        const auto cq = static_cast<std::uint32_t>(
            std::clamp(static_cast<int>(std::round(opt_float(od, "contact_c", 0.5f) * 255.0f)), 1, 255));
        op.aux |= (cq << 8u);
    } else if (yyjson_obj_get(od, "thickness") &&
               op.combine_op == static_cast<std::uint32_t>(PhaseTreeCombineOp::pt_thin_shell)) {
        const auto tq = static_cast<std::uint32_t>(
            std::clamp(static_cast<int>(std::round(opt_float(od, "thickness", 0.012f) / 0.002f)), 1, 255));
        op.aux |= (tq << 8u);
    }

    if (yyjson_obj_get(od, "k")) { op.p2[3] = opt_float(od, "k", 0.0f); }
    else if (yyjson_obj_get(od, "smooth_k")) { op.p2[3] = opt_float(od, "smooth_k", 0.0f); }
    else if (yyjson_obj_get(od, "bevel")) { op.p2[3] = opt_float(od, "bevel", 0.0f); }

    using Op = PhaseTreeOpCode;
    switch (static_cast<Op>(op.op_code)) {
        case Op::sphere:
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.1f));
            break;
        case Op::ellipsoid:
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            read_vec3_into(yyjson_obj_get(od, "radii") ? yyjson_obj_get(od, "radii") : yyjson_obj_get(od, "size"),
                           op.p1.data(), 0.25f, 0.25f, 0.25f);
            break;
        case Op::capsule:
            read_vec3_into(yyjson_obj_get(od, "a") ? yyjson_obj_get(od, "a") : yyjson_obj_get(od, "pos"), op.p0.data());
            read_vec3_into(yyjson_obj_get(od, "b") ? yyjson_obj_get(od, "b") : yyjson_obj_get(od, "pos_b"), op.p1.data());
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.05f));
            break;
        case Op::rounded_cone:
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "h", opt_float(od, "half_height", 0.1f));
            op.p1[0] = opt_float(od, "r1", opt_float(od, "r_bottom", 0.1f));
            op.p1[1] = opt_float(od, "r2", opt_float(od, "r_top", 0.1f));
            op.p1[3] = opt_float(od, "round", opt_float(od, "r_round", 0.01f));
            break;
        case Op::rounded_box:
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            read_vec3_into(yyjson_obj_get(od, "size") ? yyjson_obj_get(od, "size") : yyjson_obj_get(od, "half_extents"),
                           op.p1.data(), 0.25f, 0.25f, 0.25f);
            op.p1[3] = opt_float(od, "round", opt_float(od, "r", 0.01f));
            break;
        case Op::torus:
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "major_r", opt_float(od, "R", 0.15f));
            op.p1[0] = opt_float(od, "minor_r", opt_float(od, "r", 0.015f));
            break;
        case Op::hex_prism:
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.02f));
            op.p1[0] = opt_float(od, "h", opt_float(od, "half_height", 0.02f));
            op.p1[3] = opt_float(od, "round", 0.001f);
            break;
        case Op::cylinder:
            read_vec3_into(yyjson_obj_get(od, "a") ? yyjson_obj_get(od, "a") : yyjson_obj_get(od, "pos"), op.p0.data());
            read_vec3_into(yyjson_obj_get(od, "b"), op.p1.data());
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.05f));
            op.p1[3] = opt_float(od, "round", 0.0f);
            break;
        case Op::spline_tube:
            read_vec3_into(yyjson_obj_get(od, "a"), op.p0.data());
            read_vec3_into(yyjson_obj_get(od, "b"), op.p1.data());
            read_vec3_into(yyjson_obj_get(od, "c"), op.p2.data());
            op.p0[3] = opt_float(od, "r0", opt_float(od, "r", 0.02f));
            op.p1[3] = opt_float(od, "r1", 0.0f);
            break;
        case Op::spline_ribbon: {
            read_vec3_into(yyjson_obj_get(od, "a"), op.p0.data());
            read_vec3_into(yyjson_obj_get(od, "b"), op.p1.data());
            read_vec3_into(yyjson_obj_get(od, "c"), op.p2.data());
            const float w0 = opt_float(od, "w0", opt_float(od, "width", 0.045f));
            op.p0[3] = w0;
            op.p1[3] = opt_float(od, "t0", opt_float(od, "thickness", 0.012f));
            const float w1_r = std::clamp(opt_float(od, "w1", w0) / std::max(w0, 0.002f), 0.05f, 2.0f);
            const auto w1_q = static_cast<std::uint32_t>(std::clamp(static_cast<int>(std::round(w1_r * 127.5f)), 1, 255));
            const float tw = yyjson_obj_get(od, "twist_deg") ? opt_float(od, "twist_deg", 0.0f) * kDeg2Rad : opt_float(od, "twist_rad", 0.0f);
            const auto tw_q = static_cast<std::uint32_t>(std::clamp(static_cast<int>(std::round((tw / 6.2831853f + 0.5f) * 255.0f)), 1, 255));
            op.aux = (op.aux & 0xFFFFu) | (w1_q << 16u) | (tw_q << 24u);
        } break;
        case Op::symmetry_mirror: {
            read_vec3_into(yyjson_obj_get(od, "pivot") ? yyjson_obj_get(od, "pivot") : yyjson_obj_get(od, "pos"), op.p0.data());
            yyjson_val *ax = yyjson_obj_get(od, "axes");
            std::uint32_t m = 0u;
            if (ax && yyjson_is_str(ax)) {
                const auto s = upper_ascii(yyjson_get_str(ax));
                if (s.find('X') != std::string::npos) { m |= 1u; }
                if (s.find('Y') != std::string::npos) { m |= 2u; }
                if (s.find('Z') != std::string::npos) { m |= 4u; }
            } else if (ax) { m = static_cast<std::uint32_t>(std::max(opt_int(od, "axes", 0), 0)); }
            op.aux = m;
        } break;
        case Op::hollow_bell: {
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "h", opt_float(od, "half_height", 0.35f));
            op.p1 = {opt_float(od, "r_bot", opt_float(od, "r1", 0.30f)), opt_float(od, "r_top", opt_float(od, "r2", 0.14f)), opt_float(od, "wall_t", opt_float(od, "thickness", 0.0f)), opt_float(od, "round", 0.012f)};
            op.p2[0] = opt_float(od, "flare_pow", 1.75f);
            op.p2[1] = opt_float(od, "pleat_amp", 0.0f);
            op.p2[2] = opt_float(od, "pleat_freq", 5.0f);
            const auto ez_q = static_cast<std::uint32_t>(std::clamp(static_cast<int>(std::round(std::clamp(opt_float(od, "ellip_z", 1.0f), 0.35f, 2.0f) * 127.5f)), 1, 255));
            const auto hw_q = static_cast<std::uint32_t>(std::clamp(static_cast<int>(std::round(std::clamp(opt_float(od, "hem_wave", 0.0f), 0.0f, 0.25f) * 1000.0f)), 0, 255));
            op.aux = (op.aux & 0xFFFFu) | (ez_q << 16u) | (hw_q << 24u);
        } break;
        case Op::pt_layered:
        case Op::pt_smooth_layered:
            op.p0[3] = opt_float(od, "thickness", opt_float(od, "t", 0.006f));
            op.p1[0] = opt_float(od, "depth_pool_ratio", 0.0f);
            op.p1[1] = opt_float(od, "max_pool_add", 0.0f);
            if (yyjson_obj_get(od, "r")) { op.p2[3] = opt_float(od, "r", 0.005f); }
            op.aux = static_cast<std::uint32_t>(std::clamp(opt_int(od, "phase", 0), 0, 7));
            break;
        case Op::pt_shrink:
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.0f));
            break;
        case Op::pt_remove:
            op.aux = static_cast<std::uint32_t>(std::clamp(opt_int(od, "phase", 0), 0, 7));
            break;
        case Op::pt_interface: {
            op.p0[3] = opt_float(od, "eps", 0.012f);
            const auto pa = static_cast<std::uint32_t>(std::clamp(opt_int(od, "phase_a", 0), 0, 7));
            const auto pb = static_cast<std::uint32_t>(std::clamp(opt_int(od, "phase_b", 1), 0, 7));
            op.aux = pa | (pb << 4u);
        } break;
        case Op::pt_voronoi_chip: {
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "radius", opt_float(od, "r", 0.0f));
            op.p1[0] = opt_float(od, "scale", opt_float(od, "chip_scale", 4.5f));
            op.p1[1] = opt_float(od, "thresh", opt_float(od, "vein_width", 0.14f));
            op.p1[2] = opt_float(od, "seed", 1.0f);
            const auto m = upper_ascii(opt_str(od, "mode", ""));
            if (m == "FLAKE_CHANGE" || m == "PATINA_FLAKE") { op.p1[3] = 3.0f; }
            else if (m == "FLAKE" || m == "GLAZE_FLAKE" || m == "FBM_CHIP") { op.p1[3] = 2.0f; }
            else if (m == "VEINS" || (m.empty() && yyjson_obj_get(od, "to_phase"))) { op.p1[3] = 1.0f; }
            else { op.p1[3] = 0.0f; }
            op.p2[0] = opt_float(od, "warp_amp", 0.0f);
            op.p2[1] = opt_float(od, "warp_freq", 2.3f);
            if (yyjson_obj_get(od, "y_min") && yyjson_obj_get(od, "y_max")) {
                op.p2[2] = opt_float(od, "y_min", 0.0f);
                op.p2[3] = opt_float(od, "y_max", 0.0f);
            }
        } break;
        case Op::pt_drip_mask:
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "y_base", opt_float(od, "drip_y", 0.45f));
            op.p1[0] = opt_float(od, "amp", opt_float(od, "drip_amp", 0.12f));
            op.p1[1] = opt_float(od, "freq", opt_float(od, "drip_freq", 5.0f));
            op.p1[2] = opt_float(od, "seed", 0.0f);
            op.p1[3] = opt_bool(od, "keep_above", true) ? 1.0f : -1.0f;
            break;
        case Op::pt_bound_skip:
            read_vec3_into(yyjson_obj_get(od, "center") ? yyjson_obj_get(od, "center") : yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.5f));
            op.p1[0] = opt_float(od, "margin", opt_float(od, "pad", 0.08f));
            op.aux = static_cast<std::uint32_t>(std::max(opt_int(od, "skip_count", 0), 0));
            break;
        case Op::asym_warp: {
            op.p0[3] = opt_float(od, "seed", 0.0f);
            yyjson_val *av = yyjson_obj_get(od, "amp");
            if (av && yyjson_is_num(av)) {
                const float a = static_cast<float>(yyjson_get_num(av));
                op.p1[0] = a; op.p1[1] = a * 0.65f; op.p1[2] = a * 0.40f;
            } else {
                read_vec3_into(av, op.p1.data(), 0.01f, 0.008f, 0.005f);
            }
            op.p1[3] = opt_float(od, "freq", 5.0f);
        } break;
        case Op::thumb_indent:
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.05f));
            op.combine_op = static_cast<std::uint32_t>(PhaseTreeCombineOp::csg_smax);
            break;
        case Op::clay_round:
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.0f));
            break;
        case Op::sculpt_press: {
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            op.p0[3] = opt_float(od, "r", opt_float(od, "radius", 0.012f));
            float n[3]{0.0f, 1.0f, 0.0f};
            read_vec3_into(yyjson_obj_get(od, "normal"), n, 0.0f, 1.0f, 0.0f);
            const float nl = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            op.p1 = (nl > 1.0e-6f) ? std::array<float, 4>{n[0] / nl, n[1] / nl, n[2] / nl, std::max(opt_float(od, "depth", 0.001f), 0.0f)}
                                   : std::array<float, 4>{0.0f, 1.0f, 0.0f, std::max(opt_float(od, "depth", 0.001f), 0.0f)};
            op.p2 = {opt_float(od, "h_flat", 0.018f), opt_float(od, "h_fall", 0.012f), opt_float(od, "rim_bulge", 0.0f), opt_float(od, "aspect", 1.0f)};
        } break;
        case Op::sculpt_brim_gesture: {
            bool active = !opt_bool(od, "reset", false);
            if (yyjson_obj_get(od, "active")) { active = opt_bool(od, "active", true); }
            op.aux = active ? 1u : 0u;
            const float th = yyjson_obj_get(od, "theta0_rad") ? opt_float(od, "theta0_rad", 0.0f) : opt_float(od, "theta0_deg", 0.0f) * kDeg2Rad;
            op.p0 = {opt_float(od, "r0", 0.2356f), opt_float(od, "r_in", 0.1956f), th, opt_float(od, "arc_radius", opt_float(od, "r", 0.035f))};
            op.p1 = {opt_float(od, "dip_y", 0.0f), opt_float(od, "lift_y", 0.0f), opt_float(od, "lift_center_u", 0.70f), opt_float(od, "lift_half_u", 0.30f)};
            op.p2 = {opt_float(od, "pinch_r", 0.0f), opt_float(od, "sign_s", 1.0f), opt_float(od, "lip_bound", 1.80f), 0.0f};
        } break;
        case Op::local_xform: {
            bool active = !opt_bool(od, "reset", false);
            if (yyjson_obj_get(od, "active")) { active = opt_bool(od, "active", true); }
            op.aux = active ? 1u : 0u;
            read_vec3_into(yyjson_obj_get(od, "pos"), op.p0.data());
            float rd[3]{0.0f, 0.0f, 0.0f};
            read_vec3_into(yyjson_obj_get(od, "rot_deg"), rd);
            op.p1[0] = rd[0] * kDeg2Rad;
            op.p1[1] = rd[1] * kDeg2Rad;
            op.p1[2] = rd[2] * kDeg2Rad;
            read_vec3_into(yyjson_obj_get(od, "scale"), op.p2.data(), 1.0f, 1.0f, 1.0f);
        } break;
        case Op::pt_push:
        case Op::pt_pop_over:
        case Op::pt_pop_under:
            break;
        default:
            throw std::runtime_error{
                "Unhandled PhaseTree op in parse_phasetree_op: " + req_str(od, "op", "phasetree.op")};
    }
    return op;
}

} // namespace psycles::apps::hf
