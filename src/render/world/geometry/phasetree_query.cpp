#include <psycles/render/world/phasetree_query.h>

#include "phasetree_intersection.h"
#include "../types.h"

#include <luisa/dsl/builtin.h>
#include <luisa/dsl/struct.h>
#include <luisa/dsl/syntax.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/shader.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

struct PhaseTreeQueryInstanceGpu {
    luisa::float4x4 obj_to_world;
    luisa::float4x4 world_to_obj;
    luisa::uint header_index;
    luisa::uint _pad0;
    luisa::uint _pad1;
    luisa::uint _pad2;
};

LUISA_STRUCT(
    PhaseTreeQueryInstanceGpu,
    obj_to_world,
    world_to_obj,
    header_index,
    _pad0,
    _pad1,
    _pad2){};

namespace psycles::render {
namespace {

using namespace luisa::compute;

[[nodiscard]] luisa::float4x4 to_device_mat4(const Mat4f &m) noexcept {
    // Mat4f stores column-major elements[col * 4 + row].
    return luisa::make_float4x4(
        luisa::make_float4(m.elements[0], m.elements[1], m.elements[2], m.elements[3]),
        luisa::make_float4(m.elements[4], m.elements[5], m.elements[6], m.elements[7]),
        luisa::make_float4(m.elements[8], m.elements[9], m.elements[10], m.elements[11]),
        luisa::make_float4(m.elements[12], m.elements[13], m.elements[14], m.elements[15]));
}

[[nodiscard]] Float3 xform_point(Expr<luisa::float4x4> m, Expr<luisa::float3> p) noexcept {
    const Float4 r = m * make_float4(p, 1.0f);
    return r.xyz();
}

[[nodiscard]] Float3 xform_vec(Expr<luisa::float4x4> m, Expr<luisa::float3> v) noexcept {
    return (m * make_float4(v, 0.0f)).xyz();
}

[[nodiscard]] Float3 xform_normal(Expr<luisa::float4x4> inv_m, Expr<luisa::float3> n) noexcept {
    // Normal transforms by inverse-transpose: (M^-1)^T * n
    const Float nx = dot(inv_m[0].xyz(), n);
    const Float ny = dot(inv_m[1].xyz(), n);
    const Float nz = dot(inv_m[2].xyz(), n);
    const Float3 r = make_float3(nx, ny, nz);
    const Float l2 = dot(r, r);
    return select(make_float3(0.0f, 0.0f, 1.0f), r / sqrt(max(l2, 1.0e-16f)), l2 > 1.0e-16f);
}

[[nodiscard]] Float radical_inverse_vdc(Expr<luisa::uint> bits_in) noexcept {
    UInt b = (bits_in << 16u) | (bits_in >> 16u);
    b = ((b & 0x55555555u) << 1u) | ((b & 0xAAAAAAAAu) >> 1u);
    b = ((b & 0x33333333u) << 2u) | ((b & 0xCCCCCCCCu) >> 2u);
    b = ((b & 0x0F0F0F0Fu) << 4u) | ((b & 0xF0F0F0F0u) >> 4u);
    b = ((b & 0x00FF00FFu) << 8u) | ((b & 0xFF00FF00u) >> 8u);
    return cast<float>(b) * 2.3283064365386963e-10f;
}

} // namespace

struct PhaseTreeGpuQueryEngine::Impl {
    Device &device;
    Stream stream;
    std::vector<PhaseTreeQueryInstanceInfo> inst_infos;
    Buffer<detail::PhaseTreeHeaderGpu> headers_buf;
    Buffer<detail::PhaseTreeOpGpu> ops_buf;
    Buffer<PhaseTreeQueryInstanceGpu> inst_buf;
    std::uint32_t inst_count{0u};

    Shader1D<
        Buffer<luisa::float4>,
        Buffer<luisa::float4>,
        luisa::uint,
        luisa::uint,
        luisa::uint,
        luisa::uint,
        luisa::uint>
        eval_shader;

    Shader1D<
        luisa::float3,
        Buffer<luisa::float4>,
        Buffer<luisa::float4>,
        luisa::uint>
        vis_shader;

    Impl(Device &dev, const scene::SceneSnapshot &snapshot)
        : device{dev}, stream{dev.create_stream(StreamTag::COMPUTE)} {
        luisa::vector<detail::PhaseTreeHeaderGpu> headers;
        luisa::vector<detail::PhaseTreeOpGpu> ops;
        std::map<scene::GeometryId, std::uint32_t> geom_to_header;

        for (const auto &[gid, pt] : snapshot.phasetree_geometries) {
            if (pt.ops.empty()) {
                continue;
            }
            const auto op_offset = static_cast<std::uint32_t>(ops.size());
            const auto op_count = static_cast<std::uint32_t>(pt.ops.size());
            for (const auto &op : pt.ops) {
                ops.emplace_back(detail::PhaseTreeOpGpu{
                    .p0 = luisa::make_float4(op.p0[0], op.p0[1], op.p0[2], op.p0[3]),
                    .p1 = luisa::make_float4(op.p1[0], op.p1[1], op.p1[2], op.p1[3]),
                    .p2 = luisa::make_float4(op.p2[0], op.p2[1], op.p2[2], op.p2[3]),
                    .meta = luisa::make_uint4(op.op_code, op.combine_op, op.mat_id, op.aux)});
            }
            const auto h_idx = static_cast<std::uint32_t>(headers.size());
            headers.emplace_back(detail::PhaseTreeHeaderGpu{
                .bounds_min_eps = luisa::make_float4(
                    pt.bounds_min.x, pt.bounds_min.y, pt.bounds_min.z,
                    std::max(pt.surface_epsilon, 1.0e-6f)),
                .bounds_max_neps = luisa::make_float4(
                    pt.bounds_max.x, pt.bounds_max.y, pt.bounds_max.z,
                    std::max(pt.normal_epsilon, 1.0e-5f)),
                .op_range_steps = luisa::make_uint4(
                    op_offset,
                    op_count,
                    std::clamp(pt.max_steps, 16u, 512u),
                    std::clamp(pt.refine_steps, 0u, 16u)),
                .phase_flags_lo = luisa::make_uint4(
                    pt.phase_flags[0], pt.phase_flags[1], pt.phase_flags[2], pt.phase_flags[3]),
                .phase_flags_hi = luisa::make_uint4(
                    pt.phase_flags[4], pt.phase_flags[5], pt.phase_flags[6], pt.phase_flags[7]),
                .step_params = luisa::make_float4(
                    std::clamp(pt.step_relaxation, 0.25f, 1.0f), 0.0f, 0.0f, 0.0f)});
            geom_to_header.emplace(gid, h_idx);
        }

        if (headers.empty() || ops.empty()) {
            throw std::runtime_error{"PhaseTreeGpuQueryEngine: scene has no PhaseTree geometries"};
        }

        luisa::vector<PhaseTreeQueryInstanceGpu> gpu_insts;
        for (const auto &[iid, inst] : snapshot.instances) {
            const auto it = geom_to_header.find(inst.geometry);
            if (it == geom_to_header.end()) {
                continue;
            }
            const auto pt_it = snapshot.phasetree_geometries.find(inst.geometry);
            const luisa::float4x4 m_o2w = to_device_mat4(inst.transform);
            const luisa::float4x4 m_w2o = luisa::inverse(m_o2w);
            gpu_insts.emplace_back(PhaseTreeQueryInstanceGpu{
                .obj_to_world = m_o2w,
                .world_to_obj = m_w2o,
                .header_index = it->second,
                ._pad0 = 0u,
                ._pad1 = 0u,
                ._pad2 = 0u});
            inst_infos.push_back(PhaseTreeQueryInstanceInfo{
                .name = inst.name.empty() ? pt_it->second.name : inst.name,
                .bounds_min = {pt_it->second.bounds_min.x, pt_it->second.bounds_min.y, pt_it->second.bounds_min.z},
                .bounds_max = {pt_it->second.bounds_max.x, pt_it->second.bounds_max.y, pt_it->second.bounds_max.z}});
        }

        if (gpu_insts.empty()) {
            throw std::runtime_error{"PhaseTreeGpuQueryEngine: scene has no PhaseTree instances"};
        }
        inst_count = static_cast<std::uint32_t>(gpu_insts.size());

        headers_buf = device.create_buffer<detail::PhaseTreeHeaderGpu>(headers.size());
        ops_buf = device.create_buffer<detail::PhaseTreeOpGpu>(ops.size());
        inst_buf = device.create_buffer<PhaseTreeQueryInstanceGpu>(gpu_insts.size());
        stream << headers_buf.copy_from(headers.data())
               << ops_buf.copy_from(ops.data())
               << inst_buf.copy_from(gpu_insts.data())
               << synchronize();

        Kernel1D eval_kernel = [&](BufferVar<luisa::float4> in_pts,
                                   BufferVar<luisa::float4> out_buf,
                                   UInt target_inst,
                                   UInt mode_flags,
                                   UInt iso_phase,
                                   UInt ao_rays,
                                   UInt n_pts) noexcept {
            const UInt i = dispatch_id().x;
            $if(i >= n_pts) {
                $return();
            };
            const Var<PhaseTreeQueryInstanceGpu> inst = inst_buf->read(target_inst);
            const Float3 p_loc = in_pts->read(i).xyz();
            const detail::PhaseTreePointSample s = detail::evaluate_phasetree_point(
                headers_buf, ops_buf, inst.header_index, p_loc, mode_flags, iso_phase);

            Float ao_val = 1.0f;
            Float3 bn_loc = s.normal;

            $if(ao_rays > 0u) {
                const Float3 p_w = xform_point(inst.obj_to_world, p_loc);
                const Float3 n_w = xform_normal(inst.world_to_obj, s.normal);
                // Orthonormal tangent basis around world normal
                const Float3 up_ref = select(
                    make_float3(0.0f, 0.0f, 1.0f),
                    make_float3(1.0f, 0.0f, 0.0f),
                    abs(n_w.z) > 0.92f);
                const Float3 t_w = normalize(cross(up_ref, n_w));
                const Float3 b_w = cross(n_w, t_w);
                // Deterministic golden-ratio rotation per point
                const Float rot = fract(cast<float>(i) * 0.61803398875f) * 6.28318530718f;
                const Float3 ro_w = p_w + n_w * 0.0015f;
                constexpr float kMaxAoDist = 0.28f;

                Float vis_sum = 0.0f;
                Float3 bn_w = make_float3(0.0f);
                $for(ri, ao_rays) {
                    const Float u1 = (cast<float>(ri) + 0.5f) / cast<float>(ao_rays);
                    const Float u2 = radical_inverse_vdc(ri + (i & 15u));
                    const Float rr = sqrt(u1);
                    const Float phi = 6.28318530718f * u2 + rot;
                    const Float lx = rr * cos(phi);
                    const Float ly = rr * sin(phi);
                    const Float lz = sqrt(max(1.0f - u1, 0.0f));
                    const Float3 rd_w = normalize(t_w * lx + b_w * ly + n_w * lz);

                    Float occ = 0.0f;
                    // Floor occlusion (Psycles Z-up studio floor at z = 0)
                    $if(rd_w.z < -1.0e-4f) {
                        const Float t_fl = -ro_w.z / rd_w.z;
                        $if((t_fl > 0.001f) & (t_fl < kMaxAoDist)) {
                            occ = max(occ, 0.58f * (1.0f - smoothstep(0.015f, kMaxAoDist, t_fl)));
                        };
                    };
                    // Multi-object exact PhaseTree ray intersection (captures hat-brim cast AO onto bust face!)
                    $for(oi, inst_count) {
                        const Var<PhaseTreeQueryInstanceGpu> oinst = inst_buf->read(oi);
                        const Float3 ro_o = xform_point(oinst.world_to_obj, ro_w);
                        const Float3 rd_o_raw = xform_vec(oinst.world_to_obj, rd_w);
                        const Float rd_scale = length(rd_o_raw);
                        $if(rd_scale > 1.0e-6f) {
                            const Float3 rd_o = rd_o_raw / rd_scale;
                            const Float t_max_o = kMaxAoDist * rd_scale;
                            const Float t_min_o = select(0.0f, 1.0e-4f, oi == target_inst);
                            const Var<Ray> oray = make_ray(ro_o, rd_o, t_min_o, t_max_o);
                            const detail::PhaseTreeIntersection hit = detail::intersect_phasetree(
                                headers_buf, ops_buf, oinst.header_index, oray);
                            $if(hit.valid) {
                                const Float dist_w = hit.distance / rd_scale;
                                const Float min_w = select(0.0f, 0.0015f, oi == target_inst);
                                $if((dist_w >= min_w) & (dist_w < kMaxAoDist)) {
                                    occ = max(occ, 0.96f * (1.0f - 0.18f * smoothstep(0.05f, kMaxAoDist, dist_w)));
                                };
                            };
                        };
                    };
                    const Float vis = clamp(1.0f - occ, 0.0f, 1.0f);
                    vis_sum += vis;
                    bn_w += rd_w * vis;
                };

                ao_val = clamp(vis_sum / cast<float>(ao_rays), 0.04f, 1.0f);
                const Float bn_l2 = dot(bn_w, bn_w);
                const Float3 bn_w_u = select(n_w, bn_w / sqrt(max(bn_l2, 1.0e-12f)), bn_l2 > 1.0e-10f);
                // Convert bent normal back to object-local Y-up space
                const Float3 bn_o_raw = xform_normal(inst.obj_to_world, bn_w_u);
                bn_loc = bn_o_raw;
            };

            const UInt base = i * 4u;
            out_buf->write(base + 0u, make_float4(s.d_min, s.d_second, cast<float>(s.win_phase), cast<float>(s.second_phase)));
            out_buf->write(base + 1u, make_float4(s.normal.x, s.normal.y, s.normal.z, select(0.0f, 1.0f, s.has_surface_uv)));
            out_buf->write(base + 2u, make_float4(s.surface_uv.x, s.surface_uv.y, s.groove_depth, s.glaze_thickness));
            out_buf->write(base + 3u, make_float4(ao_val, bn_loc.x, bn_loc.y, bn_loc.z));
        };
        eval_shader = device.compile(eval_kernel);

        Kernel1D vis_kernel = [&](Float3 cam_pos_zup,
                                  BufferVar<luisa::float4> targets_zup,
                                  BufferVar<luisa::float4> out_vis,
                                  UInt n_pts) noexcept {
            const UInt i = dispatch_id().x;
            $if(i >= n_pts) {
                $return();
            };
            const Float3 tgt = targets_zup->read(i).xyz();
            const Float3 diff = tgt - cam_pos_zup;
            const Float dist = length(diff);
            Float best_t = dist + 1.0f;
            Int hit_inst = -1;
            $if(dist > 1.0e-5f) {
                const Float3 rd_w = diff / dist;
                $for(oi, inst_count) {
                    const Var<PhaseTreeQueryInstanceGpu> oinst = inst_buf->read(oi);
                    const Float3 ro_o = xform_point(oinst.world_to_obj, cam_pos_zup);
                    const Float3 rd_o_raw = xform_vec(oinst.world_to_obj, rd_w);
                    const Float rd_scale = length(rd_o_raw);
                    $if(rd_scale > 1.0e-6f) {
                        const Float3 rd_o = rd_o_raw / rd_scale;
                        const Var<Ray> oray = make_ray(ro_o, rd_o, 1.0e-4f, (dist + 0.05f) * rd_scale);
                        const detail::PhaseTreeIntersection hit = detail::intersect_phasetree(
                            headers_buf, ops_buf, oinst.header_index, oray);
                        $if(hit.valid) {
                            const Float tw = hit.distance / rd_scale;
                            $if(tw < best_t) {
                                best_t = tw;
                                hit_inst = cast<int>(oi);
                            };
                        };
                    };
                };
            };
            // Visible if nearest hit is within 3.5 mm of target (or no earlier occluder!)
            const Bool vis = best_t >= (dist - 0.0035f);
            out_vis->write(i, make_float4(
                select(0.0f, 1.0f, vis),
                select(-1.0f, best_t, hit_inst >= 0),
                dist,
                cast<float>(hit_inst)));
        };
        vis_shader = device.compile(vis_kernel);
    }
};

PhaseTreeGpuQueryEngine::PhaseTreeGpuQueryEngine(
    luisa::compute::Device &device,
    const scene::SceneSnapshot &snapshot)
    : _impl{std::make_unique<Impl>(device, snapshot)} {}

PhaseTreeGpuQueryEngine::~PhaseTreeGpuQueryEngine() = default;

const std::vector<PhaseTreeQueryInstanceInfo> &PhaseTreeGpuQueryEngine::instances() const noexcept {
    return _impl->inst_infos;
}

void PhaseTreeGpuQueryEngine::evaluate_points(
    std::uint32_t inst_idx,
    std::uint32_t mode_flags,
    std::uint32_t isolate_phase,
    std::uint32_t ao_rays,
    const std::vector<std::array<float, 3u>> &local_points,
    std::vector<std::array<float, 16u>> &out_samples) {
    if (inst_idx >= _impl->inst_count) {
        throw std::runtime_error{"PhaseTreeGpuQueryEngine::evaluate_points: inst_idx out of range"};
    }
    const auto n = static_cast<std::uint32_t>(local_points.size());
    out_samples.resize(n);
    if (n == 0u) {
        return;
    }
    std::vector<luisa::float4> host_in(n);
    for (std::uint32_t i = 0u; i < n; ++i) {
        host_in[i] = luisa::make_float4(local_points[i][0], local_points[i][1], local_points[i][2], 0.0f);
    }
    auto in_buf = _impl->device.create_buffer<luisa::float4>(n);
    auto out_buf = _impl->device.create_buffer<luisa::float4>(static_cast<std::size_t>(n) * 4u);
    std::vector<luisa::float4> host_out(static_cast<std::size_t>(n) * 4u);

    _impl->stream
        << in_buf.copy_from(host_in.data())
        << _impl->eval_shader(in_buf, out_buf, inst_idx, mode_flags, isolate_phase, ao_rays, n).dispatch(n)
        << out_buf.copy_to(host_out.data())
        << synchronize();

    for (std::uint32_t i = 0u; i < n; ++i) {
        const std::size_t b = static_cast<std::size_t>(i) * 4u;
        const auto &r0 = host_out[b + 0u];
        const auto &r1 = host_out[b + 1u];
        const auto &r2 = host_out[b + 2u];
        const auto &r3 = host_out[b + 3u];
        out_samples[i] = {
            r0.x, r0.y, r0.z, r0.w,
            r1.x, r1.y, r1.z, r1.w,
            r2.x, r2.y, r2.z, r2.w,
            r3.x, r3.y, r3.z, r3.w};
    }
}

void PhaseTreeGpuQueryEngine::trace_visibility(
    const std::array<float, 3u> &cam_origin_zup,
    const std::vector<std::array<float, 3u>> &world_targets_zup,
    std::vector<std::array<float, 4u>> &out_vis) {
    const auto n = static_cast<std::uint32_t>(world_targets_zup.size());
    out_vis.resize(n);
    if (n == 0u) {
        return;
    }
    std::vector<luisa::float4> host_in(n);
    for (std::uint32_t i = 0u; i < n; ++i) {
        host_in[i] = luisa::make_float4(
            world_targets_zup[i][0], world_targets_zup[i][1], world_targets_zup[i][2], 0.0f);
    }
    auto in_buf = _impl->device.create_buffer<luisa::float4>(n);
    auto out_buf = _impl->device.create_buffer<luisa::float4>(n);
    std::vector<luisa::float4> host_out(n);

    const luisa::float3 cam_p = luisa::make_float3(cam_origin_zup[0], cam_origin_zup[1], cam_origin_zup[2]);
    _impl->stream
        << in_buf.copy_from(host_in.data())
        << _impl->vis_shader(cam_p, in_buf, out_buf, n).dispatch(n)
        << out_buf.copy_to(host_out.data())
        << synchronize();

    for (std::uint32_t i = 0u; i < n; ++i) {
        out_vis[i] = {host_out[i].x, host_out[i].y, host_out[i].z, host_out[i].w};
    }
}

} // namespace psycles::render
