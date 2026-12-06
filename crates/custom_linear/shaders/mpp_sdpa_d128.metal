#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float read_gamma_elem_f32(device const uchar* raw, uint idx, uint dt_code) {
    if (dt_code == 0u) {
        return float(reinterpret_cast<device const bfloat*>(raw)[idx]);
    } else if (dt_code == 1u) {
        return float(reinterpret_cast<device const half*>(raw)[idx]);
    } else {
        return reinterpret_cast<device const float*>(raw)[idx];
    }
}

struct QkvRopeD128Params {
    uint S;
    uint S_pad;
    uint H;
    uint R;
    uint grid_x;
    uint gamma_dt;
    float eps;
    uint _pad0;
    ulong qkv_ld;
    ulong cos_ld;
    ulong sin_ld;
};

inline float plane32_mean_4_f32(float s0, float s1, float s2, float s3) {
    float mu = s0;
    mu = mu + (s1 - mu) * 0.5f;
    mu = mu + (s2 - mu) * (1.0f / 3.0f);
    mu = mu + (s3 - mu) * 0.25f;
    #pragma clang loop unroll(full)
    for (ushort mask = 16u; mask >= 1u; mask >>= 1u) {
        const float partner = simd_shuffle_xor(mu, mask);
        mu = mu + (partner - mu) * 0.5f;
    }
    return mu;
}

template <typename T>
inline void qkv_rmsnorm_rope_pack_d128_body(
    device const T* qkv,
    device const uchar* q_gamma,
    device const uchar* k_gamma,
    device const T* cos_ptr,
    device const T* sin_ptr,
    device T* Q_dst,
    device T* K_dst,
    device T* V_dst,
    constant QkvRopeD128Params& pp,
    threadgroup T (*smem_x)[128],
    uint sg,
    uint lane,
    uint2 tgid
) {
    const ulong s_pad = ulong(pp.S_pad);
    const ulong h_cnt = ulong(pp.H);
    const ulong head_idx = (ulong(tgid.y) * ulong(pp.grid_x) + ulong(tgid.x)) * 8ul + ulong(sg);
    if (head_idx >= s_pad * h_cnt) {
        return;
    }
    const ulong n = head_idx / h_cnt;
    const ulong h = head_idx % h_cnt;
    const ulong dst_off = (h * s_pad + n) * 128ul;
    if (n >= ulong(pp.S)) {
        const vec<T, 4> z = vec<T, 4>(T(0.0f));
        reinterpret_cast<device vec<T, 4>*>(Q_dst + dst_off)[lane] = z;
        reinterpret_cast<device vec<T, 4>*>(K_dst + dst_off)[lane] = z;
        reinterpret_cast<device vec<T, 4>*>(V_dst + dst_off)[lane] = z;
        return;
    }

    const ulong inner = h_cnt * 128ul;
    device const T* row_ptr = qkv + n * pp.qkv_ld;
    device const T* q_src = row_ptr + h * 128ul;
    device const T* k_src = q_src + inner;
    device const T* v_src = q_src + (inner << 1ul);
    const uint d0 = lane << 2u;
    reinterpret_cast<device vec<T, 4>*>(V_dst + dst_off)[lane] =
        vec<T, 4>(v_src[d0], v_src[d0 + 1u], v_src[d0 + 2u], v_src[d0 + 3u]);

    device const T* cos_row = cos_ptr + n * pp.cos_ld;
    device const T* sin_row = sin_ptr + n * pp.sin_ld;
    const uint gdt = pp.gamma_dt;

    {
        const float x0 = float(q_src[lane]);
        const float x1 = float(q_src[lane + 32u]);
        const float x2 = float(q_src[lane + 64u]);
        const float x3 = float(q_src[lane + 96u]);
        const float rms = sqrt(plane32_mean_4_f32(x0 * x0, x1 * x1, x2 * x2, x3 * x3) + pp.eps);
        smem_x[sg][lane] = T((x0 / rms) * read_gamma_elem_f32(q_gamma, lane, gdt));
        smem_x[sg][lane + 32u] = T((x1 / rms) * read_gamma_elem_f32(q_gamma, lane + 32u, gdt));
        smem_x[sg][lane + 64u] = T((x2 / rms) * read_gamma_elem_f32(q_gamma, lane + 64u, gdt));
        smem_x[sg][lane + 96u] = T((x3 / rms) * read_gamma_elem_f32(q_gamma, lane + 96u, gdt));
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 4u; ++u) {
            const uint d = lane + (u << 5u);
            T out_v;
            if (d < pp.R) {
                const T a = smem_x[sg][d];
                const T b = smem_x[sg][d + pp.R];
                const T c = cos_row[d];
                const T sn = sin_row[d];
                const T p0 = T(float(a) * float(c));
                const T p1 = T(float(b) * float(sn));
                out_v = T(float(p0) - float(p1));
            } else if (d < (pp.R << 1u)) {
                const uint j = d - pp.R;
                const T a = smem_x[sg][j];
                const T b = smem_x[sg][d];
                const T c = cos_row[j];
                const T sn = sin_row[j];
                const T p0 = T(float(b) * float(c));
                const T p1 = T(float(a) * float(sn));
                out_v = T(float(p0) + float(p1));
            } else {
                out_v = smem_x[sg][d];
            }
            Q_dst[dst_off + ulong(d)] = out_v;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    {
        const float x0 = float(k_src[lane]);
        const float x1 = float(k_src[lane + 32u]);
        const float x2 = float(k_src[lane + 64u]);
        const float x3 = float(k_src[lane + 96u]);
        const float rms = sqrt(plane32_mean_4_f32(x0 * x0, x1 * x1, x2 * x2, x3 * x3) + pp.eps);
        smem_x[sg][lane] = T((x0 / rms) * read_gamma_elem_f32(k_gamma, lane, gdt));
        smem_x[sg][lane + 32u] = T((x1 / rms) * read_gamma_elem_f32(k_gamma, lane + 32u, gdt));
        smem_x[sg][lane + 64u] = T((x2 / rms) * read_gamma_elem_f32(k_gamma, lane + 64u, gdt));
        smem_x[sg][lane + 96u] = T((x3 / rms) * read_gamma_elem_f32(k_gamma, lane + 96u, gdt));
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 4u; ++u) {
            const uint d = lane + (u << 5u);
            T out_v;
            if (d < pp.R) {
                const T a = smem_x[sg][d];
                const T b = smem_x[sg][d + pp.R];
                const T c = cos_row[d];
                const T sn = sin_row[d];
                const T p0 = T(float(a) * float(c));
                const T p1 = T(float(b) * float(sn));
                out_v = T(float(p0) - float(p1));
            } else if (d < (pp.R << 1u)) {
                const uint j = d - pp.R;
                const T a = smem_x[sg][j];
                const T b = smem_x[sg][d];
                const T c = cos_row[j];
                const T sn = sin_row[j];
                const T p0 = T(float(b) * float(c));
                const T p1 = T(float(a) * float(sn));
                out_v = T(float(p0) + float(p1));
            } else {
                out_v = smem_x[sg][d];
            }
            K_dst[dst_off + ulong(d)] = out_v;
        }
    }
}

[[kernel]] void qkv_rmsnorm_rope_pack_d128_bf16(
    device const bfloat* qkv [[buffer(0)]],
    device const uchar* q_gamma [[buffer(1)]],
    device const uchar* k_gamma [[buffer(2)]],
    device const bfloat* cos_ptr [[buffer(3)]],
    device const bfloat* sin_ptr [[buffer(4)]],
    device bfloat* Q_dst [[buffer(5)]],
    device bfloat* K_dst [[buffer(6)]],
    device bfloat* V_dst [[buffer(7)]],
    constant QkvRopeD128Params& pp [[buffer(8)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup bfloat smem_x[8][128];
    qkv_rmsnorm_rope_pack_d128_body<bfloat>(
        qkv, q_gamma, k_gamma, cos_ptr, sin_ptr, Q_dst, K_dst, V_dst, pp, smem_x, sg, lane, tgid);
}

[[kernel]] void qkv_rmsnorm_rope_pack_d128_f16(
    device const half* qkv [[buffer(0)]],
    device const uchar* q_gamma [[buffer(1)]],
    device const uchar* k_gamma [[buffer(2)]],
    device const half* cos_ptr [[buffer(3)]],
    device const half* sin_ptr [[buffer(4)]],
    device half* Q_dst [[buffer(5)]],
    device half* K_dst [[buffer(6)]],
    device half* V_dst [[buffer(7)]],
    constant QkvRopeD128Params& pp [[buffer(8)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup half smem_x[8][128];
    qkv_rmsnorm_rope_pack_d128_body<half>(
        qkv, q_gamma, k_gamma, cos_ptr, sin_ptr, Q_dst, K_dst, V_dst, pp, smem_x, sg, lane, tgid);
}

struct SdpaParams {
    uint batch;
    uint heads;
    uint seq;
    uint pitch;
    float scale;
    float value_scale;
};

template <typename T, bool Padded = false>
inline void mpp_sdpa_d128_body(
    device T* Q_ptr,
    device T* K_ptr,
    device T* V_ptr,
    device T* O_ptr,
    constant SdpaParams& p,
    threadgroup uchar* smem_raw,
    threadgroup float* smem_alpha,
    uint tid,
    uint lane,
    uint2 tgid
) {
    constexpr int BM = 32;
    constexpr int BN = 128;
    constexpr int D = 128;

    const int B = int(p.batch);
    const int Nq = int(p.seq);
    const int Nk = int(p.seq);
    const int Nq_pad = int(p.pitch);
    const int Nk_pad = int(p.pitch);
    const int Hq = int(p.heads);
    const int Hkv = int(p.heads);
    const int bh = int(tgid.y);
    const int m0 = int(tgid.x) * BM;
    if (bh >= B * Hq || m0 >= Nq || Nk <= 0 || Hkv <= 0) {
        return;
    }

    const int b = bh / Hq;
    const int hq = bh % Hq;
    const int hkv = hq / (Hq / Hkv);
    const int ldo = Hq * D;

    device T* Q_bh = Q_ptr + ulong(b * Hq + hq) * ulong(Nq_pad) * ulong(D);
    device T* K_bh = K_ptr + ulong(b * Hkv + hkv) * ulong(Nk_pad) * ulong(D);
    device T* V_bh = V_ptr + ulong(b * Hkv + hkv) * ulong(Nk_pad) * ulong(D);
    device T* O_bh = O_ptr + ulong(b) * ulong(Nq) * ulong(ldo) + ulong(hq * D);

    threadgroup float* smem_s = reinterpret_cast<threadgroup float*>(smem_raw);
    threadgroup half* smem_p = reinterpret_cast<threadgroup half*>(smem_raw);

    auto tQ = tensor<device T, extents<int, D, dynamic_extent>, tensor_inline>(
        Q_bh + ulong(m0) * ulong(D), extents<int, D, dynamic_extent>(min(BM, Nq - m0)), array<int, 2>{1, D});
    auto tP = tensor<threadgroup half, extents<int, BN, BM>, tensor_inline>(
        smem_p, extents<int, BN, BM>(), array<int, 2>{1, BN});
    auto tV_init = tensor<device T, extents<int, D, dynamic_extent>, tensor_inline>(
        V_bh, extents<int, D, dynamic_extent>(min(BN, Nk)), array<int, 2>{1, D});

    constexpr auto desc_qk = matmul2d_descriptor(BM, BN, D, false, true, false);
    constexpr auto desc_pv = matmul2d_descriptor(
        BM, D, BN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto o_acc = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV_init), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) {
            o_acc[i] = 0.0f;
        }
    }

    const uint sub_row = tid >> 2u;
    const uint sub_col = tid & 3u;
    const int nk_limit = Nk;
    const bool full_m = (m0 + BM <= Nq);
    float m_row = -INFINITY;
    float l_row = 0.0f;

    for (int n0 = 0; n0 < nk_limit; n0 += BN) {
        const int valid_nk = min(BN, nk_limit - n0);
        const bool interior = full_m && (valid_nk == BN);

        auto tK = tensor<device T, extents<int, D, dynamic_extent>, tensor_inline>(
            K_bh + ulong(n0) * ulong(D), extents<int, D, dynamic_extent>(min(BN, Nk - n0)), array<int, 2>{1, D});
        auto sT = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) {
                sT[i] = 0.0f;
            }
        }
        if (Padded || (m0 + BM <= Nq && n0 + BN <= Nk)) {
            auto full_q = tensor<device T, extents<int, D, BM>, tensor_inline>(
                Q_bh + ulong(m0) * D, extents<int, D, BM>(), array<int, 2>{1, D});
            auto full_k = tensor<device T, extents<int, D, BN>, tensor_inline>(
                K_bh + ulong(n0) * D, extents<int, D, BN>(), array<int, 2>{1, D});
            op_qk.run(full_q, full_k, sT);
        } else {
            op_qk.run(tQ, tK, sT);
        }

        if (interior) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
                if (sT.is_valid_element(i)) {
                    auto coord = sT.get_multidimensional_index(i);
                    smem_s[coord[1] * BN + coord[0]] = sT[i] * p.scale;
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
                if (sT.is_valid_element(i)) {
                    auto coord = sT.get_multidimensional_index(i);
                    const int ln = coord[0];
                    const int lm = coord[1];
                    const int gm = m0 + lm;
                    const bool valid =
                        (gm < Nq) && (ln < valid_nk);
                    smem_s[lm * BN + ln] = valid ? (sT[i] * p.scale) : -INFINITY;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_reg[BN / 4];
        float local_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < BN / 4; ++j) {
            const uint col = sub_col + (j << 2u);
            const float sv = smem_s[sub_row * uint(BN) + col];
            s_reg[j] = sv;
            local_max = max(local_max, sv);
        }
        float row_max = max(local_max, simd_shuffle_xor(local_max, 2u));
        row_max = max(row_max, simd_shuffle_xor(row_max, 1u));

        const float m_old = m_row;
        const float m_new = max(m_old, row_max);
        const float alpha =
            (m_old == -INFINITY) ? 0.0f : ((m_old == m_new) ? 1.0f : exp(m_old - m_new));
        m_row = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float local_sum = 0.0f;
        if (interior) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < BN / 4; ++j) {
                const uint col = sub_col + (j << 2u);
                const uint idx_rc = sub_row * uint(BN) + col;
                const float pv = exp(s_reg[j] - m_new);
                smem_p[idx_rc] = half(pv);
                local_sum += pv;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < BN / 4; ++j) {
                const uint col = sub_col + (j << 2u);
                const uint idx_rc = sub_row * uint(BN) + col;
                const float sv = s_reg[j];
                const float pv = (m_new > -INFINITY && sv > -INFINITY) ? exp(sv - m_new) : 0.0f;
                smem_p[idx_rc] = half(pv);
                local_sum += pv;
            }
        }
        float row_sum = local_sum + simd_shuffle_xor(local_sum, 2u);
        row_sum = row_sum + simd_shuffle_xor(row_sum, 1u);
        l_row = l_row * alpha + row_sum;

        if (sub_col == 0u) {
            smem_alpha[sub_row] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool need_rescale = simd_any(smem_alpha[lane] != 1.0f);
        if (need_rescale) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
                if (o_acc.is_valid_element(i)) {
                    const int lm = o_acc.get_multidimensional_index(i)[1];
                    o_acc[i] *= smem_alpha[lm];
                }
            }
        }

        auto tV = tensor<device T, extents<int, D, dynamic_extent>, tensor_inline>(
            V_bh + ulong(n0) * ulong(D), extents<int, D, dynamic_extent>(min(BN, Nk - n0)), array<int, 2>{1, D});
        if (Padded || n0 + BN <= Nk) {
            auto full_v = tensor<device T, extents<int, D, BN>, tensor_inline>(
                V_bh + ulong(n0) * D, extents<int, D, BN>(), array<int, 2>{1, D});
            op_pv.run(tP, full_v, o_acc);
        } else {
            op_pv.run(tP, tV, o_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sub_col == 0u) {
        smem_alpha[sub_row] = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) {
            auto coord = o_acc.get_multidimensional_index(i);
            const int gd = coord[0];
            const int lm = coord[1];
            const int gm = m0 + lm;
            if (gm < Nq && gd < D) {
                O_bh[ulong(gm) * ulong(ldo) + ulong(gd)] = T(o_acc[i] * smem_alpha[lm]);
            }
        }
    }
}

[[kernel]] void mpp_sdpa_bf16_d128(
    device bfloat* Q_ptr [[buffer(0)]],
    device bfloat* K_ptr [[buffer(1)]],
    device bfloat* V_ptr [[buffer(2)]],
    device bfloat* O_ptr [[buffer(3)]],
    constant SdpaParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    // 8,320 B threadgroup allocation + 32 FP32 acc regs/thread -> 3 resident TGs (12 simdgroups) per GPU core.
    alignas(16) threadgroup uchar smem_raw[32 * 128 * 4];
    threadgroup float smem_alpha[32];
    mpp_sdpa_d128_body<bfloat, false>(
        Q_ptr, K_ptr, V_ptr, O_ptr, p, smem_raw, smem_alpha, tid, lane, tgid);
}

[[kernel]] void mpp_sdpa_f16_d128(
    device half* Q_ptr [[buffer(0)]],
    device half* K_ptr [[buffer(1)]],
    device half* V_ptr [[buffer(2)]],
    device half* O_ptr [[buffer(3)]],
    constant SdpaParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    alignas(16) threadgroup uchar smem_raw[32 * 128 * 4];
    threadgroup float smem_alpha[32];
    mpp_sdpa_d128_body<half, false>(
        Q_ptr, K_ptr, V_ptr, O_ptr, p, smem_raw, smem_alpha, tid, lane, tgid);
}

[[kernel]] void mpp_sdpa_packed_bf16_d128(
    device bfloat* Q_ptr [[buffer(0)]],
    device bfloat* K_ptr [[buffer(1)]],
    device bfloat* V_ptr [[buffer(2)]],
    device bfloat* O_ptr [[buffer(3)]],
    constant SdpaParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    // 8,320 B threadgroup allocation + 32 FP32 acc regs/thread -> 3 resident TGs (12 simdgroups) per GPU core.
    alignas(16) threadgroup uchar smem_raw[32 * 128 * 4];
    threadgroup float smem_alpha[32];
    mpp_sdpa_d128_body<bfloat, true>(
        Q_ptr, K_ptr, V_ptr, O_ptr, p, smem_raw, smem_alpha, tid, lane, tgid);
}

[[kernel]] void mpp_sdpa_packed_f16_d128(
    device half* Q_ptr [[buffer(0)]],
    device half* K_ptr [[buffer(1)]],
    device half* V_ptr [[buffer(2)]],
    device half* O_ptr [[buffer(3)]],
    constant SdpaParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    alignas(16) threadgroup uchar smem_raw[32 * 128 * 4];
    threadgroup float smem_alpha[32];
    mpp_sdpa_d128_body<half, true>(
        Q_ptr, K_ptr, V_ptr, O_ptr, p, smem_raw, smem_alpha, tid, lane, tgid);
}
