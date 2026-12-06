#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct QkvRopeParams {
    uint BS;
    uint H;
    uint R;
    uint grid_x;
    float eps;
    uint seq;
    uint _pad1;
    uint _pad2;
};

[[kernel]] void qkv_rmsnorm_rope_split_f16(
    device const float* qkv [[buffer(0)]],
    device const float* cos_ptr [[buffer(1)]],
    device const float* sin_ptr [[buffer(2)]],
    device half* Q [[buffer(3)]],
    device half* K [[buffer(4)]],
    device half* V [[buffer(5)]],
    constant QkvRopeParams& p [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const ulong head_idx = (ulong(tgid.y) * ulong(p.grid_x) + ulong(tgid.x)) * 8ul + ulong(sg);
    const ulong total_heads = ulong(p.BS) * ulong(p.H);
    if (head_idx >= total_heads) {
        return;
    }

    const uint bs_idx = uint(head_idx / ulong(p.H));
    device const float* src = qkv + head_idx * 192ul;
    device const float* cos_row = cos_ptr + ulong(bs_idx) * ulong(p.R);
    device const float* sin_row = sin_ptr + ulong(bs_idx) * ulong(p.R);
    const ulong dst_base = ((ulong(bs_idx / p.seq) * p.H + head_idx % p.H) * p.seq + bs_idx % p.seq) * 64ul;

    threadgroup float smem_qk[8][64];

    {
        const float q0 = src[lane];
        const float q1 = src[32u + lane];
        const float q_sq = simd_sum(q0 * q0 + q1 * q1);
        const float q_inv = rsqrt(q_sq * (1.0f / 64.0f) + p.eps);
        smem_qk[sg][lane] = q0 * q_inv;
        smem_qk[sg][32u + lane] = q1 * q_inv;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            const uint d = lane + (half_i << 5u);
            float qv;
            if (d < p.R) {
                qv = smem_qk[sg][d] * cos_row[d] - smem_qk[sg][d + p.R] * sin_row[d];
            } else if (d < (p.R << 1u)) {
                const uint j = d - p.R;
                qv = smem_qk[sg][d] * cos_row[j] + smem_qk[sg][j] * sin_row[j];
            } else {
                qv = smem_qk[sg][d];
            }
            Q[dst_base + ulong(d)] = half(qv);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    {
        const float k0 = src[64u + lane];
        const float k1 = src[96u + lane];
        const float k_sq = simd_sum(k0 * k0 + k1 * k1);
        const float k_inv = rsqrt(k_sq * (1.0f / 64.0f) + p.eps);
        smem_qk[sg][lane] = k0 * k_inv;
        smem_qk[sg][32u + lane] = k1 * k_inv;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            const uint d = lane + (half_i << 5u);
            float kv;
            if (d < p.R) {
                kv = smem_qk[sg][d] * cos_row[d] - smem_qk[sg][d + p.R] * sin_row[d];
            } else if (d < (p.R << 1u)) {
                const uint j = d - p.R;
                kv = smem_qk[sg][d] * cos_row[j] + smem_qk[sg][j] * sin_row[j];
            } else {
                kv = smem_qk[sg][d];
            }
            K[dst_base + ulong(d)] = half(kv);
        }
    }

    #pragma clang loop unroll(full)
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        const uint d = lane + (half_i << 5u);
        V[dst_base + ulong(d)] = half(src[128u + d] * (1.0f / 16.0f));
    }
}

struct SdpaParams {
    uint batch;
    uint heads;
    uint seq;
    uint pitch;
    float scale;
    float value_scale;
};

[[kernel]] void mpp_sdpa_f32_d64(
    device half* Q_ptr [[buffer(0)]],
    device half* K_ptr [[buffer(1)]],
    device half* V_ptr [[buffer(2)]],
    device float* O_ptr [[buffer(3)]],
    constant SdpaParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int D = 64;

    const int B = int(p.batch);
    const int Nq = int(p.seq);
    const int Nk = int(p.seq);
    const int H = int(p.heads);
    const float v_unscale = p.value_scale;
    const int bh = int(tgid.y);
    const int m0 = int(tgid.x) * BM;
    if (bh >= B * H || m0 >= Nq || Nk <= 0) {
        return;
    }

    const int b = bh / H;
    const int h = bh % H;
    const int ldq = D;
    const int ldk = D;

    device half* Q_bh = Q_ptr + ulong(bh) * ulong(Nq) * D;
    device half* K_bh = K_ptr + ulong(bh) * ulong(Nk) * D;
    device half* V_bh = V_ptr + ulong(bh) * ulong(Nk) * D;
    device float* O_bh = O_ptr + ulong(b) * ulong(Nq) * ulong(H * D) + ulong(h * D);

    auto Q_ten = tensor<device half, dextents<int, 2>, tensor_inline>(
        Q_bh, dextents<int, 2>(D, Nq), array<int, 2>{1, ldq});
    auto K_ten = tensor<device half, dextents<int, 2>, tensor_inline>(
        K_bh, dextents<int, 2>(D, Nk), array<int, 2>{1, ldk});

    constexpr auto desc_qk = matmul2d_descriptor(BM, BN, dynamic_length_v<int>, false, true, false);
    constexpr auto desc_pv = matmul2d_descriptor(
        BM, D, dynamic_length_v<int>, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    // 8,192 B threadgroup allocation + 128 B `smem_alpha` -> 3 resident TGs (12 simdgroups) per GPU core.
    alignas(16) threadgroup uchar smem_raw[BM * BN * 4];
    threadgroup float* smem_s = reinterpret_cast<threadgroup float*>(smem_raw);
    threadgroup half* smem_p = reinterpret_cast<threadgroup half*>(smem_raw);
    threadgroup float smem_alpha[32];

    auto P_init = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        smem_p, dextents<int, 2>(BN, BM), array<int, 2>{1, BN}).slice(0, 0);
    auto V_init = tensor<device half, dextents<int, 2>, tensor_inline>(
        V_bh, dextents<int, 2>(D, Nk), array<int, 2>{1, ldk}).slice(0, 0);

    auto o_acc = op_pv.template get_destination_cooperative_tensor<decltype(P_init), decltype(V_init), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) {
            o_acc[i] = 0.0f;
        }
    }

    const uint sub_row = tid >> 2u;
    const uint sub_col = tid & 3u;
    const bool full_m = (m0 + BM <= Nq);
    float m_row = -INFINITY;
    float l_row = 0.0f;

    for (int n0 = 0; n0 < Nk; n0 += BN) {
        const int valid_nk = min(BN, Nk - n0);
        const bool full_tile = full_m && (valid_nk == BN);
        if (full_tile) {
            auto tQ = tensor<device half, extents<int, D, BM>, tensor_inline>(
                Q_bh + ulong(m0) * ulong(ldq), extents<int, D, BM>(), array<int, 2>{1, ldq});
            auto tK = tensor<device half, extents<int, D, BN>, tensor_inline>(
                K_bh + ulong(n0) * ulong(ldk), extents<int, D, BN>(), array<int, 2>{1, ldk});
            auto sT = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
                if (sT.is_valid_element(i)) {
                    sT[i] = 0.0f;
                }
            }
            op_qk.run(tQ, tK, sT);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
                if (sT.is_valid_element(i)) {
                    auto coord = sT.get_multidimensional_index(i);
                    smem_s[coord[1] * BN + coord[0]] = sT[i] * p.scale;
                }
            }
        } else {
            auto mQ = Q_ten.slice(0, m0);
            auto mK = K_ten.slice(0, n0);
            auto sT = op_qk.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
                if (sT.is_valid_element(i)) {
                    sT[i] = 0.0f;
                }
            }
            op_qk.run(mQ, mK, sT);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
                if (sT.is_valid_element(i)) {
                    auto coord = sT.get_multidimensional_index(i);
                    const int ln = coord[0];
                    const int lm = coord[1];
                    const bool valid = (m0 + lm < Nq) && (ln < valid_nk);
                    smem_s[lm * BN + ln] = valid ? (sT[i] * p.scale) : -INFINITY;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_reg[16];
        float local_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            const uint col = sub_col + (j << 2u);
            float sv = smem_s[sub_row * uint(BN) + col];
            s_reg[j] = sv;
            local_max = max(local_max, sv);
        }
        float row_max = max(local_max, simd_shuffle_xor(local_max, 2u));
        row_max = max(row_max, simd_shuffle_xor(row_max, 1u));

        const float m_old = m_row;
        const float m_new = max(m_old, row_max);
        const float alpha = (m_old == -INFINITY) ? 0.0f : ((m_old == m_new) ? 1.0f : exp(m_old - m_new));
        m_row = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float local_sum = 0.0f;
        if (full_tile) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                const uint col = sub_col + (j << 2u);
                const uint idx_rc = sub_row * uint(BN) + col;
                float pv = exp(s_reg[j] - m_new);
                smem_p[idx_rc] = half(pv);
                local_sum += pv;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                const uint col = sub_col + (j << 2u);
                const uint idx_rc = sub_row * uint(BN) + col;
                const float sv = s_reg[j];
                float pv = (int(col) < valid_nk && m_new > -INFINITY && sv > -INFINITY) ? exp(sv - m_new) : 0.0f;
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
                    auto coord = o_acc.get_multidimensional_index(i);
                    o_acc[i] *= smem_alpha[coord[1]];
                }
            }
        }

        if (valid_nk == BN) {
            auto tP = tensor<threadgroup half, extents<int, BN, BM>, tensor_inline>(
                smem_p, extents<int, BN, BM>(), array<int, 2>{1, BN});
            auto tV = tensor<device half, extents<int, D, BN>, tensor_inline>(
                V_bh + ulong(n0) * ulong(ldk), extents<int, D, BN>(), array<int, 2>{1, ldk});
            op_pv.run(tP, tV, o_acc);
        } else {
            auto P_ten = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
                smem_p, dextents<int, 2>(valid_nk, BM), array<int, 2>{1, BN}).slice(0, 0);
            auto mV = tensor<device half, dextents<int, 2>, tensor_inline>(
                V_bh + ulong(n0) * ulong(ldk), dextents<int, 2>(D, valid_nk), array<int, 2>{1, ldk}).slice(0, 0);
            op_pv.run(P_ten, mV, o_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sub_col == 0u) {
        smem_alpha[sub_row] = (l_row > 0.0f) ? (v_unscale / l_row) : 0.0f;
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
                O_bh[ulong(gm) * ulong(H * D) + ulong(gd)] = o_acc[i] * smem_alpha[lm];
            }
        }
    }
}
