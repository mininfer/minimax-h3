/* msl4 */
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct QmvParams {
    uint M;
    uint N;
    uint K;
    uint lda;
    uint stride_bias;
    uint has_bias;
    uint gguf_ty;
    uint block_bytes;
};

struct DequantParams {
    ulong total_elems;
    ulong grid_x;
    uint gguf_ty;
    uint _pad;
};

inline float load_f16_le(device const uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
    return float(as_type<half>(bits));
}

inline void unpack_k_scale_min(device const uchar* s, uint g, thread uchar& sc, thread uchar& mn) {
    if (g < 4u) {
        sc = s[g] & 63u;
        mn = s[g + 4u] & 63u;
    } else {
        sc = (s[g + 4u] & 15u) | ((s[g - 4u] >> 6u) << 4u);
        mn = (s[g + 4u] >> 4u) | ((s[g] >> 6u) << 4u);
    }
}

inline int unpack_q3_scale(device const uchar* sc12, uint is_idx) {
    const uint qtr = is_idx >> 2u;
    const uint rem = is_idx & 3u;
    const uint lo4 = (qtr < 2u)
        ? uint(sc12[(qtr << 2u) + rem] & 15u)
        : uint(sc12[((qtr - 2u) << 2u) + rem] >> 4u);
    const uint hi2 = uint(sc12[8u + rem] >> (qtr << 1u)) & 3u;
    return int(lo4 | (hi2 << 4u)) - 32;
}

template <typename T>
inline void gguf_qmv_body(
    device const T* A,
    device const uchar* w_bytes,
    device const T* bias,
    device T* C,
    constant QmvParams& p,
    uint tid,
    uint sg,
    uint lane,
    uint2 tgid,
    threadgroup float* smem_x
) {
    constexpr uint BM = 4u;
    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    const uint lda = p.lda;
    const uint stride_bias = p.stride_bias;
    const uint has_bias = p.has_bias;
    const uint gguf_ty = p.gguf_ty;
    const uint block_bytes = p.block_bytes;

    const uint m_base = tgid.y * BM;
    if (m_base >= M) {
        return;
    }
    const uint rows_in_tile = min(BM, M - m_base);
    const uint n = tgid.x * 8u + sg;
    const bool valid_n = (n < N);

    float acc[BM];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM; ++r) {
        acc[r] = 0.0f;
    }

    const uint num_sb = K >> 8u;
    const uint sb_bytes = (gguf_ty == 6u || gguf_ty == 8u) ? (block_bytes << 3u) : block_bytes;
    const ulong row_bytes = ulong(num_sb) * ulong(sb_bytes);
    device const uchar* w_row = valid_n ? (w_bytes + ulong(n) * row_bytes) : w_bytes;

    for (uint sb = 0u; sb < num_sb; ++sb) {
        const uint k_off = (sb << 8u) + tid;
        for (uint r = 0u; r < rows_in_tile; ++r) {
            smem_x[(r << 8u) + tid] = float(A[ulong(m_base + r) * ulong(lda) + ulong(k_off)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_n) {
            device const uchar* b = w_row + ulong(sb) * ulong(sb_bytes);
            if (gguf_ty == 12u || gguf_ty == 13u) {
                const float d = load_f16_le(b);
                const float dm = load_f16_le(b + 2);
                device const uchar* s = b + 4;
                const uint qoff = (gguf_ty == 12u) ? 16u : 48u;
                const uchar qh = (gguf_ty == 13u) ? b[16u + lane] : 0u;
                for (uint pair = 0u; pair < 4u; ++pair) {
                    const uchar qbyte = b[qoff + (pair << 5u) + lane];
                    const uint g0 = pair << 1u;
                    const uint g1 = g0 + 1u;
                    uchar sc0, mn0, sc1, mn1;
                    unpack_k_scale_min(s, g0, sc0, mn0);
                    unpack_k_scale_min(s, g1, sc1, mn1);
                    const uint q0 = uint(qbyte & 15u) | (((uint(qh) >> g0) & 1u) << 4u);
                    const uint q1 = uint(qbyte >> 4u) | (((uint(qh) >> g1) & 1u) << 4u);
                    const float w0 = d * float(sc0) * float(q0) - dm * float(mn0);
                    const float w1 = d * float(sc1) * float(q1) - dm * float(mn1);
                    const uint col0 = (g0 << 5u) + lane;
                    const uint col1 = (g1 << 5u) + lane;
                    for (uint r = 0u; r < rows_in_tile; ++r) {
                        const uint rx = r << 8u;
                        acc[r] = fma(w0, smem_x[rx + col0], acc[r]);
                        acc[r] = fma(w1, smem_x[rx + col1], acc[r]);
                    }
                }
            } else if (gguf_ty == 14u) {
                const float d = load_f16_le(b + 208);
                for (uint h = 0u; h < 2u; ++h) {
                    const uchar lo0 = b[(h << 6u) + lane];
                    const uchar lo1 = b[(h << 6u) + 32u + lane];
                    const uchar hi = b[128u + (h << 5u) + lane];
                    const uint sc_base = 192u + (h << 3u) + (lane >> 4u);
                    const float w0 = d * float(int(as_type<char>(b[sc_base + 0u]))) * float(int((lo0 & 15u) | ((hi & 3u) << 4u)) - 32);
                    const float w1 = d * float(int(as_type<char>(b[sc_base + 2u]))) * float(int((lo1 & 15u) | (((hi >> 2u) & 3u) << 4u)) - 32);
                    const float w2 = d * float(int(as_type<char>(b[sc_base + 4u]))) * float(int((lo0 >> 4u) | (((hi >> 4u) & 3u) << 4u)) - 32);
                    const float w3 = d * float(int(as_type<char>(b[sc_base + 6u]))) * float(int((lo1 >> 4u) | (((hi >> 6u) & 3u) << 4u)) - 32);
                    const uint base_col = (h << 7u) + lane;
                    for (uint r = 0u; r < rows_in_tile; ++r) {
                        const uint rx = r << 8u;
                        acc[r] = fma(w0, smem_x[rx + base_col], acc[r]);
                        acc[r] = fma(w1, smem_x[rx + base_col + 32u], acc[r]);
                        acc[r] = fma(w2, smem_x[rx + base_col + 64u], acc[r]);
                        acc[r] = fma(w3, smem_x[rx + base_col + 96u], acc[r]);
                    }
                }
            } else if (gguf_ty == 10u) {
                const float d = load_f16_le(b + 80);
                const float dm = load_f16_le(b + 82);
                for (uint g = 0u; g < 8u; ++g) {
                    const uint h = g >> 2u;
                    const uint shift = (g & 3u) << 1u;
                    const uchar sc = b[(g << 1u) + (lane >> 4u)];
                    const uchar qbyte = b[16u + (h << 5u) + lane];
                    const float wv = d * float(sc & 15u) * float((qbyte >> shift) & 3u) - dm * float(sc >> 4u);
                    const uint col = (g << 5u) + lane;
                    for (uint r = 0u; r < rows_in_tile; ++r) {
                        acc[r] = fma(wv, smem_x[(r << 8u) + col], acc[r]);
                    }
                }
            } else if (gguf_ty == 11u) {
                const float d_all = load_f16_le(b + 108);
                const uchar hm = b[lane];
                for (uint g = 0u; g < 8u; ++g) {
                    const uint h = g >> 2u;
                    const uint shift = (g & 3u) << 1u;
                    const uint is_idx = (g << 1u) + (lane >> 4u);
                    const uchar qbyte = b[32u + (h << 5u) + lane];
                    const int q3 = int((qbyte >> shift) & 3u) - (((hm >> g) & 1u) != 0u ? 0 : 4);
                    const float wv = d_all * float(unpack_q3_scale(b + 96, is_idx)) * float(q3);
                    const uint col = (g << 5u) + lane;
                    for (uint r = 0u; r < rows_in_tile; ++r) {
                        acc[r] = fma(wv, smem_x[(r << 8u) + col], acc[r]);
                    }
                }
            } else if (gguf_ty == 8u) {
                for (uint g = 0u; g < 8u; ++g) {
                    device const uchar* bg = b + g * 34u;
                    const float d = load_f16_le(bg);
                    const float wv = d * float(int(as_type<char>(bg[2u + lane])));
                    const uint col = (g << 5u) + lane;
                    for (uint r = 0u; r < rows_in_tile; ++r) {
                        acc[r] = fma(wv, smem_x[(r << 8u) + col], acc[r]);
                    }
                }
            } else if (gguf_ty == 6u) {
                const uint j = lane & 15u;
                for (uint g = 0u; g < 8u; ++g) {
                    device const uchar* bg = b + g * 22u;
                    const float d = load_f16_le(bg);
                    const uint qh = uint(bg[2]) | (uint(bg[3]) << 8u) | (uint(bg[4]) << 16u) | (uint(bg[5]) << 24u);
                    const uchar qb = bg[6u + j];
                    const uint qlow = (lane < 16u) ? uint(qb & 15u) : uint(qb >> 4u);
                    const uint qhi = ((qh >> lane) & 1u) << 4u;
                    const float wv = d * float(int(qlow | qhi) - 16);
                    const uint col = (g << 5u) + lane;
                    for (uint r = 0u; r < rows_in_tile; ++r) {
                        acc[r] = fma(wv, smem_x[(r << 8u) + col], acc[r]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_n) {
        const float b_val = (has_bias != 0u && lane == 0u) ? float(bias[ulong(n) * ulong(stride_bias)]) : 0.0f;
        for (uint r = 0u; r < rows_in_tile; ++r) {
            float sum = simd_sum(acc[r]);
            if (lane == 0u) {
                C[ulong(m_base + r) * ulong(N) + ulong(n)] = T(sum + b_val);
            }
        }
    }
}

template <typename T>
inline void gguf_dequant_body(
    device const uchar* src,
    device T* dst,
    constant DequantParams& p,
    uint tid,
    uint sg,
    uint lane,
    uint2 tgid
) {
    const ulong total_elems = p.total_elems;
    const uint gguf_ty = p.gguf_ty;
    const ulong grid_x = p.grid_x;
    const ulong tg_linear = ulong(tgid.y) * grid_x + ulong(tgid.x);

    if (gguf_ty == 12u || gguf_ty == 13u) {
        const ulong num_sb = total_elems >> 8u;
        const ulong sb = tg_linear * 8ul + ulong(sg);
        if (sb >= num_sb) {
            return;
        }
        const ulong block_bytes = (gguf_ty == 12u) ? 144ul : 176ul;
        device const uchar* b = src + sb * block_bytes;
        const float d = load_f16_le(b);
        const float dm = load_f16_le(b + 2);
        device const uchar* s = b + 4;
        const uint qoff = (gguf_ty == 12u) ? 16u : 48u;
        const uchar qh = (gguf_ty == 13u) ? b[16u + lane] : 0u;
        device T* out_sb = dst + (sb << 8u);
        for (uint g = 0u; g < 8u; ++g) {
            uchar sc, mn;
            unpack_k_scale_min(s, g, sc, mn);
            const uchar byte = b[qoff + (g >> 1u) * 32u + lane];
            uint q = ((g & 1u) == 0u) ? uint(byte & 15u) : uint(byte >> 4u);
            if (gguf_ty == 13u) {
                q |= uint((qh >> g) & 1u) << 4u;
            }
            out_sb[(g << 5u) + lane] = T(d * float(sc) * float(q) - dm * float(mn));
        }
    } else if (gguf_ty == 14u) {
        const ulong num_sb = total_elems >> 8u;
        const ulong sb = tg_linear * 8ul + ulong(sg);
        if (sb >= num_sb) {
            return;
        }
        device const uchar* b = src + sb * 210ul;
        const float d = load_f16_le(b + 208);
        device T* out_sb = dst + (sb << 8u);
        for (uint h = 0u; h < 2u; ++h) {
            const uchar lo0 = b[(h << 6u) + lane];
            const uchar lo1 = b[(h << 6u) + 32u + lane];
            const uchar hi = b[128u + (h << 5u) + lane];
            const uint sc_base = 192u + (h << 3u) + (lane >> 4u);
            const uint base_off = (h << 7u) + lane;
            out_sb[base_off + 0u]  = T(d * float(int(as_type<char>(b[sc_base + 0u]))) * float(int((lo0 & 15u) | ((hi & 3u) << 4u)) - 32));
            out_sb[base_off + 32u] = T(d * float(int(as_type<char>(b[sc_base + 2u]))) * float(int((lo1 & 15u) | (((hi >> 2u) & 3u) << 4u)) - 32));
            out_sb[base_off + 64u] = T(d * float(int(as_type<char>(b[sc_base + 4u]))) * float(int((lo0 >> 4u) | (((hi >> 4u) & 3u) << 4u)) - 32));
            out_sb[base_off + 96u] = T(d * float(int(as_type<char>(b[sc_base + 6u]))) * float(int((lo1 >> 4u) | (((hi >> 6u) & 3u) << 4u)) - 32));
        }
    } else if (gguf_ty == 10u) {
        const ulong num_sb = total_elems >> 8u;
        const ulong sb = tg_linear * 8ul + ulong(sg);
        if (sb >= num_sb) {
            return;
        }
        device const uchar* b = src + sb * 84ul;
        const float d = load_f16_le(b + 80);
        const float dm = load_f16_le(b + 82);
        device T* out_sb = dst + (sb << 8u);
        for (uint g = 0u; g < 8u; ++g) {
            const uint h = g >> 2u;
            const uint shift = (g & 3u) << 1u;
            const uchar sc = b[(g << 1u) + (lane >> 4u)];
            const uchar qbyte = b[16u + (h << 5u) + lane];
            out_sb[(g << 5u) + lane] = T(d * float(sc & 15u) * float((qbyte >> shift) & 3u) - dm * float(sc >> 4u));
        }
    } else if (gguf_ty == 11u) {
        const ulong num_sb = total_elems >> 8u;
        const ulong sb = tg_linear * 8ul + ulong(sg);
        if (sb >= num_sb) {
            return;
        }
        device const uchar* b = src + sb * 110ul;
        const float d_all = load_f16_le(b + 108);
        const uchar hm = b[lane];
        device T* out_sb = dst + (sb << 8u);
        for (uint g = 0u; g < 8u; ++g) {
            const uint h = g >> 2u;
            const uint shift = (g & 3u) << 1u;
            const uint is_idx = (g << 1u) + (lane >> 4u);
            const uchar qbyte = b[32u + (h << 5u) + lane];
            const int q3 = int((qbyte >> shift) & 3u) - (((hm >> g) & 1u) != 0u ? 0 : 4);
            out_sb[(g << 5u) + lane] = T(d_all * float(unpack_q3_scale(b + 96, is_idx)) * float(q3));
        }
    } else if (gguf_ty == 8u) {
        const ulong num_blk = total_elems >> 5u;
        const ulong blk = tg_linear * 8ul + ulong(sg);
        if (blk >= num_blk) {
            return;
        }
        device const uchar* b = src + blk * 34ul;
        const float d = load_f16_le(b);
        dst[(blk << 5u) + ulong(lane)] = T(d * float(int(as_type<char>(b[2u + lane]))));
    } else if (gguf_ty == 6u) {
        const ulong num_blk = total_elems >> 5u;
        const ulong blk = tg_linear * 8ul + ulong(sg);
        if (blk >= num_blk) {
            return;
        }
        device const uchar* b = src + blk * 22ul;
        const float d = load_f16_le(b);
        const uint qh = uint(b[2]) | (uint(b[3]) << 8u) | (uint(b[4]) << 16u) | (uint(b[5]) << 24u);
        const uchar qb = b[6u + (lane & 15u)];
        const uint qlow = (lane < 16u) ? uint(qb & 15u) : uint(qb >> 4u);
        const uint qhi = ((qh >> lane) & 1u) << 4u;
        dst[(blk << 5u) + ulong(lane)] = T(d * float(int(qlow | qhi) - 16));
    } else {
        const ulong idx = tg_linear * 256ul + ulong(tid);
        if (idx >= total_elems) {
            return;
        }
        float val = 0.0f;
        if (gguf_ty == 0u) {
            device const uchar* p = src + idx * 4ul;
            uint bits = uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
            val = as_type<float>(bits);
        } else if (gguf_ty == 1u) {
            val = load_f16_le(src + idx * 2ul);
        } else if (gguf_ty == 30u) {
            device const uchar* p = src + idx * 2ul;
            ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
            val = as_type<float>(uint(bits) << 16u);
        }
        dst[idx] = T(val);
    }
}

[[kernel]] void gguf_qmv_bf16(device const bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* bias [[buffer(2)]], device bfloat* C [[buffer(3)]], constant QmvParams& p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float smem_x[4 * 256];
    gguf_qmv_body<bfloat>(A, W, bias, C, p, tid, sg, lane, tgid, smem_x);
}
[[kernel]] void gguf_qmv_f16(device const half* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* bias [[buffer(2)]], device half* C [[buffer(3)]], constant QmvParams& p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float smem_x[4 * 256];
    gguf_qmv_body<half>(A, W, bias, C, p, tid, sg, lane, tgid, smem_x);
}
[[kernel]] void gguf_qmv_f32(device const float* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* bias [[buffer(2)]], device float* C [[buffer(3)]], constant QmvParams& p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float smem_x[4 * 256];
    gguf_qmv_body<float>(A, W, bias, C, p, tid, sg, lane, tgid, smem_x);
}

template <typename T>
inline void gguf_qmm_body(
    device const T* A,
    device const uchar* w_bytes,
    device const T* bias,
    device T* C,
    constant QmvParams& p,
    uint tid,
    uint sg,
    uint lane,
    uint2 tgid,
    threadgroup float* smem_a,
    threadgroup float* smem_w
) {
    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    const uint lda = p.lda;
    const uint stride_bias = p.stride_bias;
    const uint has_bias = p.has_bias;
    const uint gguf_ty = p.gguf_ty;
    const uint block_bytes = p.block_bytes;

    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 32u;
    if (m0 >= M || n0 >= N) {
        return;
    }

    simdgroup_float8x8 acc[4];
    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 4u; ++nt) {
        acc[nt] = simdgroup_float8x8(0.0f);
    }

    const uint num_sb = K >> 8u;
    const uint sb_bytes = (gguf_ty == 6u || gguf_ty == 8u) ? (block_bytes << 3u) : block_bytes;
    for (uint sb = 0u; sb < num_sb; ++sb) {
        for (uint sub = 0u; sub < 8u; ++sub) {
            const uint k_sub = (sb << 8u) + (sub << 5u);
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) {
                const uint idx = tid + u * 128u;
                const uint r = idx >> 5u;
                const uint c = idx & 31u;
                const uint gm = m0 + r;
                smem_a[r * 33u + c] = (gm < M)
                    ? float(A[ulong(gm) * ulong(lda) + ulong(k_sub + c)])
                    : 0.0f;
            }

            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) {
                const uint wn = (sg << 3u) + u;
                const uint gn = n0 + wn;
                float wv = 0.0f;
                if (gn < N) {
                    device const uchar* b = w_bytes + (ulong(gn) * ulong(num_sb) + ulong(sb)) * ulong(sb_bytes);
                    if (gguf_ty == 12u || gguf_ty == 13u) {
                        const float d = load_f16_le(b);
                        const float dm = load_f16_le(b + 2);
                        uchar sc, mn;
                        unpack_k_scale_min(b + 4, sub, sc, mn);
                        const uint qoff = (gguf_ty == 12u) ? 16u : 48u;
                        const uchar qbyte = b[qoff + (sub >> 1u) * 32u + lane];
                        uint q = ((sub & 1u) == 0u) ? uint(qbyte & 15u) : uint(qbyte >> 4u);
                        if (gguf_ty == 13u) {
                            q |= uint((b[16u + lane] >> sub) & 1u) << 4u;
                        }
                        wv = d * float(sc) * float(q) - dm * float(mn);
                    } else if (gguf_ty == 14u) {
                        const float d = load_f16_le(b + 208);
                        const uint h = sub >> 2u;
                        const uint qtr = sub & 3u;
                        const uchar lo_byte = b[(h << 6u) + ((qtr & 1u) << 5u) + lane];
                        const uchar hi = b[128u + (h << 5u) + lane];
                        const uint lo_nib = ((qtr & 2u) == 0u) ? uint(lo_byte & 15u) : uint(lo_byte >> 4u);
                        const uint hi_bits = uint(hi >> (qtr << 1u)) & 3u;
                        const int q6 = int(lo_nib | (hi_bits << 4u)) - 32;
                        const int sc_s = int(as_type<char>(b[192u + (h << 3u) + (qtr << 1u) + (lane >> 4u)]));
                        wv = d * float(sc_s) * float(q6);
                    } else if (gguf_ty == 10u) {
                        const float d = load_f16_le(b + 80);
                        const float dm = load_f16_le(b + 82);
                        const uint h = sub >> 2u;
                        const uint shift = (sub & 3u) << 1u;
                        const uchar sc = b[(sub << 1u) + (lane >> 4u)];
                        const uchar qbyte = b[16u + (h << 5u) + lane];
                        wv = d * float(sc & 15u) * float((qbyte >> shift) & 3u) - dm * float(sc >> 4u);
                    } else if (gguf_ty == 11u) {
                        const float d_all = load_f16_le(b + 108);
                        const uint h = sub >> 2u;
                        const uint shift = (sub & 3u) << 1u;
                        const uint is_idx = (sub << 1u) + (lane >> 4u);
                        const uchar hm = b[lane];
                        const uchar qbyte = b[32u + (h << 5u) + lane];
                        const int q3 = int((qbyte >> shift) & 3u) - (((hm >> sub) & 1u) != 0u ? 0 : 4);
                        wv = d_all * float(unpack_q3_scale(b + 96, is_idx)) * float(q3);
                    } else if (gguf_ty == 8u) {
                        device const uchar* bg = b + sub * 34u;
                        wv = load_f16_le(bg) * float(int(as_type<char>(bg[2u + lane])));
                    } else if (gguf_ty == 6u) {
                        device const uchar* bg = b + sub * 22u;
                        const float d = load_f16_le(bg);
                        const uint qh = uint(bg[2]) | (uint(bg[3]) << 8u) | (uint(bg[4]) << 16u) | (uint(bg[5]) << 24u);
                        const uchar qb = bg[6u + (lane & 15u)];
                        const uint qlow = (lane < 16u) ? uint(qb & 15u) : uint(qb >> 4u);
                        const uint qhi = ((qh >> lane) & 1u) << 4u;
                        wv = d * float(int(qlow | qhi) - 16);
                    }
                }
                smem_w[lane * 33u + wn] = wv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 4u; ++kk) {
                simdgroup_float8x8 frag_a;
                simdgroup_load(frag_a, smem_a + (sg * 8u) * 33u + kk * 8u, 33ul);
                #pragma clang loop unroll(full)
                for (uint nt = 0u; nt < 4u; ++nt) {
                    simdgroup_float8x8 frag_b;
                    simdgroup_load(frag_b, smem_w + (kk * 8u) * 33u + nt * 8u, 33ul);
                    simdgroup_multiply_accumulate(acc[nt], frag_a, frag_b, acc[nt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint nt = 0u; nt < 4u; ++nt) {
        simdgroup_store(acc[nt], smem_a + (sg * 8u) * 33u + nt * 8u, 33ul);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) {
        const uint idx = tid + u * 128u;
        const uint r = idx >> 5u;
        const uint c = idx & 31u;
        const uint gm = m0 + r;
        const uint gn = n0 + c;
        if (gm < M && gn < N) {
            float v = smem_a[r * 33u + c];
            if (has_bias != 0u) {
                v += float(bias[ulong(gn) * ulong(stride_bias)]);
            }
            C[ulong(gm) * ulong(N) + ulong(gn)] = T(v);
        }
    }
}

[[kernel]] void gguf_qmm_bf16(device const bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* bias [[buffer(2)]], device bfloat* C [[buffer(3)]], constant QmvParams& p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float smem_a[32 * 33];
    threadgroup float smem_w[32 * 33];
    gguf_qmm_body<bfloat>(A, W, bias, C, p, tid, sg, lane, tgid, smem_a, smem_w);
}
[[kernel]] void gguf_qmm_f16(device const half* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* bias [[buffer(2)]], device half* C [[buffer(3)]], constant QmvParams& p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float smem_a[32 * 33];
    threadgroup float smem_w[32 * 33];
    gguf_qmm_body<half>(A, W, bias, C, p, tid, sg, lane, tgid, smem_a, smem_w);
}
[[kernel]] void gguf_qmm_f32(device const float* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* bias [[buffer(2)]], device float* C [[buffer(3)]], constant QmvParams& p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float smem_a[32 * 33];
    threadgroup float smem_w[32 * 33];
    gguf_qmm_body<float>(A, W, bias, C, p, tid, sg, lane, tgid, smem_a, smem_w);
}

[[kernel]] void gguf_dequant_bf16(device const uchar* src [[buffer(0)]], device bfloat* dst [[buffer(1)]], constant DequantParams& p [[buffer(2)]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gguf_dequant_body<bfloat>(src, dst, p, tid, sg, lane, tgid);
}
[[kernel]] void gguf_dequant_f16(device const uchar* src [[buffer(0)]], device half* dst [[buffer(1)]], constant DequantParams& p [[buffer(2)]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gguf_dequant_body<half>(src, dst, p, tid, sg, lane, tgid);
}
[[kernel]] void gguf_dequant_f32(device const uchar* src [[buffer(0)]], device float* dst [[buffer(1)]], constant DequantParams& p [[buffer(2)]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gguf_dequant_body<float>(src, dst, p, tid, sg, lane, tgid);
}
