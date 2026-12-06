#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct LinearParams {
    uint M;
    uint N;
    uint K;
    uint lda;
    uint ldb;
    uint ldc;
    uint stride_bias;
    uint has_bias;
    uint b_elem_rem;
    uint _pad0;
};

inline int2 swizzle_tile_2d_opt(uint2 tgid, int M, int N, int bm, int bn, int K, uint group_m_override) {
    const int num_m = (M + bm - 1) / bm;
    const int num_n = (N + bn - 1) / bn;
    const int pid = int(tgid.y) * num_n + int(tgid.x);
    const int group_m = (group_m_override > 0u)
        ? int(group_m_override)
        : ((K >= 8192) ? ((bm >= 128) ? 2 : 4) : 8);
    const int num_pid_in_group = group_m * num_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * group_m;
    const int group_size_m = min(num_m - first_pid_m, group_m);
    const int pid_in_group = pid % num_pid_in_group;
    const int tm = first_pid_m + (pid_in_group % group_size_m);
    const int tn = pid_in_group / group_size_m;
    return int2(tn * bn, tm * bm);
}

inline int2 swizzle_tile_2d(uint2 tgid, int M, int N, int bm, int bn, int K) {
    return swizzle_tile_2d_opt(tgid, M, N, bm, bn, K, 0u);
}

template <typename T, bool TransposeB, int BM = 64, int BN = 64>
inline void mpp_linear_body(
    device T* A_ptr,
    device T* B_ptr,
    device const T* bias_ptr,
    device T* C_ptr,
    constant LinearParams& p,
    uint2 tgid
) {
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    if (M <= 0 || N <= 0) {
        return;
    }
    const int2 mn0 = swizzle_tile_2d_opt(tgid, M, N, BM, BN, K, p._pad0);
    const int n0 = mn0.x;
    const int m0 = mn0.y;
    if (m0 >= M || n0 >= N) {
        return;
    }
    B_ptr += ulong(p.b_elem_rem);

    const int lda = int(p.lda);
    const int ldb = int(p.ldb);
    const int ldc = int(p.ldc);
    const int sb = int(p.stride_bias);
    const bool has_bias = p.has_bias != 0;
    const bool inside = (m0 + BM <= M) && (n0 + BN <= N);

    auto A = tensor<device T, dextents<int, 2>, tensor_inline>(
        A_ptr, dextents<int, 2>(K, M), array<int, 2>{1, lda});

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, TransposeB, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    if constexpr (TransposeB) {
        if (inside) {
            auto tA = tensor<device T, extents<int, dynamic_extent, BM>, tensor_inline>(
                A_ptr + ulong(m0) * ulong(lda), extents<int, dynamic_extent, BM>(K), array<int, 2>{1, lda});
            auto tB = tensor<device T, extents<int, dynamic_extent, BN>, tensor_inline>(
                B_ptr + ulong(n0) * ulong(ldb), extents<int, dynamic_extent, BN>(K), array<int, 2>{1, ldb});
            auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] = 0.0f;
                }
            }
            op.run(tA, tB, cT);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coord = cT.get_multidimensional_index(i);
                    int gn = n0 + coord[0];
                    int gm = m0 + coord[1];
                    float v = cT[i];
                    if (has_bias) {
                        v += float(bias_ptr[gn * sb]);
                    }
                    C_ptr[gm * ldc + gn] = T(v);
                }
            }
        } else {
            auto B = tensor<device T, dextents<int, 2>, tensor_inline>(
                B_ptr, dextents<int, 2>(K, N), array<int, 2>{1, ldb});
            auto mA = A.slice(0, m0);
            auto mB = B.slice(0, n0);
            auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] = 0.0f;
                }
            }
            op.run(mA, mB, cT);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coord = cT.get_multidimensional_index(i);
                    int gn = n0 + coord[0];
                    int gm = m0 + coord[1];
                    if (gm < M && gn < N) {
                        float v = cT[i];
                        if (has_bias) {
                            v += float(bias_ptr[gn * sb]);
                        }
                        C_ptr[gm * ldc + gn] = T(v);
                    }
                }
            }
        }
    } else {
        if (inside) {
            auto tA = tensor<device T, extents<int, dynamic_extent, BM>, tensor_inline>(
                A_ptr + ulong(m0) * ulong(lda), extents<int, dynamic_extent, BM>(K), array<int, 2>{1, lda});
            auto tB = tensor<device T, extents<int, BN, dynamic_extent>, tensor_inline>(
                B_ptr + ulong(n0), extents<int, BN, dynamic_extent>(K), array<int, 2>{1, ldb});
            auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] = 0.0f;
                }
            }
            op.run(tA, tB, cT);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coord = cT.get_multidimensional_index(i);
                    int gn = n0 + coord[0];
                    int gm = m0 + coord[1];
                    float v = cT[i];
                    if (has_bias) {
                        v += float(bias_ptr[gn * sb]);
                    }
                    C_ptr[gm * ldc + gn] = T(v);
                }
            }
        } else {
            auto B = tensor<device T, dextents<int, 2>, tensor_inline>(
                B_ptr, dextents<int, 2>(N, K), array<int, 2>{1, ldb});
            auto mA = A.slice(0, m0);
            auto mB = B.slice(n0, 0);
            auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] = 0.0f;
                }
            }
            op.run(mA, mB, cT);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coord = cT.get_multidimensional_index(i);
                    int gn = n0 + coord[0];
                    int gm = m0 + coord[1];
                    if (gm < M && gn < N) {
                        float v = cT[i];
                        if (has_bias) {
                            v += float(bias_ptr[gn * sb]);
                        }
                        C_ptr[gm * ldc + gn] = T(v);
                    }
                }
            }
        }
    }
}

template <typename T, bool TransposeB>
inline void mpp_linear_swiglu_body(
    device T* A_ptr,
    device T* B_ptr,
    device T* Y_ptr,
    constant LinearParams& p,
    uint2 tgid
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    const int M = int(p.M);
    const int N = int(p.N);
    const int width = N >> 1;
    const int K = int(p.K);
    if (M <= 0 || width <= 0) {
        return;
    }
    const int2 mw0 = swizzle_tile_2d(tgid, M, width, BM, BN, K);
    const int w0 = mw0.x;
    const int m0 = mw0.y;
    if (m0 >= M || w0 >= width) {
        return;
    }
    B_ptr += ulong(p.b_elem_rem);

    const int lda = int(p.lda);
    const int ldb = int(p.ldb);
    const int ldy = int(p.ldc);
    const bool inside = (m0 + BM <= M) && (w0 + BN <= width);

    auto A = tensor<device T, dextents<int, 2>, tensor_inline>(
        A_ptr, dextents<int, 2>(K, M), array<int, 2>{1, lda});

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, TransposeB, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    if constexpr (TransposeB) {
        if (inside) {
            auto tA = tensor<device T, extents<int, dynamic_extent, BM>, tensor_inline>(
                A_ptr + ulong(m0) * ulong(lda), extents<int, dynamic_extent, BM>(K), array<int, 2>{1, lda});
            auto tBg = tensor<device T, extents<int, dynamic_extent, BN>, tensor_inline>(
                B_ptr + ulong(w0) * ulong(ldb), extents<int, dynamic_extent, BN>(K), array<int, 2>{1, ldb});
            auto tBu = tensor<device T, extents<int, dynamic_extent, BN>, tensor_inline>(
                B_ptr + ulong(width + w0) * ulong(ldb), extents<int, dynamic_extent, BN>(K), array<int, 2>{1, ldb});
            auto cG = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
            auto cU = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
                if (cG.is_valid_element(i)) {
                    cG[i] = 0.0f;
                    cU[i] = 0.0f;
                }
            }
            op.run(tA, tBg, cG);
            op.run(tA, tBu, cU);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
                if (cG.is_valid_element(i)) {
                    auto coord = cG.get_multidimensional_index(i);
                    const int gw = w0 + coord[0];
                    const int gm = m0 + coord[1];
                    const float gv = float(T(cG[i]));
                    const T ut = T(cU[i]);
                    const T sg = T(gv / (1.0f + exp(-gv)));
                    Y_ptr[gm * ldy + gw] = T(float(sg) * float(ut));
                }
            }
        } else {
            auto B = tensor<device T, dextents<int, 2>, tensor_inline>(
                B_ptr, dextents<int, 2>(K, N), array<int, 2>{1, ldb});
            auto mA = A.slice(0, m0);
            auto mBg = B.slice(0, w0);
            auto mBu = B.slice(0, width + w0);
            auto cG = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mBg), float>();
            auto cU = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mBu), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
                if (cG.is_valid_element(i)) {
                    cG[i] = 0.0f;
                    cU[i] = 0.0f;
                }
            }
            op.run(mA, mBg, cG);
            op.run(mA, mBu, cU);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
                if (cG.is_valid_element(i)) {
                    auto coord = cG.get_multidimensional_index(i);
                    const int gw = w0 + coord[0];
                    const int gm = m0 + coord[1];
                    if (gm < M && gw < width) {
                        const float gv = float(T(cG[i]));
                        const T ut = T(cU[i]);
                        const T sg = T(gv / (1.0f + exp(-gv)));
                        Y_ptr[gm * ldy + gw] = T(float(sg) * float(ut));
                    }
                }
            }
        }
    } else {
        if (inside) {
            auto tA = tensor<device T, extents<int, dynamic_extent, BM>, tensor_inline>(
                A_ptr + ulong(m0) * ulong(lda), extents<int, dynamic_extent, BM>(K), array<int, 2>{1, lda});
            auto tBg = tensor<device T, extents<int, BN, dynamic_extent>, tensor_inline>(
                B_ptr + ulong(w0), extents<int, BN, dynamic_extent>(K), array<int, 2>{1, ldb});
            auto tBu = tensor<device T, extents<int, BN, dynamic_extent>, tensor_inline>(
                B_ptr + ulong(width + w0), extents<int, BN, dynamic_extent>(K), array<int, 2>{1, ldb});
            auto cG = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
            auto cU = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
                if (cG.is_valid_element(i)) {
                    cG[i] = 0.0f;
                    cU[i] = 0.0f;
                }
            }
            op.run(tA, tBg, cG);
            op.run(tA, tBu, cU);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
                if (cG.is_valid_element(i)) {
                    auto coord = cG.get_multidimensional_index(i);
                    const int gw = w0 + coord[0];
                    const int gm = m0 + coord[1];
                    const float gv = float(T(cG[i]));
                    const T ut = T(cU[i]);
                    const T sg = T(gv / (1.0f + exp(-gv)));
                    Y_ptr[gm * ldy + gw] = T(float(sg) * float(ut));
                }
            }
        } else {
            auto B = tensor<device T, dextents<int, 2>, tensor_inline>(
                B_ptr, dextents<int, 2>(N, K), array<int, 2>{1, ldb});
            auto mA = A.slice(0, m0);
            auto mBg = B.slice(w0, 0);
            auto mBu = B.slice(width + w0, 0);
            auto cG = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mBg), float>();
            auto cU = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mBu), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
                if (cG.is_valid_element(i)) {
                    cG[i] = 0.0f;
                    cU[i] = 0.0f;
                }
            }
            op.run(mA, mBg, cG);
            op.run(mA, mBu, cU);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
                if (cG.is_valid_element(i)) {
                    auto coord = cG.get_multidimensional_index(i);
                    const int gw = w0 + coord[0];
                    const int gm = m0 + coord[1];
                    if (gm < M && gw < width) {
                        const float gv = float(T(cG[i]));
                        const T ut = T(cU[i]);
                        const T sg = T(gv / (1.0f + exp(-gv)));
                        Y_ptr[gm * ldy + gw] = T(float(sg) * float(ut));
                    }
                }
            }
        }
    }
}

[[kernel]] void mpp_bf16_row(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device const bfloat* bias [[buffer(2)]], device bfloat* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<bfloat, false, 64, 64>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_bf16_col(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device const bfloat* bias [[buffer(2)]], device bfloat* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<bfloat, true, 64, 64>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_f16_row(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const half* bias [[buffer(2)]], device half* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<half, false, 64, 64>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_f16_col(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const half* bias [[buffer(2)]], device half* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<half, true, 64, 64>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_f32_row(device float* A [[buffer(0)]], device float* B [[buffer(1)]], device const float* bias [[buffer(2)]], device float* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<float, false, 64, 64>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_f32_col(device float* A [[buffer(0)]], device float* B [[buffer(1)]], device const float* bias [[buffer(2)]], device float* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<float, true, 64, 64>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_bf16_row_64x128(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device const bfloat* bias [[buffer(2)]], device bfloat* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<bfloat, false, 64, 128>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_bf16_col_64x128(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device const bfloat* bias [[buffer(2)]], device bfloat* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<bfloat, true, 64, 128>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_f16_row_64x128(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const half* bias [[buffer(2)]], device half* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<half, false, 64, 128>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_f16_col_64x128(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const half* bias [[buffer(2)]], device half* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<half, true, 64, 128>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_f32_row_64x128(device float* A [[buffer(0)]], device float* B [[buffer(1)]], device const float* bias [[buffer(2)]], device float* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<float, false, 64, 128>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_f32_col_64x128(device float* A [[buffer(0)]], device float* B [[buffer(1)]], device const float* bias [[buffer(2)]], device float* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<float, true, 64, 128>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_bf16_row_128x64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device const bfloat* bias [[buffer(2)]], device bfloat* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<bfloat, false, 128, 64>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_bf16_col_128x64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device const bfloat* bias [[buffer(2)]], device bfloat* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<bfloat, true, 128, 64>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_f16_row_128x64(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const half* bias [[buffer(2)]], device half* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<half, false, 128, 64>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_f16_col_128x64(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const half* bias [[buffer(2)]], device half* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<half, true, 128, 64>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_f32_row_128x64(device float* A [[buffer(0)]], device float* B [[buffer(1)]], device const float* bias [[buffer(2)]], device float* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<float, false, 128, 64>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_f32_col_128x64(device float* A [[buffer(0)]], device float* B [[buffer(1)]], device const float* bias [[buffer(2)]], device float* C [[buffer(3)]], constant LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_body<float, true, 128, 64>(A, B, bias, C, p, tgid);
}
[[kernel]] void mpp_swiglu_bf16_row(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device bfloat* Y [[buffer(2)]], constant LinearParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_swiglu_body<bfloat, false>(A, B, Y, p, tgid);
}
[[kernel]] void mpp_swiglu_bf16_col(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device bfloat* Y [[buffer(2)]], constant LinearParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_swiglu_body<bfloat, true>(A, B, Y, p, tgid);
}
[[kernel]] void mpp_swiglu_f16_row(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device half* Y [[buffer(2)]], constant LinearParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_swiglu_body<half, false>(A, B, Y, p, tgid);
}
[[kernel]] void mpp_swiglu_f16_col(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device half* Y [[buffer(2)]], constant LinearParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_swiglu_body<half, true>(A, B, Y, p, tgid);
}
[[kernel]] void mpp_swiglu_f32_row(device float* A [[buffer(0)]], device float* B [[buffer(1)]], device float* Y [[buffer(2)]], constant LinearParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_swiglu_body<float, false>(A, B, Y, p, tgid);
}
[[kernel]] void mpp_swiglu_f32_col(device float* A [[buffer(0)]], device float* B [[buffer(1)]], device float* Y [[buffer(2)]], constant LinearParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_swiglu_body<float, true>(A, B, Y, p, tgid);
}

struct LinearAdaLnGateParams {
    uint M;
    uint N;
    uint K;
    uint lda;
    uint ldb;
    uint ldc;
    uint num_segs;
    uint gate_slot;
    uint seg_ends[16];
    uint seg_rows[16];
};

template <typename T, int BM = 64, int BN = 128>
inline void mpp_linear_adaln_gate_col_body(
    device T* A_ptr,
    device T* B_ptr,
    device const T* X_res,
    device const T* M_ptr,
    device T* Y_ptr,
    constant LinearAdaLnGateParams& gp,
    uint2 tgid
) {
    const int M = int(gp.M);
    const int N = int(gp.N);
    const int K = int(gp.K);
    if (M <= 0 || N <= 0) {
        return;
    }
    const uint gate_slot = gp.gate_slot & 0xFFu;
    const uint group_m_override = gp.gate_slot >> 8u;
    const int2 mn0 = swizzle_tile_2d_opt(tgid, M, N, BM, BN, K, group_m_override);
    const int n0 = mn0.x;
    const int m0 = mn0.y;
    if (m0 >= M || n0 >= N) {
        return;
    }
    const int lda = int(gp.lda);
    const int ldb = int(gp.ldb);
    const int ldc = int(gp.ldc);
    const bool inside = (m0 + BM <= M) && (n0 + BN <= N);

    uint tile_s0 = 0u;
    uint tile_s1 = 0u;
    uint tile_seg0 = gp.seg_rows[0];
    for (uint s = 0u; s < gp.num_segs; ++s) {
        if (uint(m0) < gp.seg_ends[s]) {
            tile_s0 = s;
            tile_seg0 = gp.seg_rows[s];
            break;
        }
    }
    const uint m_end = uint(min(m0 + BM - 1, M - 1));
    for (uint s = 0u; s < gp.num_segs; ++s) {
        if (m_end < gp.seg_ends[s]) {
            tile_s1 = s;
            break;
        }
    }
    const bool uniform_seg = (tile_s0 == tile_s1);

    auto A = tensor<device T, dextents<int, 2>, tensor_inline>(
        A_ptr, dextents<int, 2>(K, M), array<int, 2>{1, lda});

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    if (inside) {
        auto tA = tensor<device T, extents<int, dynamic_extent, BM>, tensor_inline>(
            A_ptr + ulong(m0) * ulong(lda), extents<int, dynamic_extent, BM>(K), array<int, 2>{1, lda});
        auto tB = tensor<device T, extents<int, dynamic_extent, BN>, tensor_inline>(
            B_ptr + ulong(n0) * ulong(ldb), extents<int, dynamic_extent, BN>(K), array<int, 2>{1, ldb});
        auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
            }
        }
        op.run(tA, tB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coord = cT.get_multidimensional_index(i);
                const int gn = n0 + coord[0];
                const int gm = m0 + coord[1];
                const T other_v = T(cT[i]);
                uint m_row = tile_seg0;
                if (!uniform_seg) {
                    m_row = gp.seg_rows[0];
                    for (uint s = 0u; s < gp.num_segs; ++s) {
                        if (uint(gm) < gp.seg_ends[s]) {
                            m_row = gp.seg_rows[s];
                            break;
                        }
                    }
                }
                const ulong x_idx = ulong(gm) * ulong(ldc) + ulong(gn);
                const ulong g_idx = (ulong(m_row) * 6ul + ulong(gate_slot)) * ulong(N) + ulong(gn);
                Y_ptr[x_idx] = T(float(X_res[x_idx]) + float(other_v) * float(M_ptr[g_idx]));
            }
        }
    } else {
        auto B = tensor<device T, dextents<int, 2>, tensor_inline>(
            B_ptr, dextents<int, 2>(K, N), array<int, 2>{1, ldb});
        auto mA = A.slice(0, m0);
        auto mB = B.slice(0, n0);
        auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
            }
        }
        op.run(mA, mB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coord = cT.get_multidimensional_index(i);
                const int gn = n0 + coord[0];
                const int gm = m0 + coord[1];
                if (gm < M && gn < N) {
                    const T other_v = T(cT[i]);
                    uint m_row = tile_seg0;
                    if (!uniform_seg) {
                        m_row = gp.seg_rows[0];
                        for (uint s = 0u; s < gp.num_segs; ++s) {
                            if (uint(gm) < gp.seg_ends[s]) {
                                m_row = gp.seg_rows[s];
                                break;
                            }
                        }
                    }
                    const ulong x_idx = ulong(gm) * ulong(ldc) + ulong(gn);
                    const ulong g_idx = (ulong(m_row) * 6ul + ulong(gate_slot)) * ulong(N) + ulong(gn);
                    Y_ptr[x_idx] = T(float(X_res[x_idx]) + float(other_v) * float(M_ptr[g_idx]));
                }
            }
        }
    }
}

[[kernel]] void mpp_bf16_col_gated(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device const bfloat* X_res [[buffer(2)]], device const bfloat* M_ptr [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant LinearAdaLnGateParams& gp [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_adaln_gate_col_body<bfloat, 64, 64>(A, B, X_res, M_ptr, Y, gp, tgid);
}
[[kernel]] void mpp_f16_col_gated(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const half* X_res [[buffer(2)]], device const half* M_ptr [[buffer(3)]], device half* Y [[buffer(4)]], constant LinearAdaLnGateParams& gp [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_adaln_gate_col_body<half, 64, 64>(A, B, X_res, M_ptr, Y, gp, tgid);
}
[[kernel]] void mpp_bf16_col_64x128_gated(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device const bfloat* X_res [[buffer(2)]], device const bfloat* M_ptr [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant LinearAdaLnGateParams& gp [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_adaln_gate_col_body<bfloat, 64, 128>(A, B, X_res, M_ptr, Y, gp, tgid);
}
[[kernel]] void mpp_f16_col_64x128_gated(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const half* X_res [[buffer(2)]], device const half* M_ptr [[buffer(3)]], device half* Y [[buffer(4)]], constant LinearAdaLnGateParams& gp [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_adaln_gate_col_body<half, 64, 128>(A, B, X_res, M_ptr, Y, gp, tgid);
}
[[kernel]] void mpp_bf16_col_128x64_gated(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device const bfloat* X_res [[buffer(2)]], device const bfloat* M_ptr [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant LinearAdaLnGateParams& gp [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_adaln_gate_col_body<bfloat, 128, 64>(A, B, X_res, M_ptr, Y, gp, tgid);
}
[[kernel]] void mpp_f16_col_128x64_gated(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const half* X_res [[buffer(2)]], device const half* M_ptr [[buffer(3)]], device half* Y [[buffer(4)]], constant LinearAdaLnGateParams& gp [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_linear_adaln_gate_col_body<half, 128, 64>(A, B, X_res, M_ptr, Y, gp, tgid);
}

struct SplitParams {
    uint rows;
    uint cols;
    uint ld_src;
    uint grid_x;
};

[[kernel]] void split_f32_to_bf16_2d(
    device const float* src [[buffer(0)]],
    device bfloat* dst_hi [[buffer(1)]],
    device bfloat* dst_lo [[buffer(2)]],
    constant SplitParams& sp [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const ulong tg_lin = ulong(tgid.y) * ulong(sp.grid_x) + ulong(tgid.x);
    const ulong idx = tg_lin * 256ul + ulong(tid);
    const ulong total = ulong(sp.rows) * ulong(sp.cols);
    if (idx >= total) {
        return;
    }
    const ulong r = idx / ulong(sp.cols);
    const ulong c = idx % ulong(sp.cols);
    const float x = src[r * ulong(sp.ld_src) + c];
    const bfloat hi = bfloat(x);
    const float rem = x - float(hi);
    const bfloat lo = isfinite(rem) ? bfloat(rem) : bfloat(0.0f);
    dst_hi[idx] = hi;
    dst_lo[idx] = lo;
}

template <bool TransposeB>
inline void mpp_ozaki3_body(
    device bfloat* A0_ptr,
    device bfloat* A1_ptr,
    device bfloat* B0_ptr,
    device bfloat* B1_ptr,
    device const float* bias_ptr,
    device float* C_ptr,
    constant LinearParams& p,
    uint2 tgid
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) {
        return;
    }

    const int ldc = int(p.ldc);
    const int sb = int(p.stride_bias);
    const bool has_bias = p.has_bias != 0;

    auto A0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        A0_ptr, dextents<int, 2>(K, M), array<int, 2>{1, K});
    auto A1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        A1_ptr, dextents<int, 2>(K, M), array<int, 2>{1, K});
    auto mA0 = A0.slice(0, m0);
    auto mA1 = A1.slice(0, m0);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, TransposeB, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    if constexpr (TransposeB) {
        auto B0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            B0_ptr, dextents<int, 2>(K, N), array<int, 2>{1, K});
        auto B1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            B1_ptr, dextents<int, 2>(K, N), array<int, 2>{1, K});
        auto mB0 = B0.slice(0, n0);
        auto mB1 = B1.slice(0, n0);

        auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
        auto tT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
                tT[i] = 0.0f;
            }
        }
        op.run(mA0, mB0, cT);
        op.run(mA0, mB1, tT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] += tT[i];
                tT[i] = 0.0f;
            }
        }
        op.run(mA1, mB0, tT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coord = cT.get_multidimensional_index(i);
                int gn = n0 + coord[0];
                int gm = m0 + coord[1];
                if (gm < M && gn < N) {
                    float v = cT[i] + tT[i];
                    if (has_bias) {
                        v += bias_ptr[gn * sb];
                    }
                    C_ptr[gm * ldc + gn] = v;
                }
            }
        }
    } else {
        auto B0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            B0_ptr, dextents<int, 2>(N, K), array<int, 2>{1, N});
        auto B1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            B1_ptr, dextents<int, 2>(N, K), array<int, 2>{1, N});
        auto mB0 = B0.slice(n0, 0);
        auto mB1 = B1.slice(n0, 0);

        auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
        auto tT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
                tT[i] = 0.0f;
            }
        }
        op.run(mA0, mB0, cT);
        op.run(mA0, mB1, tT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] += tT[i];
                tT[i] = 0.0f;
            }
        }
        op.run(mA1, mB0, tT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coord = cT.get_multidimensional_index(i);
                int gn = n0 + coord[0];
                int gm = m0 + coord[1];
                if (gm < M && gn < N) {
                    float v = cT[i] + tT[i];
                    if (has_bias) {
                        v += bias_ptr[gn * sb];
                    }
                    C_ptr[gm * ldc + gn] = v;
                }
            }
        }
    }
}

[[kernel]] void mpp_f32_ozaki3_row(device bfloat* A0 [[buffer(0)]], device bfloat* A1 [[buffer(1)]], device bfloat* B0 [[buffer(2)]], device bfloat* B1 [[buffer(3)]], device const float* bias [[buffer(4)]], device float* C [[buffer(5)]], constant LinearParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_ozaki3_body<false>(A0, A1, B0, B1, bias, C, p, tgid);
}
[[kernel]] void mpp_f32_ozaki3_col(device bfloat* A0 [[buffer(0)]], device bfloat* A1 [[buffer(1)]], device bfloat* B0 [[buffer(2)]], device bfloat* B1 [[buffer(3)]], device const float* bias [[buffer(4)]], device float* C [[buffer(5)]], constant LinearParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_ozaki3_body<true>(A0, A1, B0, B1, bias, C, p, tgid);
}

[[kernel]] void cast_f32_to_f16_rowscaled(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    device float* row_scales [[buffer(2)]],
    constant SplitParams& sp [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint r = tgid.y * sp.grid_x + tgid.x;
    if (r >= sp.rows) {
        return;
    }
    const uint cols = sp.cols;
    device const float* row_in = src + ulong(r) * ulong(sp.ld_src);
    device half* row_out = dst + ulong(r) * ulong(cols);
    const bool vec4_ok = ((cols & 3u) == 0u)
        && ((reinterpret_cast<ulong>(row_in) & 15ul) == 0ul)
        && ((reinterpret_cast<ulong>(row_out) & 7ul) == 0ul);
    float local_max = 0.0f;
    if (vec4_ok) {
        const uint cols4 = cols >> 2u;
        device const float4* row_in4 = reinterpret_cast<device const float4*>(row_in);
        for (uint c4 = tid; c4 < cols4; c4 += 256u) {
            const float4 v4 = fabs(row_in4[c4]);
            if (isfinite(v4.x)) { local_max = max(local_max, v4.x); }
            if (isfinite(v4.y)) { local_max = max(local_max, v4.y); }
            if (isfinite(v4.z)) { local_max = max(local_max, v4.z); }
            if (isfinite(v4.w)) { local_max = max(local_max, v4.w); }
        }
    } else {
        for (uint c = tid; c < cols; c += 256u) {
            float v = fabs(row_in[c]);
            if (isfinite(v)) {
                local_max = max(local_max, v);
            }
        }
    }
    float sg_max = simd_max(local_max);
    threadgroup float smem_max[8];
    if (lane == 0u) {
        smem_max[sg] = sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float rmax = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            rmax = max(rmax, smem_max[i]);
        }
        float sc = (rmax > 16384.0f) ? (rmax * (1.0f / 16384.0f)) : 1.0f;
        smem_max[0] = sc;
        row_scales[r] = sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = 1.0f / smem_max[0];
    if (vec4_ok) {
        const uint cols4 = cols >> 2u;
        device const float4* row_in4 = reinterpret_cast<device const float4*>(row_in);
        device half4* row_out4 = reinterpret_cast<device half4*>(row_out);
        for (uint c4 = tid; c4 < cols4; c4 += 256u) {
            row_out4[c4] = half4(row_in4[c4] * inv_sc);
        }
    } else {
        for (uint c = tid; c < cols; c += 256u) {
            row_out[c] = half(row_in[c] * inv_sc);
        }
    }
}

template <bool TransposeB, int BM = 64, int BN = 64>
inline void mpp_f16w_f32_body(
    device half* A_ptr,
    device half* B_ptr,
    device const float* row_scales,
    device const float* bias_ptr,
    device float* C_ptr,
    constant LinearParams& p,
    uint2 tgid
) {
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    if (M <= 0 || N <= 0) {
        return;
    }
    const int2 mn0 = swizzle_tile_2d_opt(tgid, M, N, BM, BN, K, p._pad0);
    const int n0 = mn0.x;
    const int m0 = mn0.y;
    if (m0 >= M || n0 >= N) {
        return;
    }
    B_ptr += ulong(p.b_elem_rem);
    const int ldb = int(p.ldb);
    const int ldc = int(p.ldc);
    const int sb = int(p.stride_bias);
    const bool has_bias = p.has_bias != 0;
    const bool inside = (m0 + BM <= M) && (n0 + BN <= N);

    auto A = tensor<device half, dextents<int, 2>, tensor_inline>(
        A_ptr, dextents<int, 2>(K, M), array<int, 2>{1, K});

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, TransposeB, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    if constexpr (TransposeB) {
        if (inside) {
            auto tA = tensor<device half, extents<int, dynamic_extent, BM>, tensor_inline>(
                A_ptr + ulong(m0) * ulong(K), extents<int, dynamic_extent, BM>(K), array<int, 2>{1, K});
            auto tB = tensor<device half, extents<int, dynamic_extent, BN>, tensor_inline>(
                B_ptr + ulong(n0) * ulong(ldb), extents<int, dynamic_extent, BN>(K), array<int, 2>{1, ldb});
            auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] = 0.0f;
                }
            }
            op.run(tA, tB, cT);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coord = cT.get_multidimensional_index(i);
                    int gn = n0 + coord[0];
                    int gm = m0 + coord[1];
                    float v = cT[i] * row_scales[gm];
                    if (has_bias) {
                        v += bias_ptr[gn * sb];
                    }
                    C_ptr[gm * ldc + gn] = v;
                }
            }
        } else {
            auto B = tensor<device half, dextents<int, 2>, tensor_inline>(
                B_ptr, dextents<int, 2>(K, N), array<int, 2>{1, ldb});
            auto mA = A.slice(0, m0);
            auto mB = B.slice(0, n0);
            auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] = 0.0f;
                }
            }
            op.run(mA, mB, cT);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coord = cT.get_multidimensional_index(i);
                    int gn = n0 + coord[0];
                    int gm = m0 + coord[1];
                    if (gm < M && gn < N) {
                        float v = cT[i] * row_scales[gm];
                        if (has_bias) {
                            v += bias_ptr[gn * sb];
                        }
                        C_ptr[gm * ldc + gn] = v;
                    }
                }
            }
        }
    } else {
        if (inside) {
            auto tA = tensor<device half, extents<int, dynamic_extent, BM>, tensor_inline>(
                A_ptr + ulong(m0) * ulong(K), extents<int, dynamic_extent, BM>(K), array<int, 2>{1, K});
            auto tB = tensor<device half, extents<int, BN, dynamic_extent>, tensor_inline>(
                B_ptr + ulong(n0), extents<int, BN, dynamic_extent>(K), array<int, 2>{1, ldb});
            auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] = 0.0f;
                }
            }
            op.run(tA, tB, cT);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coord = cT.get_multidimensional_index(i);
                    int gn = n0 + coord[0];
                    int gm = m0 + coord[1];
                    float v = cT[i] * row_scales[gm];
                    if (has_bias) {
                        v += bias_ptr[gn * sb];
                    }
                    C_ptr[gm * ldc + gn] = v;
                }
            }
        } else {
            auto B = tensor<device half, dextents<int, 2>, tensor_inline>(
                B_ptr, dextents<int, 2>(N, K), array<int, 2>{1, ldb});
            auto mA = A.slice(0, m0);
            auto mB = B.slice(n0, 0);
            auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] = 0.0f;
                }
            }
            op.run(mA, mB, cT);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coord = cT.get_multidimensional_index(i);
                    int gn = n0 + coord[0];
                    int gm = m0 + coord[1];
                    if (gm < M && gn < N) {
                        float v = cT[i] * row_scales[gm];
                        if (has_bias) {
                            v += bias_ptr[gn * sb];
                        }
                        C_ptr[gm * ldc + gn] = v;
                    }
                }
            }
        }
    }
}

[[kernel]] void mpp_f16w_f32_row(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const float* row_scales [[buffer(2)]], device const float* bias [[buffer(3)]], device float* C [[buffer(4)]], constant LinearParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_f16w_f32_body<false, 64, 64>(A, B, row_scales, bias, C, p, tgid);
}
[[kernel]] void mpp_f16w_f32_col(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const float* row_scales [[buffer(2)]], device const float* bias [[buffer(3)]], device float* C [[buffer(4)]], constant LinearParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_f16w_f32_body<true, 64, 64>(A, B, row_scales, bias, C, p, tgid);
}
[[kernel]] void mpp_f16w_f32_row_64x128(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const float* row_scales [[buffer(2)]], device const float* bias [[buffer(3)]], device float* C [[buffer(4)]], constant LinearParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_f16w_f32_body<false, 64, 128>(A, B, row_scales, bias, C, p, tgid);
}
[[kernel]] void mpp_f16w_f32_col_64x128(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const float* row_scales [[buffer(2)]], device const float* bias [[buffer(3)]], device float* C [[buffer(4)]], constant LinearParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_f16w_f32_body<true, 64, 128>(A, B, row_scales, bias, C, p, tgid);
}
[[kernel]] void mpp_f16w_f32_row_128x64(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const float* row_scales [[buffer(2)]], device const float* bias [[buffer(3)]], device float* C [[buffer(4)]], constant LinearParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_f16w_f32_body<false, 128, 64>(A, B, row_scales, bias, C, p, tgid);
}
[[kernel]] void mpp_f16w_f32_col_128x64(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const float* row_scales [[buffer(2)]], device const float* bias [[buffer(3)]], device float* C [[buffer(4)]], constant LinearParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_f16w_f32_body<true, 128, 64>(A, B, row_scales, bias, C, p, tgid);
}

template <int BM = 64, int BN = 128>
inline void mpp_f16w_f32_col_ls_res_body(
    device half* A_ptr,
    device half* B_ptr,
    device const float* row_scales,
    device const float* bias_ptr,
    device const float* X_res,
    device const float* scale_ptr,
    device float* Y_ptr,
    constant LinearParams& p,
    uint2 tgid
) {
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    if (M <= 0 || N <= 0) {
        return;
    }
    const int2 mn0 = swizzle_tile_2d_opt(tgid, M, N, BM, BN, K, p._pad0);
    const int n0 = mn0.x;
    const int m0 = mn0.y;
    if (m0 >= M || n0 >= N) {
        return;
    }
    B_ptr += ulong(p.b_elem_rem);
    const int ldb = int(p.ldb);
    const int ldc = int(p.ldc);
    const int sb = int(p.stride_bias);
    const bool has_bias = p.has_bias != 0;
    const bool inside = (m0 + BM <= M) && (n0 + BN <= N);

    auto A = tensor<device half, dextents<int, 2>, tensor_inline>(
        A_ptr, dextents<int, 2>(K, M), array<int, 2>{1, K});

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    if (inside) {
        auto tA = tensor<device half, extents<int, dynamic_extent, BM>, tensor_inline>(
            A_ptr + ulong(m0) * ulong(K), extents<int, dynamic_extent, BM>(K), array<int, 2>{1, K});
        auto tB = tensor<device half, extents<int, dynamic_extent, BN>, tensor_inline>(
            B_ptr + ulong(n0) * ulong(ldb), extents<int, dynamic_extent, BN>(K), array<int, 2>{1, ldb});
        auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
            }
        }
        op.run(tA, tB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coord = cT.get_multidimensional_index(i);
                const int gn = n0 + coord[0];
                const int gm = m0 + coord[1];
                float v = cT[i] * row_scales[gm];
                if (has_bias) {
                    v += bias_ptr[gn * sb];
                }
                const ulong idx = ulong(gm) * ulong(ldc) + ulong(gn);
                Y_ptr[idx] = X_res[idx] + v * scale_ptr[gn];
            }
        }
    } else {
        auto B = tensor<device half, dextents<int, 2>, tensor_inline>(
            B_ptr, dextents<int, 2>(K, N), array<int, 2>{1, ldb});
        auto mA = A.slice(0, m0);
        auto mB = B.slice(0, n0);
        auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
            }
        }
        op.run(mA, mB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coord = cT.get_multidimensional_index(i);
                const int gn = n0 + coord[0];
                const int gm = m0 + coord[1];
                if (gm < M && gn < N) {
                    float v = cT[i] * row_scales[gm];
                    if (has_bias) {
                        v += bias_ptr[gn * sb];
                    }
                    const ulong idx = ulong(gm) * ulong(ldc) + ulong(gn);
                    Y_ptr[idx] = X_res[idx] + v * scale_ptr[gn];
                }
            }
        }
    }
}

[[kernel]] void mpp_f16w_f32_col_ls_res(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const float* row_scales [[buffer(2)]], device const float* bias [[buffer(3)]], device const float* X_res [[buffer(4)]], device const float* scale_ptr [[buffer(5)]], device float* Y [[buffer(6)]], constant LinearParams& p [[buffer(7)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_f16w_f32_col_ls_res_body<64, 64>(A, B, row_scales, bias, X_res, scale_ptr, Y, p, tgid);
}
[[kernel]] void mpp_f16w_f32_col_64x128_ls_res(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const float* row_scales [[buffer(2)]], device const float* bias [[buffer(3)]], device const float* X_res [[buffer(4)]], device const float* scale_ptr [[buffer(5)]], device float* Y [[buffer(6)]], constant LinearParams& p [[buffer(7)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_f16w_f32_col_ls_res_body<64, 128>(A, B, row_scales, bias, X_res, scale_ptr, Y, p, tgid);
}

[[kernel]] void mpp_f16w_swiglu_f32_col(
    device half* A_ptr [[buffer(0)]],
    device half* B_ptr [[buffer(1)]],
    device const float* row_scales [[buffer(2)]],
    device const float* bias_ptr [[buffer(3)]],
    device float* Y_ptr [[buffer(4)]],
    constant LinearParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    const int M = int(p.M);
    const int N = int(p.N);
    const int width = N >> 1;
    const int K = int(p.K);
    if (M <= 0 || width <= 0) {
        return;
    }
    const int2 mw0 = swizzle_tile_2d_opt(tgid, M, width, BM, BN, K, p._pad0);
    const int w0 = mw0.x;
    const int m0 = mw0.y;
    if (m0 >= M || w0 >= width) {
        return;
    }
    B_ptr += ulong(p.b_elem_rem);

    const int ldb = int(p.ldb);
    const int ldy = int(p.ldc);
    const int sb = int(p.stride_bias);
    const bool has_bias = p.has_bias != 0;
    const bool inside = (m0 + BM <= M) && (w0 + BN <= width);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    if (inside) {
        auto tA = tensor<device half, extents<int, dynamic_extent, BM>, tensor_inline>(
            A_ptr + ulong(m0) * ulong(K), extents<int, dynamic_extent, BM>(K), array<int, 2>{1, K});
        auto tBg = tensor<device half, extents<int, dynamic_extent, BN>, tensor_inline>(
            B_ptr + ulong(w0) * ulong(ldb), extents<int, dynamic_extent, BN>(K), array<int, 2>{1, ldb});
        auto tBu = tensor<device half, extents<int, dynamic_extent, BN>, tensor_inline>(
            B_ptr + ulong(width + w0) * ulong(ldb), extents<int, dynamic_extent, BN>(K), array<int, 2>{1, ldb});
        auto cG = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
        auto cU = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                cG[i] = 0.0f;
                cU[i] = 0.0f;
            }
        }
        op.run(tA, tBg, cG);
        op.run(tA, tBu, cU);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto coord = cG.get_multidimensional_index(i);
                const int lw = coord[0];
                const int lm = coord[1];
                const int gw = w0 + lw;
                const int gm = m0 + lm;
                const float r_sc = row_scales[gm];
                float gv = cG[i] * r_sc;
                float uv = cU[i] * r_sc;
                if (has_bias) {
                    gv += bias_ptr[gw * sb];
                    uv += bias_ptr[(width + gw) * sb];
                }
                const float sv = (gv / (1.0f + exp(-gv))) * uv;
                Y_ptr[ulong(gm) * ulong(ldy) + ulong(gw)] = sv;
            }
        }
    } else {
        auto A = tensor<device half, dextents<int, 2>, tensor_inline>(
            A_ptr, dextents<int, 2>(K, M), array<int, 2>{1, K});
        auto B = tensor<device half, dextents<int, 2>, tensor_inline>(
            B_ptr, dextents<int, 2>(K, N), array<int, 2>{1, ldb});
        auto mA = A.slice(0, m0);
        auto mBg = B.slice(0, w0);
        auto mBu = B.slice(0, width + w0);
        auto cG = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mBg), float>();
        auto cU = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mBu), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                cG[i] = 0.0f;
                cU[i] = 0.0f;
            }
        }
        op.run(mA, mBg, cG);
        op.run(mA, mBu, cU);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto coord = cG.get_multidimensional_index(i);
                const int lw = coord[0];
                const int lm = coord[1];
                const int gw = w0 + lw;
                const int gm = m0 + lm;
                if (gm < M && gw < width) {
                    const float r_sc = row_scales[gm];
                    float gv = cG[i] * r_sc;
                    float uv = cU[i] * r_sc;
                    if (has_bias) {
                        gv += bias_ptr[gw * sb];
                        uv += bias_ptr[(width + gw) * sb];
                    }
                    const float sv = (gv / (1.0f + exp(-gv))) * uv;
                    Y_ptr[ulong(gm) * ulong(ldy) + ulong(gw)] = sv;
                }
            }
        }
    }
}

template <bool TransposeB>
inline void mpp_bf16w_f32_body(
    device bfloat* A0_ptr,
    device bfloat* A1_ptr,
    device bfloat* B_ptr,
    device const float* bias_ptr,
    device float* C_ptr,
    constant LinearParams& p,
    uint2 tgid
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) {
        return;
    }
    B_ptr += ulong(p.b_elem_rem);

    const int ldb = int(p.ldb);
    const int ldc = int(p.ldc);
    const int sb = int(p.stride_bias);
    const bool has_bias = p.has_bias != 0;

    auto A0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        A0_ptr, dextents<int, 2>(K, M), array<int, 2>{1, K});
    auto A1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        A1_ptr, dextents<int, 2>(K, M), array<int, 2>{1, K});
    auto mA0 = A0.slice(0, m0);
    auto mA1 = A1.slice(0, m0);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, TransposeB, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    if constexpr (TransposeB) {
        auto B = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            B_ptr, dextents<int, 2>(K, N), array<int, 2>{1, ldb});
        auto mB = B.slice(0, n0);
        auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB), float>();
        auto tT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
                tT[i] = 0.0f;
            }
        }
        op.run(mA0, mB, cT);
        op.run(mA1, mB, tT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coord = cT.get_multidimensional_index(i);
                int gn = n0 + coord[0];
                int gm = m0 + coord[1];
                if (gm < M && gn < N) {
                    float v = cT[i] + tT[i];
                    if (has_bias) {
                        v += bias_ptr[gn * sb];
                    }
                    C_ptr[gm * ldc + gn] = v;
                }
            }
        }
    } else {
        auto B = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            B_ptr, dextents<int, 2>(N, K), array<int, 2>{1, ldb});
        auto mB = B.slice(n0, 0);
        auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB), float>();
        auto tT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
                tT[i] = 0.0f;
            }
        }
        op.run(mA0, mB, cT);
        op.run(mA1, mB, tT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coord = cT.get_multidimensional_index(i);
                int gn = n0 + coord[0];
                int gm = m0 + coord[1];
                if (gm < M && gn < N) {
                    float v = cT[i] + tT[i];
                    if (has_bias) {
                        v += bias_ptr[gn * sb];
                    }
                    C_ptr[gm * ldc + gn] = v;
                }
            }
        }
    }
}

[[kernel]] void mpp_bf16w_f32_row(device bfloat* A0 [[buffer(0)]], device bfloat* A1 [[buffer(1)]], device bfloat* B [[buffer(2)]], device const float* bias [[buffer(3)]], device float* C [[buffer(4)]], constant LinearParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_bf16w_f32_body<false>(A0, A1, B, bias, C, p, tgid);
}
[[kernel]] void mpp_bf16w_f32_col(device bfloat* A0 [[buffer(0)]], device bfloat* A1 [[buffer(1)]], device bfloat* B [[buffer(2)]], device const float* bias [[buffer(3)]], device float* C [[buffer(4)]], constant LinearParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    mpp_bf16w_f32_body<true>(A0, A1, B, bias, C, p, tgid);
}

template <typename TW>
inline void gemv_w_f32_col_body(
    device const float* A_ptr,
    device const TW* B_ptr,
    device const float* bias_ptr,
    device float* C_ptr,
    constant LinearParams& p,
    uint sg,
    uint lane,
    uint2 tgid
) {
    const uint gn = tgid.x * 8u + sg;
    if (gn >= p.N) {
        return;
    }
    const uint M = p.M;
    const uint K = p.K;
    const ulong lda = ulong(p.lda);
    B_ptr += ulong(p.b_elem_rem);
    device const TW* w_row = B_ptr + ulong(gn) * ulong(p.ldb);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane * 4u; k < K; k += 128u) {
        const float w0 = float(w_row[k]);
        const float w1 = float(w_row[k + 1u]);
        const float w2 = float(w_row[k + 2u]);
        const float w3 = float(w_row[k + 3u]);
        for (uint m = 0u; m < M; ++m) {
            const float4 a4 = float4(*reinterpret_cast<device const packed_float4*>(
                A_ptr + ulong(m) * lda + ulong(k)));
            acc[m] = fma(a4.x, w0, acc[m]);
            acc[m] = fma(a4.y, w1, acc[m]);
            acc[m] = fma(a4.z, w2, acc[m]);
            acc[m] = fma(a4.w, w3, acc[m]);
        }
    }

    const float b_val = (p.has_bias != 0u)
        ? bias_ptr[ulong(gn) * ulong(p.stride_bias)]
        : 0.0f;
    const ulong ldc = ulong(p.ldc);
    for (uint m = 0u; m < M; ++m) {
        const float sum = simd_sum(acc[m]);
        if (lane == 0u) {
            C_ptr[ulong(m) * ldc + ulong(gn)] = sum + b_val;
        }
    }
}

[[kernel]] void gemv_bf16w_f32_col(
    device const float* A [[buffer(0)]],
    device const bfloat* B [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant LinearParams& p [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    gemv_w_f32_col_body<bfloat>(A, B, bias, C, p, sg, lane, tgid);
}

[[kernel]] void gemv_f16w_f32_col(
    device const float* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant LinearParams& p [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    gemv_w_f32_col_body<half>(A, B, bias, C, p, sg, lane, tgid);
}
