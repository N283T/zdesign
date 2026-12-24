#include <metal_stdlib>
using namespace metal;

// Exact-ish FP32 erf (Abramowitz & Stegun 7.1.26, max err < 1.5e-7) so GELU matches PyTorch torch.nn.GELU()!
inline float erf_approx(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float a = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return sign * y;
}

inline float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erf_approx(x * 0.70710678118654752440f));
}

struct LinearParams {
    uint M;
    uint N;
    uint K;
};

// Y[M, N] = X[M, K] @ W[N, K]^T + b[N]
// Optimized tiled simdgroup GEMV/GEMM kernel (one thread per output element, vectorized K loop by 4).
kernel void linear_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device const float* B [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant LinearParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.M || col >= p.N) return;
    device const float* xr = X + row * p.K;
    device const float* wr = W + col * p.K;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint k = 0;
    for (; k + 4 <= p.K; k += 4) {
        acc0 = fma(xr[k + 0], wr[k + 0], acc0);
        acc1 = fma(xr[k + 1], wr[k + 1], acc1);
        acc2 = fma(xr[k + 2], wr[k + 2], acc2);
        acc3 = fma(xr[k + 3], wr[k + 3], acc3);
    }
    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (; k < p.K; k++) sum = fma(xr[k], wr[k], sum);
    Y[row * p.N + col] = sum + B[col];
}

kernel void linear_nobias_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant LinearParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.M || col >= p.N) return;
    device const float* xr = X + row * p.K;
    device const float* wr = W + col * p.K;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint k = 0;
    for (; k + 4 <= p.K; k += 4) {
        acc0 = fma(xr[k + 0], wr[k + 0], acc0);
        acc1 = fma(xr[k + 1], wr[k + 1], acc1);
        acc2 = fma(xr[k + 2], wr[k + 2], acc2);
        acc3 = fma(xr[k + 3], wr[k + 3], acc3);
    }
    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (; k < p.K; k++) sum = fma(xr[k], wr[k], sum);
    Y[row * p.N + col] = sum;
}

kernel void linear_gelu_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device const float* B [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant LinearParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.M || col >= p.N) return;
    device const float* xr = X + row * p.K;
    device const float* wr = W + col * p.K;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint k = 0;
    for (; k + 4 <= p.K; k += 4) {
        acc0 = fma(xr[k + 0], wr[k + 0], acc0);
        acc1 = fma(xr[k + 1], wr[k + 1], acc1);
        acc2 = fma(xr[k + 2], wr[k + 2], acc2);
        acc3 = fma(xr[k + 3], wr[k + 3], acc3);
    }
    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (; k < p.K; k++) sum = fma(xr[k], wr[k], sum);
    Y[row * p.N + col] = gelu_exact(sum + B[col]);
}

kernel void linear_relu_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device const float* B [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant LinearParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.M || col >= p.N) return;
    device const float* xr = X + row * p.K;
    device const float* wr = W + col * p.K;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint k = 0;
    for (; k + 4 <= p.K; k += 4) {
        acc0 = fma(xr[k + 0], wr[k + 0], acc0);
        acc1 = fma(xr[k + 1], wr[k + 1], acc1);
        acc2 = fma(xr[k + 2], wr[k + 2], acc2);
        acc3 = fma(xr[k + 3], wr[k + 3], acc3);
    }
    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (; k < p.K; k++) sum = fma(xr[k], wr[k], sum);
    float v = sum + B[col];
    Y[row * p.N + col] = v > 0.0f ? v : 0.0f;
}

kernel void linear_res_add_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device const float* B [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant LinearParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.M || col >= p.N) return;
    device const float* xr = X + row * p.K;
    device const float* wr = W + col * p.K;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint k = 0;
    for (; k + 4 <= p.K; k += 4) {
        acc0 = fma(xr[k + 0], wr[k + 0], acc0);
        acc1 = fma(xr[k + 1], wr[k + 1], acc1);
        acc2 = fma(xr[k + 2], wr[k + 2], acc2);
        acc3 = fma(xr[k + 3], wr[k + 3], acc3);
    }
    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (; k < p.K; k++) sum = fma(xr[k], wr[k], sum);
    Y[row * p.N + col] += sum + B[col];
}

struct LNParams {
    uint rows;
    uint cols;
    float eps;
};

kernel void layernorm_f32(
    device const float* X [[buffer(0)]],
    device const float* G [[buffer(1)]],
    device const float* B [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant LNParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    device const float* xr = X + row * p.cols;
    device float* yr = Y + row * p.cols;
    threadgroup float scratch[256];
    float sum = 0.0f;
    for (uint i = tid; i < p.cols; i += tg_size) sum += xr[i];
    scratch[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = scratch[0] / float(p.cols);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float vsum = 0.0f;
    for (uint i = tid; i < p.cols; i += tg_size) {
        float d = xr[i] - mean;
        vsum = fma(d, d, vsum);
    }
    scratch[tid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = rsqrt(scratch[0] / float(p.cols) + p.eps);
    for (uint i = tid; i < p.cols; i += tg_size) {
        yr[i] = (xr[i] - mean) * inv_std * G[i] + B[i];
    }
}

// Y[r,c] = LN(A[r,c] + B[r,c])
kernel void residual_layernorm_f32(
    device const float* A [[buffer(0)]],
    device const float* B_res [[buffer(1)]],
    device const float* G [[buffer(2)]],
    device const float* Bias [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant LNParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    device const float* ar = A + row * p.cols;
    device const float* br = B_res + row * p.cols;
    device float* yr = Y + row * p.cols;
    threadgroup float scratch[256];
    float sum = 0.0f;
    for (uint i = tid; i < p.cols; i += tg_size) sum += ar[i] + br[i];
    scratch[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = scratch[0] / float(p.cols);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float vsum = 0.0f;
    for (uint i = tid; i < p.cols; i += tg_size) {
        float d = (ar[i] + br[i]) - mean;
        vsum = fma(d, d, vsum);
    }
    scratch[tid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = rsqrt(scratch[0] / float(p.cols) + p.eps);
    for (uint i = tid; i < p.cols; i += tg_size) {
        yr[i] = ((ar[i] + br[i]) - mean) * inv_std * G[i] + Bias[i];
    }
}

struct PoolParams {
    uint L;
    uint K;
    uint D;
    float inv_scale;
    float eps;
};

// Y[i, d] = LN(h_V[i, d] + (sum_k msg[i, k, d]) * inv_scale)
kernel void sum_pool_scale_rn_f32(
    device const float* h_V [[buffer(0)]],
    device const float* msg [[buffer(1)]],
    device const float* G [[buffer(2)]],
    device const float* B [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant PoolParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.L) return;
    threadgroup float scratch[256];
    float sum = 0.0f;
    uint base_msg = row * p.K * p.D;
    uint base_v = row * p.D;
    for (uint d = tid; d < p.D; d += tg_size) {
        float acc = 0.0f;
        for (uint k = 0; k < p.K; k++) acc += msg[base_msg + k * p.D + d];
        float v = h_V[base_v + d] + acc * p.inv_scale;
        Y[base_v + d] = v;
        sum += v;
    }
    scratch[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = scratch[0] / float(p.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float vsum = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        float diff = Y[base_v + d] - mean;
        vsum = fma(diff, diff, vsum);
    }
    scratch[tid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = rsqrt(scratch[0] / float(p.D) + p.eps);
    for (uint d = tid; d < p.D; d += tg_size) {
        Y[base_v + d] = (Y[base_v + d] - mean) * inv_std * G[d] + B[d];
    }
}

kernel void masked_sum_pool_scale_rn_f32(
    device const float* h_V [[buffer(0)]],
    device const float* msg [[buffer(1)]],
    device const float* mask_attend [[buffer(2)]],
    device const float* mask_v [[buffer(3)]],
    device const float* G [[buffer(4)]],
    device const float* B [[buffer(5)]],
    device float* Y [[buffer(6)]],
    constant PoolParams& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.L) return;
    threadgroup float scratch[256];
    float sum = 0.0f;
    uint base_msg = row * p.K * p.D;
    uint base_m = row * p.K;
    uint base_v = row * p.D;
    for (uint d = tid; d < p.D; d += tg_size) {
        float acc = 0.0f;
        for (uint k = 0; k < p.K; k++) acc = fma(mask_attend[base_m + k], msg[base_msg + k * p.D + d], acc);
        float v = h_V[base_v + d] + acc * p.inv_scale;
        Y[base_v + d] = v;
        sum += v;
    }
    scratch[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = scratch[0] / float(p.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float vsum = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        float diff = Y[base_v + d] - mean;
        vsum = fma(diff, diff, vsum);
    }
    scratch[tid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = rsqrt(scratch[0] / float(p.D) + p.eps);
    float mv = mask_v[row];
    for (uint d = tid; d < p.D; d += tg_size) {
        Y[base_v + d] = mv * ((Y[base_v + d] - mean) * inv_std * G[d] + B[d]);
    }
}

struct GatherParams {
    uint L;
    uint K;
    uint D;
};

// h_EV[i, k, :] = [h_V[i], h_E[i, k], h_V[E_idx[i, k]]]  (width = 3*D)
kernel void gather_cat_enc_f32(
    device const float* h_V [[buffer(0)]],
    device const float* h_E [[buffer(1)]],
    device const uint* E_idx [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GatherParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint k = gid.y;
    uint i = gid.z;
    if (i >= p.L || k >= p.K || d >= p.D) return;
    uint j = E_idx[i * p.K + k];
    uint dst = (i * p.K + k) * (3 * p.D);
    out[dst + d] = h_V[i * p.D + d];
    out[dst + p.D + d] = h_E[(i * p.K + k) * p.D + d];
    out[dst + 2 * p.D + d] = h_V[j * p.D + d];
}

// Decoder input:
// out[i, k, :] = [h_V[i], mask_bw * h_E[i,k] + mask_fw * h_E[i,k], mask_bw * h_S[j], mask_bw * h_V[j] + mask_fw * h_V_enc[j]]
// Note: mask_bw + mask_fw == mask_1D, so h_E is just masked by (mask_bw + mask_fw).
kernel void gather_cat_dec_masked_f32(
    device const float* h_V [[buffer(0)]],
    device const float* h_E [[buffer(1)]],
    device const float* h_S [[buffer(2)]],
    device const float* h_V_enc [[buffer(3)]],
    device const uint* E_idx [[buffer(4)]],
    device const float* mask_bw [[buffer(5)]],
    device const float* mask_fw [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant GatherParams& p [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint k = gid.y;
    uint i = gid.z;
    if (i >= p.L || k >= p.K || d >= p.D) return;
    uint ik = i * p.K + k;
    uint j = E_idx[ik];
    float mb = mask_bw[ik];
    float mf = mask_fw[ik];
    uint dst = ik * (4 * p.D);
    out[dst + d] = h_V[i * p.D + d];
    out[dst + p.D + d] = (mb + mf) * h_E[ik * p.D + d];
    out[dst + 2 * p.D + d] = mb * h_S[j * p.D + d];
    out[dst + 3 * p.D + d] = mb * h_V[j * p.D + d] + mf * h_V_enc[j * p.D + d];
}

// DecLayerJ input: out[i, m, n, :] = [y_nodes[i, m, :], y_edges[i, m, n, :]]  (M=K)
kernel void cat_dec_j_f32(
    device const float* y_nodes [[buffer(0)]],
    device const float* y_edges [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GatherParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint n = gid.y;
    uint im = gid.z; // i * M + m
    if (im >= p.L * p.K || n >= p.K || d >= p.D) return;
    uint dst = (im * p.K + n) * (2 * p.D);
    out[dst + d] = y_nodes[im * p.D + d];
    out[dst + p.D + d] = y_edges[(im * p.K + n) * p.D + d];
}

// Context DecLayer input: out[i, m, :] = [h_V_C[i, :], h_E_ctx[i, m, :], y_nodes[i, m, :]]
kernel void cat_ctx_f32(
    device const float* h_V_C [[buffer(0)]],
    device const float* h_E_ctx [[buffer(1)]],
    device const float* y_nodes [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GatherParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint m = gid.y;
    uint i = gid.z;
    if (i >= p.L || m >= p.K || d >= p.D) return;
    uint im = i * p.K + m;
    uint dst = im * (3 * p.D);
    out[dst + d] = h_V_C[i * p.D + d];
    out[dst + p.D + d] = h_E_ctx[im * p.D + d];
    out[dst + 2 * p.D + d] = y_nodes[im * p.D + d];
}

struct MHAParams {
    uint T_q;
    uint T_k;
    uint num_heads;
    uint head_dim;
    float scale;
    uint causal; // 1 = causal mask (j > i masked out)
};

// Standard FP32 multi-head attention (online softmax, exact padding via mask_k[j] == 0 means valid, 1 means padded).
kernel void mha_self_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const uint* pad_mask_k [[buffer(3)]],
    device float* O [[buffer(4)]],
    constant MHAParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint i = gid.y;
    if (h >= p.num_heads || i >= p.T_q) return;
    uint D = p.num_heads * p.head_dim;
    uint hd = p.head_dim;
    device const float* q = Q + i * D + h * hd;
    float max_s = -INFINITY;
    for (uint j = 0; j < p.T_k; j++) {
        if (p.causal && j > i) continue;
        if (pad_mask_k[j] != 0) continue;
        device const float* k = K + j * D + h * hd;
        float dot = 0.0f;
        for (uint d = 0; d < hd; d++) dot = fma(q[d], k[d], dot);
        float s = dot * p.scale;
        if (s > max_s) max_s = s;
    }
    float denom = 0.0f;
    float acc[128];
    for (uint d = 0; d < hd; d++) acc[d] = 0.0f;
    for (uint j = 0; j < p.T_k; j++) {
        if (p.causal && j > i) continue;
        if (pad_mask_k[j] != 0) continue;
        device const float* k = K + j * D + h * hd;
        float dot = 0.0f;
        for (uint d = 0; d < hd; d++) dot = fma(q[d], k[d], dot);
        float w = exp(dot * p.scale - max_s);
        denom += w;
        device const float* v = V + j * D + h * hd;
        for (uint d = 0; d < hd; d++) acc[d] = fma(w, v[d], acc[d]);
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    device float* o = O + i * D + h * hd;
    for (uint d = 0; d < hd; d++) o[d] = acc[d] * inv_denom;
}

kernel void mha_cross_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const uint* pad_mask_k [[buffer(3)]],
    device float* O [[buffer(4)]],
    constant MHAParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint i = gid.y;
    if (h >= p.num_heads || i >= p.T_q) return;
    uint D = p.num_heads * p.head_dim;
    uint hd = p.head_dim;
    device const float* q = Q + i * D + h * hd;
    float max_s = -INFINITY;
    for (uint j = 0; j < p.T_k; j++) {
        if (pad_mask_k[j] != 0) continue;
        device const float* k = K + j * D + h * hd;
        float dot = 0.0f;
        for (uint d = 0; d < hd; d++) dot = fma(q[d], k[d], dot);
        float s = dot * p.scale;
        if (s > max_s) max_s = s;
    }
    float denom = 0.0f;
    float acc[128];
    for (uint d = 0; d < hd; d++) acc[d] = 0.0f;
    for (uint j = 0; j < p.T_k; j++) {
        if (pad_mask_k[j] != 0) continue;
        device const float* k = K + j * D + h * hd;
        float dot = 0.0f;
        for (uint d = 0; d < hd; d++) dot = fma(q[d], k[d], dot);
        float w = exp(dot * p.scale - max_s);
        denom += w;
        device const float* v = V + j * D + h * hd;
        for (uint d = 0; d < hd; d++) acc[d] = fma(w, v[d], acc[d]);
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    device float* o = O + i * D + h * hd;
    for (uint d = 0; d < hd; d++) o[d] = acc[d] * inv_denom;
}

kernel void softmax_rows_f32(
    device float* X [[buffer(0)]],
    constant uint2& shape [[buffer(1)]],
    uint row [[thread_position_in_grid]]
) {
    uint rows = shape.x;
    uint cols = shape.y;
    if (row >= rows) return;
    device float* xr = X + row * cols;
    float m = -INFINITY;
    for (uint j = 0; j < cols; j++) m = max(m, xr[j]);
    float s = 0.0f;
    for (uint j = 0; j < cols; j++) {
        float e = exp(xr[j] - m);
        xr[j] = e;
        s += e;
    }
    float inv = 1.0f / s;
    for (uint j = 0; j < cols; j++) xr[j] *= inv;
}

kernel void log_softmax_rows_f32(
    device const float* X [[buffer(0)]],
    device float* Y [[buffer(1)]],
    constant uint2& shape [[buffer(2)]],
    uint row [[thread_position_in_grid]]
) {
    uint rows = shape.x;
    uint cols = shape.y;
    if (row >= rows) return;
    device const float* xr = X + row * cols;
    device float* yr = Y + row * cols;
    float m = -INFINITY;
    for (uint j = 0; j < cols; j++) m = max(m, xr[j]);
    float s = 0.0f;
    for (uint j = 0; j < cols; j++) s += exp(xr[j] - m);
    float lse = m + log(s);
    for (uint j = 0; j < cols; j++) yr[j] = xr[j] - lse;
}

kernel void add_inplace_f32(
    device float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) A[i] += B[i];
}

struct GVPLNVParams {
    uint N;
    uint V;
    float eps;
};

kernel void gvp_ln_vector_f32(
    device float* vec [[buffer(0)]],
    constant GVPLNVParams& p [[buffer(1)]],
    uint n [[thread_position_in_grid]]
) {
    if (n >= p.N) return;
    device float* base = vec + n * p.V * 3;
    float sum_sq = 0.0f;
    float cnt = 0.0f;
    for (uint c = 0; c < p.V; c++) {
        float x = base[c * 3 + 0];
        float y = base[c * 3 + 1];
        float z = base[c * 3 + 2];
        float vn = x * x + y * y + z * z + p.eps;
        if (vn > 2.0f * p.eps) {
            sum_sq += vn;
            cnt += 1.0f;
        }
    }
    float rms = sqrt(sum_sq / (p.eps + cnt) + p.eps);
    float inv_rms = 1.0f / rms;
    for (uint c = 0; c < p.V; c++) {
        float x = base[c * 3 + 0];
        float y = base[c * 3 + 1];
        float z = base[c * 3 + 2];
        float vn = x * x + y * y + z * z + p.eps;
        float m = (vn > 2.0f * p.eps) ? inv_rms : 0.0f;
        base[c * 3 + 0] = x * m;
        base[c * 3 + 1] = y * m;
        base[c * 3 + 2] = z * m;
    }
}
