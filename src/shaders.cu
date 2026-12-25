// CUDA C++ kernels for zdesign (compiled at runtime via NVRTC, zero SDK dependency).
// Exact FP32 parity with src/shaders.metal.

#define NEG_INF (-__int_as_float(0x7f800000))

__device__ __forceinline__ float erf_approx(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float a = fabsf(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * expf(-a * a);
    return sign * y;
}

__device__ __forceinline__ float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erf_approx(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float silu_exact(float x) {
    return x / (1.0f + expf(-x));
}

struct Uint2 {
    unsigned int x;
    unsigned int y;
};

struct LinearParams {
    unsigned int M;
    unsigned int N;
    unsigned int K;
};

extern "C" __global__ void linear_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    LinearParams p
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= p.M || col >= p.N) return;
    const float* xr = X + row * p.K;
    const float* wr = W + col * p.K;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    unsigned int k = 0;
    for (; k + 4 <= p.K; k += 4) {
        acc0 = fmaf(xr[k + 0], wr[k + 0], acc0);
        acc1 = fmaf(xr[k + 1], wr[k + 1], acc1);
        acc2 = fmaf(xr[k + 2], wr[k + 2], acc2);
        acc3 = fmaf(xr[k + 3], wr[k + 3], acc3);
    }
    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (; k < p.K; k++) sum = fmaf(xr[k], wr[k], sum);
    Y[row * p.N + col] = sum + B[col];
}

extern "C" __global__ void linear_nobias_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Y,
    LinearParams p
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= p.M || col >= p.N) return;
    const float* xr = X + row * p.K;
    const float* wr = W + col * p.K;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    unsigned int k = 0;
    for (; k + 4 <= p.K; k += 4) {
        acc0 = fmaf(xr[k + 0], wr[k + 0], acc0);
        acc1 = fmaf(xr[k + 1], wr[k + 1], acc1);
        acc2 = fmaf(xr[k + 2], wr[k + 2], acc2);
        acc3 = fmaf(xr[k + 3], wr[k + 3], acc3);
    }
    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (; k < p.K; k++) sum = fmaf(xr[k], wr[k], sum);
    Y[row * p.N + col] = sum;
}

extern "C" __global__ void linear_gelu_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    LinearParams p
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= p.M || col >= p.N) return;
    const float* xr = X + row * p.K;
    const float* wr = W + col * p.K;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    unsigned int k = 0;
    for (; k + 4 <= p.K; k += 4) {
        acc0 = fmaf(xr[k + 0], wr[k + 0], acc0);
        acc1 = fmaf(xr[k + 1], wr[k + 1], acc1);
        acc2 = fmaf(xr[k + 2], wr[k + 2], acc2);
        acc3 = fmaf(xr[k + 3], wr[k + 3], acc3);
    }
    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (; k < p.K; k++) sum = fmaf(xr[k], wr[k], sum);
    Y[row * p.N + col] = gelu_exact(sum + B[col]);
}

extern "C" __global__ void linear_relu_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    LinearParams p
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= p.M || col >= p.N) return;
    const float* xr = X + row * p.K;
    const float* wr = W + col * p.K;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    unsigned int k = 0;
    for (; k + 4 <= p.K; k += 4) {
        acc0 = fmaf(xr[k + 0], wr[k + 0], acc0);
        acc1 = fmaf(xr[k + 1], wr[k + 1], acc1);
        acc2 = fmaf(xr[k + 2], wr[k + 2], acc2);
        acc3 = fmaf(xr[k + 3], wr[k + 3], acc3);
    }
    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (; k < p.K; k++) sum = fmaf(xr[k], wr[k], sum);
    float v = sum + B[col];
    Y[row * p.N + col] = v > 0.0f ? v : 0.0f;
}

extern "C" __global__ void linear_res_add_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    LinearParams p
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= p.M || col >= p.N) return;
    const float* xr = X + row * p.K;
    const float* wr = W + col * p.K;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    unsigned int k = 0;
    for (; k + 4 <= p.K; k += 4) {
        acc0 = fmaf(xr[k + 0], wr[k + 0], acc0);
        acc1 = fmaf(xr[k + 1], wr[k + 1], acc1);
        acc2 = fmaf(xr[k + 2], wr[k + 2], acc2);
        acc3 = fmaf(xr[k + 3], wr[k + 3], acc3);
    }
    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (; k < p.K; k++) sum = fmaf(xr[k], wr[k], sum);
    Y[row * p.N + col] += sum + B[col];
}

struct LNParams {
    unsigned int rows;
    unsigned int cols;
    float eps;
};

extern "C" __global__ void layernorm_f32(
    const float* __restrict__ X,
    const float* __restrict__ G,
    const float* __restrict__ B,
    float* __restrict__ Y,
    LNParams p
) {
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int tg_size = blockDim.x;
    if (row >= p.rows) return;
    const float* xr = X + row * p.cols;
    float* yr = Y + row * p.cols;
    __shared__ float scratch[256];
    float sum = 0.0f;
    for (unsigned int i = tid; i < p.cols; i += tg_size) sum += xr[i];
    scratch[tid] = sum;
    __syncthreads();
    for (unsigned int s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        __syncthreads();
    }
    float mean = scratch[0] / (float)p.cols;
    __syncthreads();
    float vsum = 0.0f;
    for (unsigned int i = tid; i < p.cols; i += tg_size) {
        float d = xr[i] - mean;
        vsum = fmaf(d, d, vsum);
    }
    scratch[tid] = vsum;
    __syncthreads();
    for (unsigned int s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(scratch[0] / (float)p.cols + p.eps);
    for (unsigned int i = tid; i < p.cols; i += tg_size) {
        yr[i] = (xr[i] - mean) * inv_std * G[i] + B[i];
    }
}

extern "C" __global__ void residual_layernorm_f32(
    const float* __restrict__ A,
    const float* __restrict__ B_res,
    const float* __restrict__ G,
    const float* __restrict__ Bias,
    float* __restrict__ Y,
    LNParams p
) {
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int tg_size = blockDim.x;
    if (row >= p.rows) return;
    const float* ar = A + row * p.cols;
    const float* br = B_res + row * p.cols;
    float* yr = Y + row * p.cols;
    __shared__ float scratch[256];
    float sum = 0.0f;
    for (unsigned int i = tid; i < p.cols; i += tg_size) sum += ar[i] + br[i];
    scratch[tid] = sum;
    __syncthreads();
    for (unsigned int s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        __syncthreads();
    }
    float mean = scratch[0] / (float)p.cols;
    __syncthreads();
    float vsum = 0.0f;
    for (unsigned int i = tid; i < p.cols; i += tg_size) {
        float d = (ar[i] + br[i]) - mean;
        vsum = fmaf(d, d, vsum);
    }
    scratch[tid] = vsum;
    __syncthreads();
    for (unsigned int s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(scratch[0] / (float)p.cols + p.eps);
    for (unsigned int i = tid; i < p.cols; i += tg_size) {
        yr[i] = ((ar[i] + br[i]) - mean) * inv_std * G[i] + Bias[i];
    }
}

struct PoolParams {
    unsigned int L;
    unsigned int K;
    unsigned int D;
    float inv_scale;
    float eps;
};

extern "C" __global__ void sum_pool_scale_rn_f32(
    const float* __restrict__ h_V,
    const float* __restrict__ msg,
    const float* __restrict__ G,
    const float* __restrict__ B,
    float* __restrict__ Y,
    PoolParams p
) {
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int tg_size = blockDim.x;
    if (row >= p.L) return;
    __shared__ float scratch[256];
    float sum = 0.0f;
    unsigned int base_msg = row * p.K * p.D;
    unsigned int base_v = row * p.D;
    for (unsigned int d = tid; d < p.D; d += tg_size) {
        float acc = 0.0f;
        for (unsigned int k = 0; k < p.K; k++) acc += msg[base_msg + k * p.D + d];
        float v = h_V[base_v + d] + acc * p.inv_scale;
        Y[base_v + d] = v;
        sum += v;
    }
    scratch[tid] = sum;
    __syncthreads();
    for (unsigned int s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        __syncthreads();
    }
    float mean = scratch[0] / (float)p.D;
    __syncthreads();
    float vsum = 0.0f;
    for (unsigned int d = tid; d < p.D; d += tg_size) {
        float diff = Y[base_v + d] - mean;
        vsum = fmaf(diff, diff, vsum);
    }
    scratch[tid] = vsum;
    __syncthreads();
    for (unsigned int s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(scratch[0] / (float)p.D + p.eps);
    for (unsigned int d = tid; d < p.D; d += tg_size) {
        Y[base_v + d] = (Y[base_v + d] - mean) * inv_std * G[d] + B[d];
    }
}

extern "C" __global__ void masked_sum_pool_scale_rn_f32(
    const float* __restrict__ h_V,
    const float* __restrict__ msg,
    const float* __restrict__ mask_attend,
    const float* __restrict__ mask_v,
    const float* __restrict__ G,
    const float* __restrict__ B,
    float* __restrict__ Y,
    PoolParams p
) {
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int tg_size = blockDim.x;
    if (row >= p.L) return;
    __shared__ float scratch[256];
    float sum = 0.0f;
    unsigned int base_msg = row * p.K * p.D;
    unsigned int base_m = row * p.K;
    unsigned int base_v = row * p.D;
    for (unsigned int d = tid; d < p.D; d += tg_size) {
        float acc = 0.0f;
        for (unsigned int k = 0; k < p.K; k++) acc = fmaf(mask_attend[base_m + k], msg[base_msg + k * p.D + d], acc);
        float v = h_V[base_v + d] + acc * p.inv_scale;
        Y[base_v + d] = v;
        sum += v;
    }
    scratch[tid] = sum;
    __syncthreads();
    for (unsigned int s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        __syncthreads();
    }
    float mean = scratch[0] / (float)p.D;
    __syncthreads();
    float vsum = 0.0f;
    for (unsigned int d = tid; d < p.D; d += tg_size) {
        float diff = Y[base_v + d] - mean;
        vsum = fmaf(diff, diff, vsum);
    }
    scratch[tid] = vsum;
    __syncthreads();
    for (unsigned int s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(scratch[0] / (float)p.D + p.eps);
    float mv = mask_v[row];
    for (unsigned int d = tid; d < p.D; d += tg_size) {
        Y[base_v + d] = mv * ((Y[base_v + d] - mean) * inv_std * G[d] + B[d]);
    }
}

struct GatherParams {
    unsigned int L;
    unsigned int K;
    unsigned int D;
};

extern "C" __global__ void gather_cat_enc_f32(
    const float* __restrict__ h_V,
    const float* __restrict__ h_E,
    const unsigned int* __restrict__ E_idx,
    float* __restrict__ out,
    GatherParams p
) {
    unsigned int d = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int k = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= p.L || k >= p.K || d >= p.D) return;
    unsigned int j = E_idx[i * p.K + k];
    unsigned int dst = (i * p.K + k) * (3 * p.D);
    out[dst + d] = h_V[i * p.D + d];
    out[dst + p.D + d] = h_E[(i * p.K + k) * p.D + d];
    out[dst + 2 * p.D + d] = h_V[j * p.D + d];
}

extern "C" __global__ void gather_cat_dec_masked_f32(
    const float* __restrict__ h_V,
    const float* __restrict__ h_E,
    const float* __restrict__ h_S,
    const float* __restrict__ h_V_enc,
    const unsigned int* __restrict__ E_idx,
    const float* __restrict__ mask_bw,
    const float* __restrict__ mask_fw,
    float* __restrict__ out,
    GatherParams p
) {
    unsigned int d = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int k = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= p.L || k >= p.K || d >= p.D) return;
    unsigned int ik = i * p.K + k;
    unsigned int j = E_idx[ik];
    float mb = mask_bw[ik];
    float mf = mask_fw[ik];
    unsigned int dst = ik * (4 * p.D);
    out[dst + d] = h_V[i * p.D + d];
    out[dst + p.D + d] = (mb + mf) * h_E[ik * p.D + d];
    out[dst + 2 * p.D + d] = mb * h_S[j * p.D + d];
    out[dst + 3 * p.D + d] = mb * h_V[j * p.D + d] + mf * h_V_enc[j * p.D + d];
}

extern "C" __global__ void cat_dec_j_f32(
    const float* __restrict__ y_nodes,
    const float* __restrict__ y_edges,
    float* __restrict__ out,
    GatherParams p
) {
    unsigned int d = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int n = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int im = blockIdx.z * blockDim.z + threadIdx.z;
    if (im >= p.L * p.K || n >= p.K || d >= p.D) return;
    unsigned int dst = (im * p.K + n) * (2 * p.D);
    out[dst + d] = y_nodes[im * p.D + d];
    out[dst + p.D + d] = y_edges[(im * p.K + n) * p.D + d];
}

extern "C" __global__ void cat_ctx_f32(
    const float* __restrict__ h_V_C,
    const float* __restrict__ h_E_ctx,
    const float* __restrict__ y_nodes,
    float* __restrict__ out,
    GatherParams p
) {
    unsigned int d = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= p.L || m >= p.K || d >= p.D) return;
    unsigned int im = i * p.K + m;
    unsigned int dst = im * (3 * p.D);
    out[dst + d] = h_V_C[i * p.D + d];
    out[dst + p.D + d] = h_E_ctx[im * p.D + d];
    out[dst + 2 * p.D + d] = y_nodes[im * p.D + d];
}

struct MHAParams {
    unsigned int T_q;
    unsigned int T_k;
    unsigned int num_heads;
    unsigned int head_dim;
    float scale;
    unsigned int causal;
};

extern "C" __global__ void mha_self_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const unsigned int* __restrict__ pad_mask_k,
    float* __restrict__ O,
    MHAParams p
) {
    unsigned int h = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (h >= p.num_heads || i >= p.T_q) return;
    unsigned int D = p.num_heads * p.head_dim;
    unsigned int hd = p.head_dim;
    const float* q = Q + i * D + h * hd;
    float max_s = NEG_INF;
    for (unsigned int j = 0; j < p.T_k; j++) {
        if (p.causal && j > i) continue;
        if (pad_mask_k[j] != 0) continue;
        const float* k = K + j * D + h * hd;
        float dot = 0.0f;
        for (unsigned int d = 0; d < hd; d++) dot = fmaf(q[d], k[d], dot);
        float s = dot * p.scale;
        if (s > max_s) max_s = s;
    }
    float denom = 0.0f;
    float acc[128];
    for (unsigned int d = 0; d < hd; d++) acc[d] = 0.0f;
    for (unsigned int j = 0; j < p.T_k; j++) {
        if (p.causal && j > i) continue;
        if (pad_mask_k[j] != 0) continue;
        const float* k = K + j * D + h * hd;
        float dot = 0.0f;
        for (unsigned int d = 0; d < hd; d++) dot = fmaf(q[d], k[d], dot);
        float w = expf(dot * p.scale - max_s);
        denom += w;
        const float* v = V + j * D + h * hd;
        for (unsigned int d = 0; d < hd; d++) acc[d] = fmaf(w, v[d], acc[d]);
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float* o = O + i * D + h * hd;
    for (unsigned int d = 0; d < hd; d++) o[d] = acc[d] * inv_denom;
}

extern "C" __global__ void mha_cross_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const unsigned int* __restrict__ pad_mask_k,
    float* __restrict__ O,
    MHAParams p
) {
    unsigned int h = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (h >= p.num_heads || i >= p.T_q) return;
    unsigned int D = p.num_heads * p.head_dim;
    unsigned int hd = p.head_dim;
    const float* q = Q + i * D + h * hd;
    float max_s = NEG_INF;
    for (unsigned int j = 0; j < p.T_k; j++) {
        if (pad_mask_k[j] != 0) continue;
        const float* k = K + j * D + h * hd;
        float dot = 0.0f;
        for (unsigned int d = 0; d < hd; d++) dot = fmaf(q[d], k[d], dot);
        float s = dot * p.scale;
        if (s > max_s) max_s = s;
    }
    float denom = 0.0f;
    float acc[128];
    for (unsigned int d = 0; d < hd; d++) acc[d] = 0.0f;
    for (unsigned int j = 0; j < p.T_k; j++) {
        if (pad_mask_k[j] != 0) continue;
        const float* k = K + j * D + h * hd;
        float dot = 0.0f;
        for (unsigned int d = 0; d < hd; d++) dot = fmaf(q[d], k[d], dot);
        float w = expf(dot * p.scale - max_s);
        denom += w;
        const float* v = V + j * D + h * hd;
        for (unsigned int d = 0; d < hd; d++) acc[d] = fmaf(w, v[d], acc[d]);
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float* o = O + i * D + h * hd;
    for (unsigned int d = 0; d < hd; d++) o[d] = acc[d] * inv_denom;
}

extern "C" __global__ void softmax_rows_f32(
    float* __restrict__ X,
    Uint2 shape
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int rows = shape.x;
    unsigned int cols = shape.y;
    if (row >= rows) return;
    float* xr = X + row * cols;
    float m = NEG_INF;
    for (unsigned int j = 0; j < cols; j++) m = fmaxf(m, xr[j]);
    float s = 0.0f;
    for (unsigned int j = 0; j < cols; j++) {
        float e = expf(xr[j] - m);
        xr[j] = e;
        s += e;
    }
    float inv = 1.0f / s;
    for (unsigned int j = 0; j < cols; j++) xr[j] *= inv;
}

extern "C" __global__ void log_softmax_rows_f32(
    const float* __restrict__ X,
    float* __restrict__ Y,
    Uint2 shape
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int rows = shape.x;
    unsigned int cols = shape.y;
    if (row >= rows) return;
    const float* xr = X + row * cols;
    float* yr = Y + row * cols;
    float m = NEG_INF;
    for (unsigned int j = 0; j < cols; j++) m = fmaxf(m, xr[j]);
    float s = 0.0f;
    for (unsigned int j = 0; j < cols; j++) s += expf(xr[j] - m);
    float lse = m + logf(s);
    for (unsigned int j = 0; j < cols; j++) yr[j] = xr[j] - lse;
}

extern "C" __global__ void add_inplace_f32(
    float* __restrict__ A,
    const float* __restrict__ B,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) A[i] += B[i];
}

struct GVPLNVParams {
    unsigned int N;
    unsigned int V;
    float eps;
};

extern "C" __global__ void gvp_ln_vector_f32(
    float* __restrict__ vec,
    GVPLNVParams p
) {
    unsigned int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= p.N) return;
    float* base = vec + n * p.V * 3;
    float sum_sq = 0.0f;
    float cnt = 0.0f;
    for (unsigned int c = 0; c < p.V; c++) {
        float x = base[c * 3 + 0];
        float y = base[c * 3 + 1];
        float z = base[c * 3 + 2];
        float vn = x * x + y * y + z * z + p.eps;
        if (vn > 2.0f * p.eps) {
            sum_sq += vn;
            cnt += 1.0f;
        }
    }
    float rms = sqrtf(sum_sq / (p.eps + cnt) + p.eps);
    float inv_rms = 1.0f / rms;
    for (unsigned int c = 0; c < p.V; c++) {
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

struct GemmParams {
    unsigned int M;
    unsigned int N;
    unsigned int K;
    unsigned int flags; // bit0=has_bias, bit1=accum, bits2..3=act (0=none, 1=relu, 2=gelu)
};

// Shared-memory tiled 32x32 FP32 GEMM fallback when cuBLAS is unavailable.
// Launched with grid=((N+31)/32, (M+31)/32, 1), block=(128, 1, 1):
// 128 threads = 16x8 layout, each thread computes a 2x4 subtile (32x32 tile total).
extern "C" __global__ void gemm_nt_sg_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    GemmParams p
) {
    unsigned int bm = blockIdx.y * 32;
    unsigned int bn = blockIdx.x * 32;
    unsigned int tid = threadIdx.x;
    unsigned int tr = (tid >> 4) * 4;  // 0, 4, 8, ..., 28 (8 groups of 4 rows)
    unsigned int tc = (tid & 15) * 2;  // 0, 2, 4, ..., 30 (16 groups of 2 cols)

    __shared__ float As[32][16];
    __shared__ float Bs[32][16];

    float acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        acc[i][0] = 0.0f;
        acc[i][1] = 0.0f;
    }

    for (unsigned int k0 = 0; k0 < p.K; k0 += 16) {
        #pragma unroll
        for (unsigned int idx = tid; idx < 32 * 16; idx += 128) {
            unsigned int r = idx >> 4;
            unsigned int c = idx & 15;
            As[r][c] = (bm + r < p.M && k0 + c < p.K) ? X[(bm + r) * p.K + k0 + c] : 0.0f;
            Bs[r][c] = (bn + r < p.N && k0 + c < p.K) ? W[(bn + r) * p.K + k0 + c] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (unsigned int kk = 0; kk < 16; kk++) {
            float b0 = Bs[tc + 0][kk];
            float b1 = Bs[tc + 1][kk];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                float a = As[tr + i][kk];
                acc[i][0] = fmaf(a, b0, acc[i][0]);
                acc[i][1] = fmaf(a, b1, acc[i][1]);
            }
        }
        __syncthreads();
    }

    bool has_bias = (p.flags & 1u) != 0;
    bool accum = (p.flags & 2u) != 0;
    unsigned int act = (p.flags >> 2) & 3u;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        unsigned int gr = bm + tr + i;
        if (gr < p.M) {
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                unsigned int gc = bn + tc + j;
                if (gc < p.N) {
                    float v = acc[i][j];
                    if (has_bias) v += B[gc];
                    if (act == 1u) v = v > 0.0f ? v : 0.0f;
                    else if (act == 2u) v = gelu_exact(v);
                    if (accum) Y[gr * p.N + gc] += v;
                    else Y[gr * p.N + gc] = v;
                }
            }
        }
    }
}

// Lightweight fused epilogue after cuBLAS SGEMM: Y[r, c] = act(Y[r, c] + (has_bias ? B[c] : 0))
extern "C" __global__ void gemm_epilogue_f32(
    float* __restrict__ Y,
    const float* __restrict__ B,
    GemmParams p
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = p.M * p.N;
    if (idx >= total) return;
    unsigned int col = idx % p.N;
    float v = Y[idx];
    if ((p.flags & 1u) != 0) v += B[col];
    unsigned int act = (p.flags >> 2) & 3u;
    if (act == 1u) v = v > 0.0f ? v : 0.0f;
    else if (act == 2u) v = gelu_exact(v);
    Y[idx] = v;
}

extern "C" __global__ void swiglu_f32(
    const float* __restrict__ X,
    float* __restrict__ Y,
    Uint2 shape
) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int r = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int d = shape.y;
    if (r >= shape.x || c >= d) return;
    float val = X[r * (2 * d) + c];
    float gate = X[r * (2 * d) + d + c];
    Y[r * d + c] = silu_exact(gate) * val;
}

extern "C" __global__ void adaln_f32(
    const float* __restrict__ X,
    const float* __restrict__ G_raw,
    const float* __restrict__ Beta,
    float* __restrict__ Y,
    LNParams p
) {
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int tg_size = blockDim.x;
    if (row >= p.rows) return;
    const float* xr = X + row * p.cols;
    const float* gr = G_raw + row * p.cols;
    const float* br = Beta + row * p.cols;
    float* yr = Y + row * p.cols;
    __shared__ float scratch[256];
    float sum = 0.0f;
    for (unsigned int i = tid; i < p.cols; i += tg_size) sum += xr[i];
    scratch[tid] = sum;
    __syncthreads();
    for (unsigned int s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        __syncthreads();
    }
    float mean = scratch[0] / (float)p.cols;
    __syncthreads();
    float vsum = 0.0f;
    for (unsigned int i = tid; i < p.cols; i += tg_size) {
        float d = xr[i] - mean;
        vsum = fmaf(d, d, vsum);
    }
    scratch[tid] = vsum;
    __syncthreads();
    for (unsigned int s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) scratch[tid] += scratch[tid + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(scratch[0] / (float)p.cols + p.eps);
    for (unsigned int i = tid; i < p.cols; i += tg_size) {
        float g = 1.0f / (1.0f + expf(-gr[i]));
        yr[i] = (xr[i] - mean) * inv_std * g + br[i];
    }
}

extern "C" __global__ void mul_sigmoid_add_f32(
    float* __restrict__ res,
    const float* __restrict__ x,
    const float* __restrict__ g_raw,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = 1.0f / (1.0f + expf(-g_raw[i]));
        res[i] += x[i] * g;
    }
}

extern "C" __global__ void mul_sigmoid_f32(
    float* __restrict__ x,
    const float* __restrict__ g_raw,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = 1.0f / (1.0f + expf(-g_raw[i]));
        x[i] *= g;
    }
}

struct PairBiasParams {
    unsigned int T;
    unsigned int H;
    unsigned int hd;
    float scale;
};

extern "C" __global__ void pair_bias_mha_f32(
    const float* __restrict__ QKV,
    const float* __restrict__ Q_norm_buf,
    const float* __restrict__ K_norm_buf,
    const float* __restrict__ G,
    const float* __restrict__ bias,
    float* __restrict__ O,
    PairBiasParams p
) {
    unsigned int h = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (h >= p.H || i >= p.T) return;
    unsigned int D = p.H * p.hd;
    const float* q = Q_norm_buf + i * D + h * p.hd;
    float max_s = NEG_INF;
    for (unsigned int j = 0; j < p.T; j++) {
        const float* k = K_norm_buf + j * D + h * p.hd;
        float dot = 0.0f;
        for (unsigned int d = 0; d < p.hd; d++) dot = fmaf(q[d], k[d], dot);
        float s = dot * p.scale + bias[(i * p.T + j) * p.H + h];
        if (s > max_s) max_s = s;
    }
    float denom = 0.0f;
    float acc[64];
    for (unsigned int d = 0; d < p.hd; d++) acc[d] = 0.0f;
    for (unsigned int j = 0; j < p.T; j++) {
        const float* k = K_norm_buf + j * D + h * p.hd;
        float dot = 0.0f;
        for (unsigned int d = 0; d < p.hd; d++) dot = fmaf(q[d], k[d], dot);
        float s = dot * p.scale + bias[(i * p.T + j) * p.H + h];
        float w = expf(s - max_s);
        denom += w;
        const float* v = QKV + j * (3 * D) + 2 * D + h * p.hd;
        for (unsigned int d = 0; d < p.hd; d++) acc[d] = fmaf(w, v[d], acc[d]);
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    const float* g = G + i * D + h * p.hd;
    float* o = O + i * D + h * p.hd;
    for (unsigned int d = 0; d < p.hd; d++) {
        float gate = 1.0f / (1.0f + expf(-g[d]));
        o[d] = (acc[d] * inv_denom) * gate;
    }
}

extern "C" __global__ void extract_qk_f32(
    const float* __restrict__ QKV,
    float* __restrict__ Q,
    float* __restrict__ K,
    Uint2 shape
) {
    unsigned int d = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int D = shape.y;
    if (t >= shape.x || d >= D) return;
    Q[t * D + d] = QKV[t * (3 * D) + d];
    K[t * D + d] = QKV[t * (3 * D) + D + d];
}

struct GVPNormPackParams {
    unsigned int N;
    unsigned int si;
    unsigned int hd;
    float eps;
};

extern "C" __global__ void gvp_pack_s_cat_f32(
    const float* __restrict__ s_in,
    const float* __restrict__ vh,
    float* __restrict__ s_cat,
    GVPNormPackParams p
) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int n = blockIdx.y * blockDim.y + threadIdx.y;
    if (n >= p.N || c >= p.si + p.hd) return;
    if (c < p.si) {
        s_cat[n * (p.si + p.hd) + c] = s_in[n * p.si + c];
    } else {
        unsigned int hc = c - p.si;
        float x = vh[(n * 3 + 0) * p.hd + hc];
        float y = vh[(n * 3 + 1) * p.hd + hc];
        float z = vh[(n * 3 + 2) * p.hd + hc];
        s_cat[n * (p.si + p.hd) + c] = sqrtf(x * x + y * y + z * z + p.eps);
    }
}

struct GVPVOutParams {
    unsigned int N;
    unsigned int vo;
    unsigned int has_act;
};

extern "C" __global__ void gvp_gate_vout_f32(
    const float* __restrict__ v_raw,
    const float* __restrict__ gate,
    float* __restrict__ v_out,
    GVPVOutParams p
) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int n = blockIdx.y * blockDim.y + threadIdx.y;
    if (n >= p.N || c >= p.vo) return;
    float sc = p.has_act ? (1.0f / (1.0f + expf(-gate[n * p.vo + c]))) : 1.0f;
    v_out[(n * p.vo + c) * 3 + 0] = v_raw[(n * 3 + 0) * p.vo + c] * sc;
    v_out[(n * p.vo + c) * 3 + 1] = v_raw[(n * 3 + 1) * p.vo + c] * sc;
    v_out[(n * p.vo + c) * 3 + 2] = v_raw[(n * 3 + 2) * p.vo + c] * sc;
}

extern "C" __global__ void gvp_transpose_v_f32(
    const float* __restrict__ v_in,
    float* __restrict__ v_t,
    Uint2 shape
) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int n = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int vi = shape.y;
    if (n >= shape.x || c >= vi) return;
    v_t[(n * 3 + 0) * vi + c] = v_in[(n * vi + c) * 3 + 0];
    v_t[(n * 3 + 1) * vi + c] = v_in[(n * vi + c) * 3 + 1];
    v_t[(n * 3 + 2) * vi + c] = v_in[(n * vi + c) * 3 + 2];
}
