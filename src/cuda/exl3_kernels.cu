// Fused EXL3 trellis dequant-GEMV/GEMM and H_128 kernels.
// Source prepended by src/cuda/exl3.rs:
//   __device__ const unsigned char EXL3_PERM_INV[256] = {...};
//   #define EXL3_INV_SQRT_128_F ...
// The ragged expert table rows are [expert_ptr, k_rate, codebook_id, shape_stride] (u32), where k_rate is 2*K.
// Payload offsets are derived in table order with each expert's own words_per_tile, so mixed-K payloads are never
// padded to the widest rate.

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ u16 f2h(float f) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ u16 add_half(u16 a, u16 b) {
    u16 r;
    asm("add.rn.f16 %0, %1, %2;" : "=h"(r) : "h"(a), "h"(b));
    return r;
}

__device__ __forceinline__ float exl3_decode(u32 cb, u16 w) {
    if (cb == 0u) {
        u32 x = (((u32)w * 89226354u) + 64248484u) & 0x8FFF8FFFu;
        x ^= 0x3B603B60u;
        return h2f(add_half((u16)(x & 0xFFFFu), (u16)(x >> 16)));
    }
    if (cb == 1u) {
        u32 x = ((u32)w * 0xCBAC1FEDu) & 0x8FFF8FFFu;
        x ^= 0x3B603B60u;
        return h2f(add_half((u16)(x & 0xFFFFu), (u16)(x >> 16)));
    }
    u32 x = (u32)w * 0x83DCD12Du;
    u32 sum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24);
    u16 hb = (u16)(0x6400u + sum);
    float v = __fmul_rn(h2f(hb), 0.00676727294921875f);
    v = __fadd_rn(v, -10.3828125f);
    return h2f(f2h(v));
}

// Extract ring window i from the little-endian u32 ring assembled from one tile's u16 words. Bit 0 of the ring is
// the MSB of ring word 0; window i is the 16-bit slice ending at the cumulative position s = sum_{j<=i} D(j).
__device__ __forceinline__ u16 exl3_window(const u32* ring, u32 rbits, u32 rate_x2, int win) {
    u32 bits = rate_x2 >> 1;
    u32 half = rate_x2 & 1u;
    u32 n = (u32)win + 1u;
    u32 s = bits * n + (half ? (n >> 1) : 0u);
    u32 start = s + rbits - 16u;
    if (start >= rbits) start -= rbits;
    u32 nw = rbits >> 5;
    u32 wi = start >> 5;
    u32 o = start & 31u;
    u32 wi1 = wi + 1u;
    if (wi1 == nw) wi1 = 0u;
    u64 v = ((u64)ring[wi] << 32) | (u64)ring[wi1];
    return (u16)((v >> (48u - o)) & 0xFFFFu);
}

// Resolve the selected expert's rate/codebook/words-per-tile and its payload word offset (prefix sum over earlier
// table rows, each at its own rate).
__device__ __forceinline__ void exl3_select(const u32* meta, int count, int expert, u32* rate, u32* cb, u32* wpt, u64* off) {
    u64 word_off = 0;
    u32 r = 0, c = 0, w = 0;
    if (expert >= 0) {
        for (int i = 0; i < count; ++i) {
            u32 er = meta[4 * i + 1];
            u32 ec = meta[4 * i + 2];
            u32 st = meta[4 * i + 3];
            u32 ew = (er >> 1) * 16u + ((er & 1u) ? 8u : 0u);
            if (i == expert) {
                r = er; c = ec; w = ew;
                break;
            }
            word_off += (u64)st * (u64)ew;
        }
    }
    *rate = r;
    *cb = c;
    *wpt = w;
    *off = word_off;
}

// Decode one 16x16 tile into sh_w[row-major 16x16] with one thread per element (blockDim.x == 256).
__device__ __forceinline__ void exl3_load_tile(const u16* tile, u32 wpt, u32 rbits, u32 rate_x2, u32 cb,
                                               u32* sh_ring, float* sh_w) {
    u32 tid = threadIdx.x;
    u32 nw = wpt >> 1;
    if (tid < nw) {
        sh_ring[tid] = (u32)tile[2 * tid] | ((u32)tile[2 * tid + 1] << 16);
    }
    __syncthreads();
    u32 ring_i = (u32)EXL3_PERM_INV[tid];
    u16 win = exl3_window(sh_ring, rbits, rate_x2, (int)ring_i);
    sh_w[tid] = exl3_decode(cb, win);
    __syncthreads();
}

// y_rot[0, n] = x_rot[0, k] * W_hat; one block per 16-column tile column, 256 threads.
extern "C" __global__ void exl3_gemv(const u16* trellis, const u32* meta, const float* x_rot, float* y_rot,
                                     int meta_count, int expert_idx, int k, int n, int tiles_n) {
    __shared__ u32 sh_ring[64];
    __shared__ float sh_w[256];
    __shared__ u32 s_rate, s_cb, s_wpt;
    __shared__ u64 s_off;
    if (threadIdx.x == 0) exl3_select(meta, meta_count, expert_idx, &s_rate, &s_cb, &s_wpt, &s_off);
    __syncthreads();
    u32 wpt = s_wpt;
    if (wpt == 0u) return;
    int tc = (int)blockIdx.x;
    if (tc >= tiles_n) return;
    u32 rbits = wpt * 16u;
    u32 rate_x2 = s_rate;
    u32 cb = s_cb;
    int tiles_k = k >> 4;
    u32 tid = threadIdx.x;
    u32 r = tid & 15u;
    u32 c = tid >> 4;
    float acc = 0.0f;
    for (int tr = 0; tr < tiles_k; ++tr) {
        u64 tile_index = (u64)tr * (u64)tiles_n + (u64)tc;
        const u16* tile = trellis + s_off + tile_index * (u64)wpt;
        exl3_load_tile(tile, wpt, rbits, rate_x2, cb, sh_ring, sh_w);
        float prod = sh_w[r * 16u + c] * x_rot[(tr << 4) + (int)r];
        prod += __shfl_xor_sync(0xFFFFFFFFu, prod, 1);
        prod += __shfl_xor_sync(0xFFFFFFFFu, prod, 2);
        prod += __shfl_xor_sync(0xFFFFFFFFu, prod, 4);
        prod += __shfl_xor_sync(0xFFFFFFFFu, prod, 8);
        acc += prod;
        __syncthreads();
    }
    if (r == 0u) y_rot[tc * 16 + (int)c] = acc;
}

// y_rot[m, n] = x_rot[m, k] * W_hat; one block per (16-column tile column, 16-row batch tile), 256 threads.
extern "C" __global__ void exl3_gemm(const u16* trellis, const u32* meta, const float* x_rot, float* y_rot,
                                     int meta_count, int expert_idx, int m, int k, int n, int tiles_n) {
    __shared__ u32 sh_ring[64];
    __shared__ float sh_w[256];
    __shared__ u32 s_rate, s_cb, s_wpt;
    __shared__ u64 s_off;
    if (threadIdx.x == 0) exl3_select(meta, meta_count, expert_idx, &s_rate, &s_cb, &s_wpt, &s_off);
    __syncthreads();
    u32 wpt = s_wpt;
    if (wpt == 0u) return;
    int tc = (int)blockIdx.x;
    int b0 = (int)blockIdx.y * 16;
    if (tc >= tiles_n || b0 >= m) return;
    u32 rbits = wpt * 16u;
    u32 rate_x2 = s_rate;
    u32 cb = s_cb;
    int tiles_k = k >> 4;
    u32 tid = threadIdx.x;
    u32 bl = tid >> 4;
    u32 c = tid & 15u;
    int row = b0 + (int)bl;
    float acc = 0.0f;
    for (int tr = 0; tr < tiles_k; ++tr) {
        u64 tile_index = (u64)tr * (u64)tiles_n + (u64)tc;
        const u16* tile = trellis + s_off + tile_index * (u64)wpt;
        exl3_load_tile(tile, wpt, rbits, rate_x2, cb, sh_ring, sh_w);
        if (row < m) {
            const float* xr = x_rot + (u64)row * (u64)k + (u64)(tr << 4);
            for (int r = 0; r < 16; ++r) {
                acc += xr[r] * sh_w[r * 16 + (int)c];
            }
        }
        __syncthreads();
    }
    if (row < m) y_rot[(u64)row * (u64)n + (u64)(tc * 16 + (int)c)] = acc;
}

// x_rot[row, 128*chunk..] = H_128(x[row, ...] * suh[...]); 128 threads per (row, 128-chunk).
extern "C" __global__ void exl3_hadamard_in(const float* x, const float* suh, float* out_rot, int m, int k) {
    __shared__ float sh[128];
    int row = (int)blockIdx.y;
    if (row >= m) return;
    int chunk = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int col = chunk * 128 + tid;
    sh[tid] = __fmul_rn(x[(u64)row * (u64)k + (u64)col], suh[col]);
    __syncthreads();
    for (int len = 1; len < 128; len <<= 1) {
        if (tid < 64) {
            int j = tid % len;
            int base = tid / len;
            int i0 = base * (len << 1) + j;
            int i1 = i0 + len;
            float a = sh[i0], b = sh[i1];
            sh[i0] = a + b;
            sh[i1] = a - b;
        }
        __syncthreads();
    }
    out_rot[(u64)row * (u64)k + (u64)col] = __fmul_rn(sh[tid], EXL3_INV_SQRT_128_F);
}

// out[row, 128*chunk..] = H_128(y_rot[row, ...]) * svh + bias; 128 threads per (row, 128-chunk).
extern "C" __global__ void exl3_hadamard_out(const float* y_rot, const float* svh, const float* bias, float* out,
                                             int m, int n) {
    __shared__ float sh[128];
    int row = (int)blockIdx.y;
    if (row >= m) return;
    int chunk = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int col = chunk * 128 + tid;
    sh[tid] = y_rot[(u64)row * (u64)n + (u64)col];
    __syncthreads();
    for (int len = 1; len < 128; len <<= 1) {
        if (tid < 64) {
            int j = tid % len;
            int base = tid / len;
            int i0 = base * (len << 1) + j;
            int i1 = i0 + len;
            float a = sh[i0], b = sh[i1];
            sh[i0] = a + b;
            sh[i1] = a - b;
        }
        __syncthreads();
    }
    float v = __fmul_rn(sh[tid], EXL3_INV_SQRT_128_F);
    float o = __fmul_rn(v, svh[col]);
    if (bias) o = __fadd_rn(o, bias[col]);
    out[(u64)row * (u64)n + (u64)col] = o;
}

// SwiGLU activation: out[i] = silu(g[i]) * u[i].
extern "C" __global__ void exl3_swiglu(const float* g, const float* u, float* out, int n) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= n) return;
    float a = g[i];
    float s = a / (1.0f + expf(-a));
    out[i] = s * u[i];
}

// Load one dense weight element in its checkpoint precision: 0 = F32, 1 = F16, 2 = BF16.
__device__ __forceinline__ float exl3_dense_load(const void* w, u64 i, int dtype) {
    if (dtype == 0) return ((const float*)w)[i];
    u16 b = ((const u16*)w)[i];
    if (dtype == 1) return h2f(b);
    return __uint_as_float((u32)b << 16);
}

// Dense row-major [n, k] GEMV: y[out] = sum_i x[i] * W[out, i]; 16 outputs per 256-thread block.
extern "C" __global__ void exl3_dense_gemv(const void* w, const float* x, float* y, int k, int n, int dtype) {
    int ob = (int)blockIdx.x * 16;
    int tid = (int)threadIdx.x;
    int oi = tid >> 4;
    int lane = tid & 15;
    int out = ob + oi;
    if (out >= n) return;
    u64 base = (u64)out * (u64)k;
    float acc = 0.0f;
    for (int i = lane; i < k; i += 16) {
        acc += x[i] * exl3_dense_load(w, base + (u64)i, dtype);
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    if (lane == 0) y[out] = acc;
}

// Dense row-major [n, k] GEMM: y[row, out] = sum_i x[row, i] * W[out, i]; one block per (16 outputs, row).
extern "C" __global__ void exl3_dense_gemm(const void* w, const float* x, float* y, int m, int k, int n, int dtype) {
    int ob = (int)blockIdx.x * 16;
    int row = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int oi = tid >> 4;
    int lane = tid & 15;
    int out = ob + oi;
    if (row >= m || out >= n) return;
    u64 base = (u64)out * (u64)k;
    const float* xr = x + (u64)row * (u64)k;
    float acc = 0.0f;
    for (int i = lane; i < k; i += 16) {
        acc += xr[i] * exl3_dense_load(w, base + (u64)i, dtype);
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    if (lane == 0) y[(u64)row * (u64)n + (u64)out] = acc;
}
