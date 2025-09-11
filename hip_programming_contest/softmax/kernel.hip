// kernel.hip (final revised)
#include "main.h"
#include <cfloat>
#include <cmath>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256
#endif

// -------------------- device kernels --------------------

// Stage-1: block-wise reduce max over arbitrary-length array
__global__ void reduce_max_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    extern __shared__ float sdata_f[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    float v = (gid < n) ? in[gid] : -FLT_MAX;
    sdata_f[tid] = v;
    __syncthreads();

    // tree reduce in shared mem
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            float a = sdata_f[tid];
            float b = sdata_f[tid + s];
            sdata_f[tid] = fmaxf(a, b);
        }
        __syncthreads();
    }

    if (tid == 0) out[blockIdx.x] = sdata_f[0];
}

// Compute t_i = exp(x_i - m)
__global__ void compute_exp_kernel(const float* __restrict__ x,
                                   float* __restrict__ t,
                                   float m,
                                   int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        t[gid] = expf(x[gid] - m);
    }
}

// Stage-2: block-wise reduce sum over floats, accumulate in double
__global__ void reduce_sum_kernel(const float* __restrict__ in, double* __restrict__ out, int n) {
    extern __shared__ double sdata_d[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    double v = (gid < n) ? (double)in[gid] : 0.0;
    sdata_d[tid] = v;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            sdata_d[tid] += sdata_d[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) out[blockIdx.x] = sdata_d[0];
}

// Stage-2b: same reduce but input already in double
__global__ void reduce_sum_kernel_double(const double* __restrict__ in, double* __restrict__ out, int n) {
    extern __shared__ double sdata_d2[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    double v = (gid < n) ? in[gid] : 0.0;
    sdata_d2[tid] = v;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            sdata_d2[tid] += sdata_d2[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) out[blockIdx.x] = sdata_d2[0];
}

// Final normalize: y_i = t_i / max(S, 1e-12)
__global__ void normalize_kernel(const float* __restrict__ t,
                                 float* __restrict__ y,
                                 float S,
                                 int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        float denom = fmaxf(S, 1e-12f);
        y[gid] = t[gid] / denom;
    }
}

// -------------------- host entry --------------------
extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0) return;

    const int B = BLOCK_SIZE;
    const int grid_for_N = (N + B - 1) / B;

    // Device buffers
    float *d_in = nullptr, *d_out = nullptr, *d_tmp = nullptr;
    float *d_max_work1 = nullptr, *d_max_work2 = nullptr;
    double *d_sum_work1 = nullptr, *d_sum_work2 = nullptr;

    // Allocate
    (void) hipMalloc(&d_in,  N * sizeof(float));
    (void) hipMalloc(&d_out, N * sizeof(float));
    (void) hipMalloc(&d_tmp, N * sizeof(float));

    const int maxBlocks = (grid_for_N > 1) ? grid_for_N : 1;
    (void) hipMalloc(&d_max_work1, maxBlocks * sizeof(float));
    (void) hipMalloc(&d_max_work2, maxBlocks * sizeof(float));
    (void) hipMalloc(&d_sum_work1, maxBlocks * sizeof(double));
    (void) hipMalloc(&d_sum_work2, maxBlocks * sizeof(double));

    (void) hipMemcpy(d_in, input, N * sizeof(float), hipMemcpyHostToDevice);

    // ---------- Step 1: global max on device ----------
    int n_curr = N;
    const float* max_in = d_in;
    float* max_out = d_max_work1;

    {
        int blocks = (n_curr + B - 1) / B;
        reduce_max_kernel<<<blocks, B, B * sizeof(float)>>>(max_in, max_out, n_curr);
        (void) hipDeviceSynchronize();
        n_curr = blocks;
    }
    float *mw_in = max_out, *mw_out = d_max_work2;
    while (n_curr > 1) {
        int blocks = (n_curr + B - 1) / B;
        reduce_max_kernel<<<blocks, B, B * sizeof(float)>>>(mw_in, mw_out, n_curr);
        (void) hipDeviceSynchronize();
        n_curr = blocks;
        float* tmp = mw_in; mw_in = mw_out; mw_out = tmp;
    }
    float m_host = 0.0f;
    (void) hipMemcpy(&m_host, mw_in, sizeof(float), hipMemcpyDeviceToHost);

    // ---------- Step 2: compute t_i = exp(x_i - m) ----------
    {
        int blocks = grid_for_N;
        compute_exp_kernel<<<blocks, B>>>(d_in, d_tmp, m_host, N);
        (void) hipDeviceSynchronize();
    }

    // ---------- Step 3: global sum S on device ----------
    n_curr = N;
    {
        int blocks = (n_curr + B - 1) / B;
        reduce_sum_kernel<<<blocks, B, B * sizeof(double)>>>(d_tmp, d_sum_work1, n_curr);
        (void) hipDeviceSynchronize();
        n_curr = blocks;
    }
    double *sw_in = d_sum_work1, *sw_out = d_sum_work2;
    while (n_curr > 1) {
        int blocks = (n_curr + B - 1) / B;
        reduce_sum_kernel_double<<<blocks, B, B * sizeof(double)>>>(sw_in, sw_out, n_curr);
        (void) hipDeviceSynchronize();
        n_curr = blocks;
        double* tmp = sw_in; sw_in = sw_out; sw_out = tmp;
    }
    double S_host_d = 0.0;
    (void) hipMemcpy(&S_host_d, sw_in, sizeof(double), hipMemcpyDeviceToHost);
    float S_host = (float)S_host_d;

    // ---------- Step 4: normalize ----------
    {
        int blocks = grid_for_N;
        normalize_kernel<<<blocks, B>>>(d_tmp, d_out, S_host, N);
        (void) hipDeviceSynchronize();
    }

    // Copy result back
    (void) hipMemcpy(output, d_out, N * sizeof(float), hipMemcpyDeviceToHost);

    // Cleanup
    (void) hipFree(d_in);
    (void) hipFree(d_out);
    (void) hipFree(d_tmp);
    (void) hipFree(d_max_work1);
    (void) hipFree(d_max_work2);
    (void) hipFree(d_sum_work1);
    (void) hipFree(d_sum_work2);
}
 