// kernel.hip (修正版)
#include "main.h"
#include <cstdint>
#include <limits>
#include <vector>
#include <cstdio>
#include <cstring>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256  // 推荐 256/512，根据 GPU 调整；必须为 2 的幂
#endif

// 错误检查宏
#define HIP_CHECK(call)                                                   \
    do {                                                                  \
        hipError_t err = call;                                            \
        if (err != hipSuccess) {                                          \
            fprintf(stderr, "HIP error at %s:%d -> %s\n",                 \
                    __FILE__, __LINE__, hipGetErrorString(err));          \
            exit(1);                                                      \
        }                                                                 \
    } while (0)

// -------------------- GPU kernels --------------------

// Block 内使用 Blelloch（upsweep/down-sweep）做 scan（内部以 blockDim.x 为树大小，须为 2 的幂）
// Produces inclusive output. Also writes per-block total (sum of all elements in the block) to block_sums[blockIdx.x]
// in: input array (device)
// out: output array (device) - inclusive per-element scan
// block_sums: per-block total (device) or nullptr
// n: 全局元素数（用于边界判断）
__global__ void block_scan_blelloch(const long long *in,
                                    long long *out,
                                    long long *block_sums,
                                    int n) {
    extern __shared__ long long sdata[]; // length = blockDim.x
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int B = blockDim.x;

    // load (pad with 0)
    long long val = (idx < n) ? in[idx] : 0LL;
    sdata[tid] = val;
    __syncthreads();

    // -- UPSWEEP (build sums) --
    // for stride = 1; stride < B; stride <<= 1:
    //   index = (tid+1)*2*stride - 1
    //   if index < B: sdata[index] += sdata[index - stride]
    for (int stride = 1; stride < B; stride <<= 1) {
        int index = (tid + 1) * stride * 2 - 1;
        if (index < B) {
            int left = index - stride;
            // left should be >=0 by construction
            sdata[index] += sdata[left];
        }
        __syncthreads();
    }

    // save total (inclusive sum for the block) and prepare for downsweep
    long long block_total = 0;
    if (tid == 0) {
        block_total = sdata[B - 1];
        if (block_sums != nullptr) block_sums[blockIdx.x] = block_total;
        sdata[B - 1] = 0; // make exclusive for downsweep
    }
    __syncthreads();

    // -- DOWNSWEEP (produce exclusive scan in sdata) --
    for (int stride = B >> 1; stride >= 1; stride >>= 1) {
        int index = (tid + 1) * stride * 2 - 1;
        if (index < B) {
            int left = index - stride;
            long long t = sdata[left];
            sdata[left] = sdata[index];
            sdata[index] += t;
        }
        __syncthreads();
    }

    // sdata[tid] now holds exclusive sum of previous elements in block
    long long inclusive = sdata[tid] + val;
    if (idx < n) out[idx] = inclusive;
}

// 给每个 block 加上对应的偏移量（offsets_inclusive 存的是每个 block 的 inclusive-sum）
// out: 要加偏移的数组（一维），n = out 的长度
// offsets_inclusive: 长度 = #blocks_of_out = ceil(n / BLOCK_SIZE)，内容是每个 block 的 inclusive sum
// 逻辑：给 block k 中的所有元素加上 (k==0 ? 0 : offsets_inclusive[k-1])
__global__ void add_offsets_from_inclusive(long long *out,
                                           const long long *offsets_inclusive,
                                           int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    long long add = (blockIdx.x == 0) ? 0LL : offsets_inclusive[blockIdx.x - 1];
    out[idx] += add;
}

// -------------------- Host solve --------------------

extern "C" void solve(const int* input, int* output, int N) {
    if (N <= 0) return;

    // Allocate pinned host memory to speed up H<->D copies for large N
    long long *h_input64 = nullptr;
    long long *h_output64 = nullptr;
    HIP_CHECK(hipHostMalloc((void**)&h_input64, (size_t)N * sizeof(long long), 0));
    HIP_CHECK(hipHostMalloc((void**)&h_output64, (size_t)N * sizeof(long long), 0));

    for (int i = 0; i < N; ++i) h_input64[i] = (long long)input[i];

    // device buffers
    long long *d_input = nullptr, *d_output = nullptr;
    HIP_CHECK(hipMalloc(&d_input, (size_t)N * sizeof(long long)));
    HIP_CHECK(hipMalloc(&d_output, (size_t)N * sizeof(long long)));

    HIP_CHECK(hipMemcpy(d_input, h_input64, (size_t)N * sizeof(long long),
                        hipMemcpyHostToDevice));

    // 第一层 block 数
    int num_blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // per-block total (第一层)
    long long *d_block_sums = nullptr;
    HIP_CHECK(hipMalloc(&d_block_sums, (size_t)num_blocks * sizeof(long long)));

    // 第一级：每个 block 做局部 Blelloch scan，写出 per-block total
    dim3 b(BLOCK_SIZE);
    dim3 g1(num_blocks);
    size_t shared_bytes = (size_t)BLOCK_SIZE * sizeof(long long);
    block_scan_blelloch<<<g1, b, shared_bytes>>>(d_input, d_output, d_block_sums, N);
    HIP_CHECK(hipGetLastError());

    if (num_blocks > 1) {
        // 层级构造 block sums（levels[0] = d_block_sums, levels[1] = 上一层 allocated，...）
        std::vector<long long*> levels;
        std::vector<int> level_sizes;
        levels.push_back(d_block_sums);
        level_sizes.push_back(num_blocks);

        int cur_n = num_blocks;
        while (cur_n > 1) {
            int next_n = (cur_n + BLOCK_SIZE - 1) / BLOCK_SIZE; // number of blocks when we group cur_n by BLOCK_SIZE
            long long *d_next = nullptr;
            HIP_CHECK(hipMalloc(&d_next, (size_t)next_n * sizeof(long long)));

            dim3 gnext(next_n);
            // 在 cur 层上做局部扫描（就地），并把每个 block 的总和写入 d_next（成为下一层）
            block_scan_blelloch<<<gnext, b, shared_bytes>>>(levels.back(), levels.back(), d_next, cur_n);
            HIP_CHECK(hipGetLastError());

            levels.push_back(d_next);
            level_sizes.push_back(next_n);
            cur_n = next_n;
        }

        // 从上到下把 higher-level 的 inclusive sums 的偏移加回到 lower level
        for (int lvl = (int)levels.size() - 2; lvl >= 0; --lvl) {
            int this_n = level_sizes[lvl];
            int grid = (this_n + BLOCK_SIZE - 1) / BLOCK_SIZE;
            add_offsets_from_inclusive<<<grid, b>>>(levels[lvl], levels[lvl + 1], this_n);
            HIP_CHECK(hipGetLastError());
        }

        // 把 block offsets 加回原始 d_output（元素层），使最终成为全局 inclusive scan
        int grid_out = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
        add_offsets_from_inclusive<<<grid_out, b>>>(d_output, levels[0], N);
        HIP_CHECK(hipGetLastError());

        // 释放除了 levels[0]（d_block_sums）之外的分配
        for (size_t i = 1; i < levels.size(); ++i) {
            HIP_CHECK(hipFree(levels[i]));
        }
    }

    HIP_CHECK(hipDeviceSynchronize());

    // 拷回结果
    HIP_CHECK(hipMemcpy(h_output64, d_output, (size_t)N * sizeof(long long),
                        hipMemcpyDeviceToHost));

    // 转回 int 并截断
    for (int i = 0; i < N; ++i) {
        if (h_output64[i] > std::numeric_limits<int>::max())
            output[i] = std::numeric_limits<int>::max();
        else if (h_output64[i] < std::numeric_limits<int>::min())
            output[i] = std::numeric_limits<int>::min();
        else
            output[i] = (int)h_output64[i];
    }

    // 释放
    HIP_CHECK(hipFree(d_input));
    HIP_CHECK(hipFree(d_output));
    HIP_CHECK(hipFree(d_block_sums));
    HIP_CHECK(hipHostFree(h_input64));
    HIP_CHECK(hipHostFree(h_output64));
}
 