#include "main.h"

const int INF = (1 << 30) - 1;

// Forward declarations of templated run function
template<int B>
int run_with_block_size(const char *input_path);

// Helper to choose B at runtime (simple)
int choose_block_size_from_env_or_default() {
    // You may override by setting env var APSP_B to 16 or 32 (string)
    const char* env = std::getenv("APSP_B");
    if (env) {
        int v = std::atoi(env);
        if (v == 16) return 16;
        if (v == 32) return 32;
    }
    // default
    return 32;
}

/*******************************************************************************
 * Templated GPU kernels and host driver function
 *
 * We implement:
 *  - pivot_update_kernel<B>
 *  - update_column_kernel<B>
 *  - update_row_kernel<B>
 *  - update_inner_kernel<B>  (with remapped grid)
 *
 * Each kernel assumes blockDim = (B, B) and uses shared memory sized BxB.
 ******************************************************************************/

template<int B>
__global__ void pivot_update_kernel(int *D, int PV, int k, int N) {
    constexpr int BS = B;
    __shared__ int sh[BS][BS];

    int tx = threadIdx.x; // 0..B-1
    int ty = threadIdx.y;

    int kb = k * BS;
    int i = kb + ty;
    int j = kb + tx;

    // load with range check
    if (i < PV && j < PV) sh[ty][tx] = D[i * PV + j];
    else sh[ty][tx] = INF;
    __syncthreads();

    // blocked Floyd inside pivot block
    #pragma unroll
    for (int m = 0; m < BS; ++m) {
        int via;
        // guard sh[ty][m] or sh[m][tx] being INF (still works with int)
        via = sh[ty][m];
        int right = sh[m][tx];
        int sum = (via == INF || right == INF) ? INF : (via + right);
        if (sum < sh[ty][tx]) sh[ty][tx] = sum;
        __syncthreads();
    }

    // write back
    if (i < PV && j < PV) D[i * PV + j] = sh[ty][tx];
}

template<int B>
__global__ void update_column_kernel(int *D, int PV, int k, int N) {
    constexpr int BS = B;
    // blockIdx.x enumerates i_block in [0..N-1], except maybe k
    int i_block = blockIdx.x;
    if (i_block == k) return;
    int ib = i_block * BS;
    int kb = k * BS;

    __shared__ int sh_pivot[BS][BS];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int pivot_i = kb + ty;
    int pivot_j = kb + tx;
    if (pivot_i < PV && pivot_j < PV) sh_pivot[ty][tx] = D[pivot_i * PV + pivot_j];
    else sh_pivot[ty][tx] = INF;
    __syncthreads();

    int i = ib + ty;
    int j = kb + tx;
    if (i >= PV || j >= PV) return;

    int minv = D[i * PV + j];
    #pragma unroll
    for (int m = 0; m < BS; ++m) {
        int left = D[i * PV + (kb + m)];
        int right = sh_pivot[m][tx];
        int sum = (left == INF || right == INF) ? INF : (left + right);
        if (sum < minv) minv = sum;
    }
    D[i * PV + j] = minv;
}

template<int B>
__global__ void update_row_kernel(int *D, int PV, int k, int N) {
    constexpr int BS = B;
    int j_block = blockIdx.x;
    if (j_block == k) return;
    int jb = j_block * BS;
    int kb = k * BS;

    __shared__ int sh_pivot[BS][BS];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int pivot_i = kb + ty;
    int pivot_j = kb + tx;
    if (pivot_i < PV && pivot_j < PV) sh_pivot[ty][tx] = D[pivot_i * PV + pivot_j];
    else sh_pivot[ty][tx] = INF;
    __syncthreads();

    int i = kb + ty;
    int j = jb + tx;
    if (i >= PV || j >= PV) return;

    int minv = D[i * PV + j];
    #pragma unroll
    for (int m = 0; m < BS; ++m) {
        int left = sh_pivot[ty][m];
        int right = D[(kb + m) * PV + j];
        int sum = (left == INF || right == INF) ? INF : (left + right);
        if (sum < minv) minv = sum;
    }
    D[i * PV + j] = minv;
}

template<int B>
__global__ void update_inner_kernel(int *D, int PV, int k, int N) {
    constexpr int BS = B;
    // We launch grid of size (N-1, N-1) when N>1; mapping must skip k
    int bx = blockIdx.x; // 0 .. N-2
    int by = blockIdx.y;

    // map to actual block index skipping k
    int i_block = (bx < k) ? bx : (bx + 1);
    int j_block = (by < k) ? by : (by + 1);

    int ib = i_block * BS;
    int jb = j_block * BS;
    int kb = k * BS;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int i = ib + ty;
    int j = jb + tx;

    // load A = D[i, kb + t]  and C = D[kb + t, j] into shared
    __shared__ int sh_A[BS][BS];
    __shared__ int sh_C[BS][BS];

    if (i < PV && (kb + tx) < PV) sh_A[ty][tx] = D[i * PV + (kb + tx)];
    else sh_A[ty][tx] = INF;
    if ((kb + ty) < PV && j < PV) sh_C[ty][tx] = D[(kb + ty) * PV + j];
    else sh_C[ty][tx] = INF;
    __syncthreads();

    int minv = INF;
    #pragma unroll
    for (int m = 0; m < BS; ++m) {
        int a = sh_A[ty][m];
        int c = sh_C[m][tx];
        int sum = (a == INF || c == INF) ? INF : (a + c);
        if (sum < minv) minv = sum;
    }

    if (i < PV && j < PV) {
        int curr = D[i * PV + j];
        if (minv < curr) D[i * PV + j] = minv;
    }
}

/*******************************************************************************
 * run_with_block_size: host function that reads input, sets up device memory
 * and executes the blocked FW using the templated kernels for B.
 ******************************************************************************/
template<int B>
int run_with_block_size(const char *input_path) {
    using std::vector;

    std::ifstream in(input_path);
    if (!in) {
        std::cerr << "Cannot open input file: " << input_path << std::endl;
        return 1;
    }

    int V, E;
    in >> V >> E;
    if (!in) {
        std::cerr << "Bad input format" << std::endl;
        return 1;
    }

    const int BS = B;
    int N = (V + BS - 1) / BS;
    int PV = N * BS; // padded dimension

    // allocate host matrix and init
    vector<int> h_D(static_cast<size_t>(PV) * PV, INF);
    for (int i = 0; i < PV; ++i) {
        // set diagonal to zero for padded indices also (safe: padded vertices have no edges)
        h_D[i * PV + i] = 0;
    }

    for (int e = 0; e < E; ++e) {
        int src, dst, w;
        in >> src >> dst >> w;
        if (src < 0 || src >= V || dst < 0 || dst >= V) continue;
        h_D[src * PV + dst] = w;
    }
    in.close();

    // allocate device matrix
    int *d_D = nullptr;
    size_t bytes = sizeof(int) * static_cast<size_t>(PV) * PV;
    hipError_t err = hipMalloc(&d_D, bytes);
    if (err != hipSuccess) {
        std::cerr << "hipMalloc failed: " << hipGetErrorString(err) << std::endl;
        return 1;
    }
    err = hipMemcpy(d_D, h_D.data(), bytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
        std::cerr << "hipMemcpy H2D failed: " << hipGetErrorString(err) << std::endl;
        hipFree(d_D);
        return 1;
    }

    // launch configuration
    dim3 block_dim(BS, BS);

    // Main blocked Floyd-Warshall loop
    for (int k = 0; k < N; ++k) {
        // 1) pivot block (k,k)
        dim3 grid_p(1, 1);
        hipLaunchKernelGGL((pivot_update_kernel<B>), grid_p, block_dim, 0, 0, d_D, PV, k, N);

        // 2) update column blocks (all i != k)
        if (N > 1) {
            dim3 grid_rc(N, 1);
            hipLaunchKernelGGL((update_column_kernel<B>), grid_rc, block_dim, 0, 0, d_D, PV, k, N);
            hipLaunchKernelGGL((update_row_kernel<B>), grid_rc, block_dim, 0, 0, d_D, PV, k, N);
        } else {
            // when N==1 nothing else to update
        }

        // 3) update inner blocks: launch grid (N-1, N-1) and map indices to skip k
        if (N > 1) {
            dim3 grid_inner((N - 1), (N - 1));
            hipLaunchKernelGGL((update_inner_kernel<B>), grid_inner, block_dim, 0, 0, d_D, PV, k, N);
        }
        // NOTE: we intentionally do NOT call hipDeviceSynchronize() here to avoid host-side stalls.
        // Kernel launches are issued in order in the default stream; they'll be executed in that order
        // on device. We will synchronize once after all k iterations below.
    }

    // Wait for GPU completion and check errors
    hipDeviceSynchronize();
    hipError_t lastErr = hipGetLastError();
    if (lastErr != hipSuccess) {
        std::cerr << "Kernel launch / execution error: " << hipGetErrorString(lastErr) << std::endl;
        hipFree(d_D);
        return 1;
    }

    // copy back
    err = hipMemcpy(h_D.data(), d_D, bytes, hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
        std::cerr << "hipMemcpy D2H failed: " << hipGetErrorString(err) << std::endl;
        hipFree(d_D);
        return 1;
    }

    hipFree(d_D);

    // output only VxV top-left submatrix in row-major order
    std::ios::sync_with_stdio(false);
    std::cout.tie(nullptr);
    for (int i = 0; i < V; ++i) {
        for (int j = 0; j < V; ++j) {
            if (j) std::cout << ' ';
            std::cout << h_D[i * PV + j];
        }
        std::cout << '\n';
    }

    return 0;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " input.txt [B]" << std::endl;
        std::cerr << "Optional B (block size): 16 or 32. You can also set APSP_B env var." << std::endl;
        return 1;
    }

    int chosenB = 0;
    if (argc >= 3) {
        chosenB = std::atoi(argv[2]);
    } else {
        chosenB = choose_block_size_from_env_or_default();
    }

    const char* input_path = argv[1];

    if (chosenB == 16) {
        return run_with_block_size<16>(input_path);
    } else if (chosenB == 32) {
        return run_with_block_size<32>(input_path);
    } else {
        std::cerr << "Unsupported block size: " << chosenB << ". Supported: 16, 32" << std::endl;
        return 1;
    }
}  
