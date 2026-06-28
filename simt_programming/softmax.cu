#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>

// Warp 内 Online 合并规约
__device__ void warpReduceOnline(float& m, float& d)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m2 = __shfl_down_sync(0xffffffff, m, offset);
        float d2 = __shfl_down_sync(0xffffffff, d, offset);

        float m_new = fmaxf(m, m2);
        d = d * expf(m - m_new) + d2 * expf(m2 - m_new);
        m = m_new;
    }
}

__global__ void online_softmax(float* input, float* output, int M, int N)
{
    int bdim = blockDim.x;
    int bidx = blockIdx.x;
    int tidx = threadIdx.x;
    int widx = tidx / 32;
    int lane = tidx % 32;

    float* x = input + bidx * N;
    float* y = output + bidx * N;

    // 第 1 遍：每线程 Online 处理一段
    float local_m = -INFINITY;
    float local_d = 0.0f;

    for (int i = tidx; i < N; i += bdim) {
        float xi = x[i];
        float m_new = fmaxf(local_m, xi);
        local_d = local_d * expf(local_m - m_new) + expf(xi - m_new);
        local_m = m_new;
    }

    // 第一级：Warp 内合并
    warpReduceOnline(local_m, local_d);

    // Warp 间通过 Shared Memory 交换
    __shared__ float warp_m[32];
    __shared__ float warp_d[32];

    if (lane == 0) {
        warp_m[widx] = local_m;
        warp_d[widx] = local_d;
    }
    __syncthreads();

    // 第二级：Warp 0 做最终合并
    if (widx == 0) {
        int num_warps = bdim / 32;
        local_m = (lane < num_warps) ? warp_m[lane] : -INFINITY;
        local_d = (lane < num_warps) ? warp_d[lane] : 0.0f;
        warpReduceOnline(local_m, local_d);
    }

    // 广播最终结果
    __shared__ float final_m, final_d;
    if (tidx == 0) {
        final_m = local_m;
        final_d = local_d;
    }
    __syncthreads();

    float row_max = final_m;
    float inv_sum = 1.0f / final_d;

    // 第 2 遍：归一化输出
    for (int i = tidx; i < N; i += bdim) {
        y[i] = expf(x[i] - row_max) * inv_sum;
    }
}

void online_softmax_cpu(const std::vector<float>& input, std::vector<float>& output, int M, int N)
{
    for (int row = 0; row < M; ++row) {
        float max_val = -INFINITY;
        float sum_exp = 0.0f;

        for (int col = 0; col < N; ++col) {
            float val = input[row * N + col];
            if (val > max_val) {
                max_val = val;
            }
        }

        for (int col = 0; col < N; ++col) {
            float val = input[row * N + col];
            sum_exp += expf(val - max_val);
        }

        for (int col = 0; col < N; ++col) {
            float val = input[row * N + col];
            output[row * N + col] = expf(val - max_val) / sum_exp;
        }
    }
}

void verify_results(const std::vector<float>& gpu_output, const std::vector<float>& cpu_output, int M, int N)
{
    for (int i = 0; i < M * N; ++i) {
        if (fabs(gpu_output[i] - cpu_output[i]) > 1e-5) {
            std::cerr << "Mismatch at index " << i << ": GPU = " << gpu_output[i] << ", CPU = " << cpu_output[i]
                      << std::endl;
            return;
        }
    }
    std::cout << "Results match!" << std::endl;
}

int main()
{
    int M = 512;
    int N = 1024;

    std::vector<float> h_input(M * N);
    std::vector<float> h_output(M * N);

    // Initialize input data
    for (int i = 0; i < M * N; ++i) {
        h_input[i] = static_cast<float>(rand()) / RAND_MAX;
    }

    float* d_input;
    float* d_output;

    cudaMalloc(&d_input, M * N * sizeof(float));
    cudaMalloc(&d_output, M * N * sizeof(float));

    cudaMemcpy(d_input, h_input.data(), M * N * sizeof(float), cudaMemcpyHostToDevice);

    dim3 blockDim(256);
    dim3 gridDim(M);

    online_softmax<<<gridDim, blockDim>>>(d_input, d_output, M, N);

    cudaMemcpy(h_output.data(), d_output, M * N * sizeof(float), cudaMemcpyDeviceToHost);

    std::vector<float> cpu_output(M * N);
    online_softmax_cpu(h_input, cpu_output, M, N);
    verify_results(h_output, cpu_output, M, N);

    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
