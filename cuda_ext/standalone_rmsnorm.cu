#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK_CUDA(call)                                                        \
  do {                                                                          \
    cudaError_t err__ = (call);                                                  \
    if (err__ != cudaSuccess) {                                                  \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,         \
                   cudaGetErrorString(err__));                                  \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

__global__ void rmsnorm_reduce_kernel(const half* __restrict__ x,
                                      float* __restrict__ inv_rms,
                                      int rows,
                                      int hidden,
                                      float eps) {
  extern __shared__ float smem[];
  int row = blockIdx.x;
  int tid = threadIdx.x;
  int base = row * hidden;

  float sum_sq = 0.0f;
  for (int col = tid; col < hidden; col += blockDim.x) {
    float v = __half2float(x[base + col]);
    sum_sq += v * v;
  }

  smem[tid] = sum_sq;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      smem[tid] += smem[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    inv_rms[row] = rsqrtf(smem[0] / hidden + eps);
  }
}

__global__ void rmsnorm_apply_kernel(const half* __restrict__ x,
                                     const half* __restrict__ weight,
                                     const float* __restrict__ inv_rms,
                                     half* __restrict__ out,
                                     int total,
                                     int hidden) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  int row = idx / hidden;
  int col = idx - row * hidden;
  float v = __half2float(x[idx]);
  float w = __half2float(weight[col]);
  out[idx] = __float2half_rn(v * inv_rms[row] * w);
}

__global__ void rmsnorm_fused_kernel(const half* __restrict__ x,
                                     const half* __restrict__ weight,
                                     half* __restrict__ out,
                                     int rows,
                                     int hidden,
                                     float eps) {
  extern __shared__ float smem[];
  int row = blockIdx.x;
  int tid = threadIdx.x;
  int base = row * hidden;

  float sum_sq = 0.0f;
  for (int col = tid; col < hidden; col += blockDim.x) {
    float v = __half2float(x[base + col]);
    sum_sq += v * v;
  }

  smem[tid] = sum_sq;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      smem[tid] += smem[tid + stride];
    }
    __syncthreads();
  }

  float inv = rsqrtf(smem[0] / hidden + eps);
  for (int col = tid; col < hidden; col += blockDim.x) {
    float v = __half2float(x[base + col]);
    float w = __half2float(weight[col]);
    out[base + col] = __float2half_rn(v * inv * w);
  }
}

float bench_two_kernel(const half* d_x,
                       const half* d_weight,
                       float* d_inv,
                       half* d_out,
                       int rows,
                       int hidden,
                       int repeat,
                       float eps) {
  const int threads = 256;
  const int total = rows * hidden;
  const int apply_blocks = (total + threads - 1) / threads;
  const size_t smem = threads * sizeof(float);

  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));
  CHECK_CUDA(cudaDeviceSynchronize());

  CHECK_CUDA(cudaEventRecord(start));
  for (int i = 0; i < repeat; ++i) {
    rmsnorm_reduce_kernel<<<rows, threads, smem>>>(d_x, d_inv, rows, hidden, eps);
    rmsnorm_apply_kernel<<<apply_blocks, threads>>>(d_x, d_weight, d_inv, d_out, total, hidden);
  }
  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaEventSynchronize(stop));
  CHECK_CUDA(cudaGetLastError());

  float ms = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  return ms / repeat;
}

float bench_fused(const half* d_x,
                  const half* d_weight,
                  half* d_out,
                  int rows,
                  int hidden,
                  int repeat,
                  float eps) {
  const int threads = 256;
  const size_t smem = threads * sizeof(float);

  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));
  CHECK_CUDA(cudaDeviceSynchronize());

  CHECK_CUDA(cudaEventRecord(start));
  for (int i = 0; i < repeat; ++i) {
    rmsnorm_fused_kernel<<<rows, threads, smem>>>(d_x, d_weight, d_out, rows, hidden, eps);
  }
  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaEventSynchronize(stop));
  CHECK_CUDA(cudaGetLastError());

  float ms = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  return ms / repeat;
}

int main(int argc, char** argv) {
  int rows = 512;
  int hidden = 1536;
  int repeat = 200;
  float eps = 1e-6f;

  if (argc >= 2) rows = std::atoi(argv[1]);
  if (argc >= 3) hidden = std::atoi(argv[2]);
  if (argc >= 4) repeat = std::atoi(argv[3]);

  int device = 0;
  CHECK_CUDA(cudaSetDevice(device));
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, device));

  const int total = rows * hidden;
  std::vector<half> h_x(total);
  std::vector<half> h_weight(hidden);
  std::vector<half> h_two(total);
  std::vector<half> h_fused(total);

  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (int i = 0; i < total; ++i) {
    h_x[i] = __float2half_rn(dist(rng));
  }
  for (int i = 0; i < hidden; ++i) {
    h_weight[i] = __float2half_rn(dist(rng));
  }

  half* d_x = nullptr;
  half* d_weight = nullptr;
  half* d_two = nullptr;
  half* d_fused = nullptr;
  float* d_inv = nullptr;

  CHECK_CUDA(cudaMalloc(&d_x, total * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&d_weight, hidden * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&d_two, total * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&d_fused, total * sizeof(half)));
  CHECK_CUDA(cudaMalloc(&d_inv, rows * sizeof(float)));

  CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), total * sizeof(half), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_weight, h_weight.data(), hidden * sizeof(half), cudaMemcpyHostToDevice));

  for (int i = 0; i < 20; ++i) {
    (void)bench_two_kernel(d_x, d_weight, d_inv, d_two, rows, hidden, 1, eps);
    (void)bench_fused(d_x, d_weight, d_fused, rows, hidden, 1, eps);
  }

  float two_ms = bench_two_kernel(d_x, d_weight, d_inv, d_two, rows, hidden, repeat, eps);
  float fused_ms = bench_fused(d_x, d_weight, d_fused, rows, hidden, repeat, eps);

  CHECK_CUDA(cudaMemcpy(h_two.data(), d_two, total * sizeof(half), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_fused.data(), d_fused, total * sizeof(half), cudaMemcpyDeviceToHost));

  float max_abs_err = 0.0f;
  for (int i = 0; i < total; ++i) {
    float a = __half2float(h_two[i]);
    float b = __half2float(h_fused[i]);
    max_abs_err = fmaxf(max_abs_err, fabsf(a - b));
  }

  double bytes_two = static_cast<double>(total) * sizeof(half) * 3.0
                   + static_cast<double>(hidden) * sizeof(half)
                   + static_cast<double>(rows) * sizeof(float) * 2.0;
  double bytes_fused = static_cast<double>(total) * sizeof(half) * 2.0
                     + static_cast<double>(hidden) * sizeof(half);
  double two_gbs = bytes_two / (two_ms / 1000.0) / 1e9;
  double fused_gbs = bytes_fused / (fused_ms / 1000.0) / 1e9;

  int threads = 256;
  int active_blocks_fused = 0;
  int active_blocks_reduce = 0;
  int active_blocks_apply = 0;
  CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks_fused, rmsnorm_fused_kernel, threads, threads * sizeof(float)));
  CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks_reduce, rmsnorm_reduce_kernel, threads, threads * sizeof(float)));
  CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks_apply, rmsnorm_apply_kernel, threads, 0));
  int max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
  float occ_fused = 100.0f * active_blocks_fused * threads / max_threads_per_sm;
  float occ_reduce = 100.0f * active_blocks_reduce * threads / max_threads_per_sm;
  float occ_apply = 100.0f * active_blocks_apply * threads / max_threads_per_sm;

  std::printf("GPU: %s\n", prop.name);
  std::printf("Rows: %d, Hidden: %d, Repeat: %d\n", rows, hidden, repeat);
  std::printf("Kernel config: blocks=%d, threads/block=%d, shared memory/block=%zu bytes\n",
              rows, threads, threads * sizeof(float));
  std::printf("Theoretical occupancy: reduce=%.1f%%, apply=%.1f%%, fused=%.1f%%\n",
              occ_reduce, occ_apply, occ_fused);
  std::printf("Two-kernel RMSNorm: %.6f ms, approx %.2f GB/s\n", two_ms, two_gbs);
  std::printf("Fused RMSNorm:      %.6f ms, approx %.2f GB/s\n", fused_ms, fused_gbs);
  std::printf("Speedup:            %.3fx\n", two_ms / fused_ms);
  std::printf("Max abs error:      %.8f\n", max_abs_err);

  CHECK_CUDA(cudaFree(d_x));
  CHECK_CUDA(cudaFree(d_weight));
  CHECK_CUDA(cudaFree(d_two));
  CHECK_CUDA(cudaFree(d_fused));
  CHECK_CUDA(cudaFree(d_inv));
  return 0;
}
