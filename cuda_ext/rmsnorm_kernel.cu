#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/Dispatch.h>

template <typename scalar_t>
__global__ void rmsnorm_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ weight,
    scalar_t* __restrict__ out,
    int rows,
    int hidden,
    float eps) {
  extern __shared__ float smem[];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;

  float sum_sq = 0.0f;
  const int base = row * hidden;
  for (int col = tid; col < hidden; col += blockDim.x) {
    float v = static_cast<float>(x[base + col]);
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

  const float inv_rms = rsqrtf(smem[0] / hidden + eps);
  for (int col = tid; col < hidden; col += blockDim.x) {
    float v = static_cast<float>(x[base + col]);
    float w = static_cast<float>(weight[col]);
    out[base + col] = static_cast<scalar_t>(v * inv_rms * w);
  }
}

void launch_rmsnorm(at::Tensor x, at::Tensor weight, at::Tensor out, double eps) {
  const int hidden = static_cast<int>(x.size(-1));
  const int rows = static_cast<int>(x.numel() / hidden);
  const int threads = 256;
  const dim3 grid(rows);
  const dim3 block(threads);
  const size_t shared = threads * sizeof(float);
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND_HALF(x.scalar_type(), "rmsnorm_forward_cuda", [&] {
    rmsnorm_kernel<scalar_t><<<grid, block, shared, stream>>>(
        x.data_ptr<scalar_t>(),
        weight.data_ptr<scalar_t>(),
        out.data_ptr<scalar_t>(),
        rows,
        hidden,
        static_cast<float>(eps));
  });
}
