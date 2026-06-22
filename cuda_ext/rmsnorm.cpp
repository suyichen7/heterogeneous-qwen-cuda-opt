#include <torch/extension.h>

void launch_rmsnorm(at::Tensor x, at::Tensor weight, at::Tensor out, double eps);

at::Tensor rmsnorm_forward(at::Tensor x, at::Tensor weight, double eps) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA tensor");
  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
  TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
  TORCH_CHECK(x.scalar_type() == weight.scalar_type(), "x and weight must have the same dtype");
  TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dimensions");

  const auto hidden = x.size(-1);
  TORCH_CHECK(weight.numel() == hidden, "weight length must equal x.size(-1)");

  auto out = torch::empty_like(x);
  launch_rmsnorm(x, weight, out, eps);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &rmsnorm_forward, "RMSNorm forward (CUDA)");
}
