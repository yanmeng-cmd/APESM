#pragma once

#include <cuda_runtime.h>

namespace apesm {
namespace cuda {

inline void check(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

struct Stream {
  cudaStream_t value{};
  Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(value); }
};

template<class T>
struct Buffer {
  T* data = nullptr;
  size_t capacity = 0;

  ~Buffer() { cudaFree(data); }

  void reserve(size_t count) {
    if (count <= capacity) return;
    check(cudaFree(data));
    data = nullptr;
    capacity = 0;
    check(cudaMalloc(&data, count * sizeof(T)));
    capacity = count;
  }

  void upload(const T* source, size_t count, cudaStream_t stream) {
    reserve(count);
    check(cudaMemcpyAsync(data, source, count * sizeof(T), cudaMemcpyHostToDevice, stream));
  }
};

struct Workspace {
  Stream stream;
  Buffer<uint8_t> input, output;
  Buffer<int8_t> weights;
  Buffer<int32_t> bias, weight_zero;
  Buffer<float> scales;
  Buffer<uint16_t> table;
};

// Each thread produces one NCHW output. Threads in a warp share the filter
// and access neighboring spatial elements in the input.
__global__ void qlinear_conv(Conv2D c, const uint8_t* input, const int8_t* weights,
                             const int32_t* bias, int za, const int32_t* weight_zero,
                             const float* scales, int y_zero, const uint16_t* table,
                             uint8_t* output, size_t count) {
  const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const int ox = index % c.ow;
  const int oy = (index / c.ow) % c.oh;
  const int oc = (index / (size_t(c.ow) * c.oh)) % c.oc;
  const int n = index / (size_t(c.ow) * c.oh * c.oc);
  const int in_group = c.ic / c.groups;
  const int ic_start = oc / (c.oc / c.groups) * in_group;
  const int zw = weight_zero[oc];
  int dot = 0;
  for (int ch = 0; ch < in_group; ++ch) {
    for (int ky = 0; ky < c.kh; ++ky) {
      const int iy = oy * c.stride_h + ky * c.dilation_h - c.pad_top;
      if (iy < 0 || iy >= c.ih) continue;
      for (int kx = 0; kx < c.kw; ++kx) {
        const int ix = ox * c.stride_w + kx * c.dilation_w - c.pad_left;
        if (ix < 0 || ix >= c.iw) continue;
        const int a = int(input[((size_t(n)*c.ic + ic_start + ch)*c.ih + iy)*c.iw + ix]) - za;
        const int w = int(weights[((size_t(oc)*in_group + ch)*c.kh + ky)*c.kw + kx]) - zw;
        const int ma = abs(a), mw = abs(w);
        const int magnitude = table ? table[ma * 256 + mw] : ma * mw;
        dot += ((a < 0) != (w < 0)) ? -magnitude : magnitude;
      }
    }
  }
  const float value = __ll2float_rn(static_cast<long long>(dot) + bias[oc]);
  const float scaled = __fmul_rn(value, scales[oc]);
  const float clipped = fminf(fmaxf(scaled, -float(y_zero)), float(255 - y_zero));
  output[index] = uint8_t(__float2int_rn(clipped) + y_zero);
}

}  // namespace cuda

inline void cuda_conv(const Conv2D& c, const uint8_t* input, const int8_t* weights,
                      const int32_t* bias, int za, const int32_t* weight_zero,
                      const Multiplier& multiply, const float* scales, int y_zero,
                      uint8_t* output) {
  if (c.nhwc || c.depthwise) throw std::runtime_error("CUDA probe expects NCHW convolution");
  const size_t input_count = size_t(c.batch) * c.ic * c.ih * c.iw;
  const size_t output_count = size_t(c.batch) * c.oc * c.oh * c.ow;
  const size_t filter_terms = size_t(c.ic / c.groups) * c.kh * c.kw;
  check_dot_length(filter_terms);
  const size_t weight_count = c.oc * filter_terms;
  constexpr size_t table_entries = 256 * 256;
  // The probe accepts the staged ResNet shapes and uses one reused workspace.
  constexpr size_t buffer_limit = 64 * 1024 * 1024;
  if (input_count > buffer_limit || output_count > buffer_limit || weight_count > buffer_limit ||
      size_t(c.oc) * sizeof(int32_t) > buffer_limit)
    throw std::runtime_error("ResNet CUDA probe buffer exceeds 64 MiB");
  static thread_local cuda::Workspace workspace;
  const cudaStream_t stream = workspace.stream.value;
  workspace.input.upload(input, input_count, stream);
  workspace.weights.upload(weights, weight_count, stream);
  workspace.bias.upload(bias, c.oc, stream);
  workspace.weight_zero.upload(weight_zero, c.oc, stream);
  workspace.scales.upload(scales, c.oc, stream);
  workspace.output.reserve(output_count);
  const uint16_t* table = nullptr;
  if (const auto* host_table = multiply.table_data()) {
    workspace.table.upload(host_table, table_entries, stream);
    table = workspace.table.data;
  }
  constexpr int threads = 128;
  cuda::qlinear_conv<<<(output_count + threads - 1) / threads, threads, 0, stream>>>(
    c, workspace.input.data, workspace.weights.data, workspace.bias.data, za,
    workspace.weight_zero.data, workspace.scales.data, y_zero, table,
    workspace.output.data, output_count);
  cuda::check(cudaGetLastError());
  cuda::check(cudaMemcpyAsync(output, workspace.output.data, output_count,
                              cudaMemcpyDeviceToHost, stream));
  cuda::check(cudaStreamSynchronize(stream));
}

}  // namespace apesm
