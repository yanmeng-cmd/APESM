#pragma once

#include "cuda_conv.cuh"

namespace apesm::cuda {

__global__ void qlinear_matmul_parts(const uint8_t* a, const uint8_t* w, const uint8_t* zw,
                                     const uint16_t* table, int za, int rows, int k, int cols,
                                     int chunks, int exact_below, int32_t* partial) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  const int chunk = blockIdx.z;
  if (col >= cols || row >= rows) return;
  const int zero = zw[col];
  int32_t sum = 0;
  constexpr int terms = 128;
  const int end = min(k, (chunk + 1) * terms);
  for (int i = chunk * terms; i < end; ++i) {
    const int x = int(a[size_t(row) * k + i]) - za;
    const int y = int(w[size_t(i) * cols + col]) - zero;
    const int ax = abs(x), ay = abs(y);
    const int magnitude = table && ax >= exact_below && ay >= exact_below
        ? table[ax * 256 + ay] : ax * ay;
    sum += ((x < 0) != (y < 0)) ? -magnitude : magnitude;
  }
  partial[(size_t(row) * chunks + chunk) * cols + col] = sum;
}

__global__ void qlinear_matmul_sum(const int32_t* partial, int32_t* result,
                                   int rows, int cols, int chunks) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (col >= cols || row >= rows) return;
  int32_t sum = 0;
  for (int chunk = 0; chunk < chunks; ++chunk)
    sum += partial[(size_t(row) * chunks + chunk) * cols + col];
  result[size_t(row) * cols + col] = sum;
}

struct MatMulWorkspace {
  Stream stream;
  Buffer<uint8_t> activations;
  Buffer<uint16_t> table;
  Buffer<int32_t> partial, result;
};

inline MatMulWorkspace& matmul_workspace() {
  static thread_local MatMulWorkspace workspace;
  return workspace;
}

struct MatMulWeights {
  Buffer<uint8_t> weight, zero;

  MatMulWeights(const uint8_t* data, int k, int cols, const uint8_t* zw, bool per_col) {
    const cudaStream_t stream = matmul_workspace().stream.value;
    weight.upload(data, size_t(k) * cols, stream);
    std::vector<uint8_t> zeros(cols, zw[0]);
    if (per_col) std::copy_n(zw, cols, zeros.data());
    zero.upload(zeros.data(), cols, stream);
    check(cudaStreamSynchronize(stream));
  }
};

inline void matmul(const uint8_t* input, int rows, int k, int cols, int za,
                   const MatMulWeights& w, const Multiplier& multiply, int32_t* output,
                   int exact_below) {
  check_dot_length(k);
  if (rows <= 0 || rows > 65535 || cols <= 0)
    throw std::runtime_error("Unsupported CUDA MatMul shape");
  auto& work = matmul_workspace();
  const cudaStream_t stream = work.stream.value;
  work.activations.upload(input, size_t(rows)*k, stream);
  const auto* table = multiply.table_data();
  if (table) work.table.upload(table, 256*256, stream);
  const int chunks = (k + 127) / 128;
  work.partial.reserve(size_t(rows) * chunks * cols);
  work.result.reserve(size_t(rows) * cols);
  constexpr int threads = 64;
  const int tiles = (cols + threads - 1) / threads;
  qlinear_matmul_parts<<<dim3(tiles, rows, chunks), threads, 0, stream>>>(
      work.activations.data, w.weight.data, w.zero.data, table ? work.table.data : nullptr,
      za, rows, k, cols, chunks, exact_below, work.partial.data);
  check(cudaGetLastError());
  qlinear_matmul_sum<<<dim3(tiles, rows), threads, 0, stream>>>(
      work.partial.data, work.result.data, rows, cols, chunks);
  check(cudaGetLastError());
  check(cudaMemcpyAsync(output, work.result.data, size_t(rows) * cols * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
}

}  // namespace apesm::cuda
