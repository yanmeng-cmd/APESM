#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace {

// Compute signed 8-bit products using a 256x256 unsigned lookup table.
__device__ __forceinline__ int signed_lp_lookup(int a, int w, const uint16_t* __restrict__ lut) {
  int ax = a < 0 ? -a : a;
  int aw = w < 0 ? -w : w;
  int mag = __ldg(&lut[ax * 256 + aw]);
  return ((a < 0) ^ (w < 0)) ? -mag : mag;
}

// Device-resident UINT8 x UINT8 -> INT32 matrix multiplication: row-major A[rows,k] times W[k,cols].
__global__ void lp_matmul_u8_kernel(const uint8_t* __restrict__ a,
                                    const uint8_t* __restrict__ w,
                                    const uint16_t* __restrict__ lut,
                                    int32_t* __restrict__ out,
                                    int rows, int k, int cols,
                                    int za, int zw) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y;
  if (row >= rows || col >= cols) return;

  const uint8_t* a_row = a + static_cast<size_t>(row) * k;
  int32_t acc = 0;
  for (int i = 0; i < k; ++i) {
    int x = static_cast<int>(a_row[i]) - za;
    int y = static_cast<int>(w[static_cast<size_t>(i) * cols + col]) - zw;
    acc += signed_lp_lookup(x, y, lut);
  }
  out[static_cast<size_t>(row) * cols + col] = acc;
}

}  // namespace

extern "C" int apesm_lp_matmul_gpu(const uint8_t* a, const uint8_t* w, const uint16_t* lut,
                                   int32_t* out, int rows, int k, int cols,
                                   int za, int zw, cudaStream_t stream) {
  if (rows <= 0 || k <= 0 || cols <= 0) return -1;
  constexpr int threads = 256;
  dim3 block(threads, 1);
  dim3 grid((cols + threads - 1) / threads, rows);
  lp_matmul_u8_kernel<<<grid, block, 0, stream>>>(a, w, lut, out, rows, k, cols, za, zw);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
