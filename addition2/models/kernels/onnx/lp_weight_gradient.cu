#include <cuda_runtime.h>
#include <cstdint>

namespace {

__device__ int signed_lookup(int a, int w, const uint16_t* lut) {
  int magnitude = lut[abs(a)*256 + abs(w)];
  return ((a < 0) != (w < 0)) ? -magnitude : magnitude;
}

__global__ void weight_gradient(const uint8_t* a, const uint8_t* w, const float* upstream,
                                const uint16_t* lut, float* output, int rows, int k, int cols,
                                int za, int zw, float activation_scale, int radius) {
  int i = blockIdx.y;
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= cols) return;
  int code = w[i*cols + j];
  int low = max(0, code-radius);
  int high = min(255, code+radius);
  float total = 0.f;
  for (int t = 0; t < rows; ++t) {
    int x = int(a[t*k+i])-za;
    int difference = signed_lookup(x,high-zw,lut)-signed_lookup(x,low-zw,lut);
    total = fmaf(float(difference),upstream[t*cols+j],total);
  }
  output[i*cols+j] = total*activation_scale/float(high-low);
}

__global__ void weight_moves(const uint8_t* a, const uint8_t* w, const float* upstream,
                             const uint16_t* lut, float* minus, float* plus, int rows,
                             int k, int cols, int za, int zw, float activation_scale) {
  int i = blockIdx.y;
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= cols) return;
  int code = w[i*cols+j];
  int center = code-zw;
  int low = max(0,code-1)-zw;
  int high = min(255,code+1)-zw;
  float left = 0.f, right = 0.f;
  for (int t = 0; t < rows; ++t) {
    int x = int(a[t*k+i])-za;
    int base = signed_lookup(x,center,lut);
    float g = upstream[t*cols+j];
    left = fmaf(float(signed_lookup(x,low,lut)-base),g,left);
    right = fmaf(float(signed_lookup(x,high,lut)-base),g,right);
  }
  minus[i*cols+j] = activation_scale*left;
  plus[i*cols+j] = activation_scale*right;
}

}  // namespace

extern "C" int apesm_lp_weight_gradient(
    const uint8_t* a, const uint8_t* w, const float* upstream, const uint16_t* lut,
    float* output, int rows, int k, int cols, int za, int zw, float activation_scale,
    int radius, cudaStream_t stream) {
  if (rows < 1 || k < 1 || k > 65535 || cols < 1 || radius < 1 || radius > 16)
    return int(cudaErrorInvalidValue);
  constexpr int threads = 64;
  weight_gradient<<<dim3((cols+threads-1)/threads,k),threads,0,stream>>>(
      a,w,upstream,lut,output,rows,k,cols,za,zw,activation_scale,radius);
  return int(cudaGetLastError());
}

extern "C" int apesm_lp_weight_moves(
    const uint8_t* a, const uint8_t* w, const float* upstream, const uint16_t* lut,
    float* minus, float* plus, int rows, int k, int cols, int za, int zw,
    float activation_scale, cudaStream_t stream) {
  if (rows < 1 || k < 1 || k > 65535 || cols < 1)
    return int(cudaErrorInvalidValue);
  constexpr int threads = 64;
  weight_moves<<<dim3((cols+threads-1)/threads,k),threads,0,stream>>>(
      a,w,upstream,lut,minus,plus,rows,k,cols,za,zw,activation_scale);
  return int(cudaGetLastError());
}
