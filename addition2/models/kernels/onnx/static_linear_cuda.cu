#include "apesm.h"
#include "cuda_matmul.cuh"
#include <string>

namespace {
thread_local std::string last_error;
}

extern "C" const char* apesm_static_error() { return last_error.c_str(); }

extern "C" void* apesm_static_table(const char* file) {
  try { return new apesm::Multiplier(file); }
  catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}

extern "C" void* apesm_static_weights(const uint8_t* w, int k, int cols, const uint8_t* zero) {
  try { return new apesm::cuda::MatMulWeights(w,k,cols,zero,true); }
  catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}

extern "C" int apesm_static_matmul(void* weights, void* table, const uint8_t* a, int rows,
                                    int k, int cols, int zero, int32_t* out) {
  try {
    apesm::cuda::matmul(a,rows,k,cols,zero,*static_cast<apesm::cuda::MatMulWeights*>(weights),
                       *static_cast<apesm::Multiplier*>(table),out,0);
    return 0;
  } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

extern "C" void apesm_static_free_weights(void* w) { delete static_cast<apesm::cuda::MatMulWeights*>(w); }
extern "C" void apesm_static_free_table(void* t) { delete static_cast<apesm::Multiplier*>(t); }
