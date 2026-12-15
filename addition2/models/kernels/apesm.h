#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace apesm {

class Multiplier {
 public:
  explicit Multiplier(const std::string& path = "") {
    if (path.empty()) return;
    std::ifstream file(path, std::ios::binary);
    table_.resize(256 * 256);
    for (auto& product : table_) {
      const int lo = file.get();
      const int hi = file.get();
      if (lo < 0 || hi < 0) throw std::runtime_error("Invalid LUT: " + path);
      product = static_cast<uint16_t>(lo | hi << 8);
    }
    if (file.get() != EOF) throw std::runtime_error("Invalid LUT size: " + path);
  }

  uint16_t operator()(uint8_t activation, uint8_t weight) const {
    return table_.empty() ? uint16_t(unsigned(activation) * weight)
                          : table_[unsigned(activation) * 256 + weight];
  }

  // Inputs are widened differences between 8-bit codes and zero points.
  int32_t signed_product(int32_t activation, int32_t weight) const {
    const auto activation_magnitude = uint8_t(activation < 0 ? -activation : activation);
    const auto weight_magnitude = uint8_t(weight < 0 ? -weight : weight);
    const int32_t magnitude = (*this)(activation_magnitude, weight_magnitude);
    return (activation < 0) != (weight < 0) ? -magnitude : magnitude;
  }

  const uint16_t* table_data() const { return table_.empty() ? nullptr : table_.data(); }

 private:
  std::vector<uint16_t> table_;
};

inline void check_dot_length(int64_t count) {
  if (count <= 0 || count > INT32_MAX / UINT16_MAX)
    throw std::runtime_error("Unsupported dot-product length");
}

struct Conv2D {
  int batch, ih, iw, ic, oh, ow, oc, kh, kw;
  int stride_h, stride_w, dilation_h, dilation_w, pad_top, pad_left, groups;
  bool nhwc;
  bool depthwise;
  bool include_padding;
};

template<class Input, class Weight, class Output, class Requantize>
void conv_centered(const Conv2D& c, const Input* input, const Weight* weight,
                   const int32_t* bias, int32_t za, const int32_t* zw,
                   const Multiplier& multiply, Requantize requantize,
                   Output* output, int threads) {
  const int in_group = c.ic / c.groups;
  const int out_group = c.oc / c.groups;
  check_dot_length(int64_t(c.kh) * c.kw * in_group);
  #pragma omp parallel for collapse(2) num_threads(threads)
  for (int n = 0; n < c.batch; ++n) {
    for (int oc = 0; oc < c.oc; ++oc) {
      const int input_start = (oc / out_group) * in_group;
      const int32_t weight_zero = zw[oc];
      for (int oy = 0; oy < c.oh; ++oy) {
        for (int ox = 0; ox < c.ow; ++ox) {
          int32_t dot = 0;
          for (int ky = 0; ky < c.kh; ++ky) {
            const int iy = oy * c.stride_h + ky * c.dilation_h - c.pad_top;
            for (int kx = 0; kx < c.kw; ++kx) {
              const int ix = ox * c.stride_w + kx * c.dilation_w - c.pad_left;
              const bool valid = iy >= 0 && ix >= 0 && iy < c.ih && ix < c.iw;
              if (!valid && !c.include_padding) continue;
              for (int ch = 0; ch < in_group; ++ch) {
                const int ic = input_start + ch;
                Input a = static_cast<Input>(za);
                if (valid) {
                  const auto offset = c.nhwc
                    ? ((size_t(n) * c.ih + iy) * c.iw + ix) * c.ic + ic
                    : ((size_t(n) * c.ic + ic) * c.ih + iy) * c.iw + ix;
                  a = input[offset];
                }
                const auto offset = c.depthwise
                  ? (size_t(ky) * c.kw + kx) * c.oc + oc
                  : c.nhwc
                    ? ((size_t(oc) * c.kh + ky) * c.kw + kx) * in_group + ch
                    : ((size_t(oc) * in_group + ch) * c.kh + ky) * c.kw + kx;
                dot += multiply.signed_product(int32_t(a) - za,
                                               int32_t(weight[offset]) - weight_zero);
              }
            }
          }
          const auto offset = c.nhwc
            ? ((size_t(n) * c.oh + oy) * c.ow + ox) * c.oc + oc
            : ((size_t(n) * c.oc + oc) * c.oh + oy) * c.ow + ox;
          output[offset] = requantize(int64_t(dot) + (bias ? bias[oc] : 0), oc);
        }
      }
    }
  }
}

struct MatMulWeights {
  int k, cols;
  std::vector<uint8_t> transposed;

  MatMulWeights(const uint8_t* source, int k, int cols)
      : k(k), cols(cols), transposed(size_t(k) * cols) {
    check_dot_length(k);
    for (int i = 0; i < k; ++i)
      for (int col = 0; col < cols; ++col)
        transposed[size_t(col) * k + i] = source[size_t(i) * cols + col];
  }
};

inline void matmul_u8(const uint8_t* input, int rows, const MatMulWeights& w,
                      int32_t za, const uint8_t* zw, bool per_col,
                      const Multiplier& multiply, int32_t* output, int threads) {
  #pragma omp parallel for collapse(2) num_threads(threads)
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < w.cols; ++col) {
      const auto* a = input + size_t(row) * w.k;
      const auto* b = w.transposed.data() + size_t(col) * w.k;
      const int32_t weight_zero = zw[per_col ? col : 0];
      int32_t result = 0;
      for (int i = 0; i < w.k; ++i)
        result += multiply.signed_product(int32_t(a[i]) - za, int32_t(b[i]) - weight_zero);
      output[size_t(row) * w.cols + col] = result;
    }
  }
}

}  // namespace apesm
