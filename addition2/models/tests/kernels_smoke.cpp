#include "apesm.h"

#include <array>
#include <cstdlib>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const auto exact = apesm::Multiplier();
  const auto hp = apesm::Multiplier(argv[1]);
  const auto lp = apesm::Multiplier(argv[2]);
  if (exact(255, 255) != 65025 || exact(0, 255) != 0)
    throw std::runtime_error("Exact multiplication endpoints");
  if (exact.signed_product(-255, 255) != -65025 || lp.signed_product(64, -1) != -64)
    throw std::runtime_error("Signed magnitude multiplication");

  const std::array<uint8_t, 4> a{60, 14, 255, 0};
  const std::array<uint8_t, 4> w{253, 255, 130, 0};
  const std::array<uint8_t, 2> wz{128, 32};
  const apesm::MatMulWeights matrix(w.data(), 2, 2);
  size_t changed_hp = 0, changed_lp = 0;
  for (const auto* mul : {&exact, &hp, &lp}) {
    for (int code = 0; code < 256; ++code) {
      if (mul->signed_product(0, -code) || mul->signed_product(-code, 0))
        throw std::runtime_error("Zero-valued operand produced a nonzero product");
    }
    std::array<int32_t, 4> output{};
    apesm::matmul_u8(a.data(), 2, matrix, 10, wz.data(), true, *mul, output.data(), 1);
    for (int row = 0; row < 2; ++row) {
      for (int col = 0; col < 2; ++col) {
        int expected = 0;
        for (int i = 0; i < 2; ++i) {
          const int x = int(a[row*2+i]) - 10;
          const int weight = int(w[i*2+col]) - wz[col];
          const int sign = (x < 0) == (weight < 0) ? 1 : -1;
          const int product = sign * int((*mul)(std::abs(x), std::abs(weight)));
          const int error = product - x * weight;
          expected += product;
          if (error && mul == &hp) ++changed_hp;
          if (error && mul == &lp) ++changed_lp;
        }
        if (expected != output[row*2+col]) throw std::runtime_error("Matrix dot-product mismatch");
      }
    }
  }
  if (!changed_hp || !changed_lp) throw std::runtime_error("No approximate products exercised");

  // Two channels, a single valid spatial point and a left/right padded filter.
  apesm::Conv2D depthwise{1,1,1,2, 1,1,2, 1,3, 1,1,1,1, 0,1,2, true,true,false};
  const std::array<uint8_t, 2> feature{74,14};
  const std::array<uint8_t, 6> filter{125,126,127,132,133,134};
  const std::array<int32_t, 2> bias{1,-1}, zero{128,136};
  const auto requantize = [](int64_t v, int) { return uint8_t(std::clamp(v+128, int64_t(0), int64_t(255))); };
  auto check = [&](bool pad) {
    depthwise.include_padding = pad;
    std::array<uint8_t, 2> out{};
    apesm::conv_centered(depthwise, feature.data(), filter.data(), bias.data(),
                         10, zero.data(), lp, requantize, out.data(), 1);
    const std::array<uint8_t, 2> expected{65,111};
    if (out != expected) throw std::runtime_error("Depthwise padding mismatch");
  };
  check(false);
  check(true);
  std::cout << "APESM kernel smoke passed\n";
}
