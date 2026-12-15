#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#include "apesm.h"
#ifdef APESM_CUDA_CONV
#include "cuda_conv.cuh"
#endif
#ifdef APESM_CUDA_MATMUL
#include "cuda_matmul.cuh"
#endif

#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace {

std::atomic<uint64_t> multiplications{0}, calls{0};

std::shared_ptr<const apesm::Multiplier> table_for(const std::string& path) {
  static std::mutex lock;
  static std::unordered_map<std::string, std::weak_ptr<const apesm::Multiplier>> tables;
  std::lock_guard guard(lock);
  auto table = tables[path].lock();
  if (!table) {
    table = std::make_shared<const apesm::Multiplier>(path);
    tables[path] = table;
  }
  return table;
}

size_t count_of(const Ort::ConstValue& tensor) {
  return tensor.GetTensorTypeAndShapeInfo().GetElementCount();
}

struct Kernel {
  const OrtApi& api;
  std::shared_ptr<const apesm::Multiplier> multiply;
  int threads;

  Kernel(const OrtApi& api, const OrtKernelInfo* raw)
    : api(api), multiply(table_for(Ort::ConstKernelInfo(raw).GetAttribute<std::string>("apesm_table"))),
      threads(int(Ort::ConstKernelInfo(raw).GetAttribute<int64_t>("apesm_threads"))) {}
};

struct MatMul : Kernel {
#ifdef APESM_CUDA_MATMUL
  int exact_below = 0;
  bool mutable_weights = false;
  MatMul(const OrtApi& api, const OrtKernelInfo* raw) : Kernel(api, raw) {
    int64_t value = 0;
    if (auto* status = api.KernelInfoGetAttribute_int64(raw, "apesm_exact_below", &value))
      api.ReleaseStatus(status);
    if (value < 0 || value > 256) throw std::runtime_error("Invalid APESM exact cutoff");
    exact_below = int(value);
    value = 0;
    if (auto* status = api.KernelInfoGetAttribute_int64(raw, "apesm_mutable_weights", &value))
      api.ReleaseStatus(status);
    mutable_weights = value != 0;
  }
#else
  using Kernel::Kernel;
#endif
  std::once_flag initialized;
#ifdef APESM_CUDA_MATMUL
  std::unique_ptr<apesm::cuda::MatMulWeights> weights;
#else
  std::unique_ptr<apesm::MatMulWeights> weights;
#endif

  OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
    try {
      Ort::KernelContext ctx(raw);
      const auto a = ctx.GetInput(0), w = ctx.GetInput(1);
      const auto za = ctx.GetInput(2), zw = ctx.GetInput(3);
      auto output_shape = a.GetTensorTypeAndShapeInfo().GetShape();
      const auto ws = w.GetTensorTypeAndShapeInfo().GetShape();
      if ((output_shape.size() != 2 && output_shape.size() != 3) ||
          ws.size() != 2 || output_shape.back() != ws[0] || count_of(za) != 1 ||
          (count_of(zw) != 1 && count_of(zw) != size_t(ws[1])))
        throw std::runtime_error("Unsupported APESM MatMulInteger shape");
      const int k = int(ws[0]), cols = int(ws[1]);
      size_t rows = count_of(a) / k;
      if (rows > INT32_MAX) throw std::runtime_error("APESM MatMulInteger row count exceeds INT32");
#ifdef APESM_CUDA_MATMUL
      auto load_weights = [&] {
        return std::make_unique<apesm::cuda::MatMulWeights>(
            w.GetTensorData<uint8_t>(), k, cols, zw.GetTensorData<uint8_t>(), count_of(zw) != 1);
      };
      std::unique_ptr<apesm::cuda::MatMulWeights> current;
      if (mutable_weights) {
        current = load_weights();
      } else {
        std::call_once(initialized, [&] { weights = load_weights(); });
      }
#else
      std::call_once(initialized, [&] {
        weights = std::make_unique<apesm::MatMulWeights>(w.GetTensorData<uint8_t>(), k, cols);
      });
#endif
      output_shape.back() = cols;
      auto y = ctx.GetOutput(0, output_shape);
#ifdef APESM_CUDA_MATMUL
      apesm::cuda::matmul(a.GetTensorData<uint8_t>(), int(rows), k, cols, *za.GetTensorData<uint8_t>(),
                         *(current ? current : weights), *multiply, y.GetTensorMutableData<int32_t>(), exact_below);
#else
      apesm::matmul_u8(a.GetTensorData<uint8_t>(), int(rows), *weights,
                       *za.GetTensorData<uint8_t>(), zw.GetTensorData<uint8_t>(), count_of(zw) != 1,
                       *multiply, y.GetTensorMutableData<int32_t>(), threads);
#endif
      multiplications += rows * k * cols;
      ++calls;
      return nullptr;
    } catch (const std::exception& e) {
      return api.CreateStatus(ORT_FAIL, e.what());
    }
  }
};

struct Conv : Kernel {
  int groups;
  std::vector<int64_t> strides, dilation, pads;
  std::once_flag initialized;
  std::vector<int32_t> zero_weights;

  Conv(const OrtApi& api, const OrtKernelInfo* raw)
      : Kernel(api, raw),
        groups(int(Ort::ConstKernelInfo(raw).GetAttribute<int64_t>("group"))),
        strides(Ort::ConstKernelInfo(raw).GetAttributes<int64_t>("strides")),
        dilation(Ort::ConstKernelInfo(raw).GetAttributes<int64_t>("dilations")),
        pads(Ort::ConstKernelInfo(raw).GetAttributes<int64_t>("pads")) {}

  OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
    try {
      Ort::KernelContext ctx(raw);
      const auto x = ctx.GetInput(0), w = ctx.GetInput(3);
      const auto ws = ctx.GetInput(4), wz = ctx.GetInput(5);
      const auto sx = x.GetTensorTypeAndShapeInfo().GetShape();
      const auto sw = w.GetTensorTypeAndShapeInfo().GetShape();
      if (sx.size() != 4 || sw.size() != 4 || strides.size() != 2 ||
          dilation.size() != 2 || pads.size() != 4 || groups < 1 ||
          sx[1] != groups * sw[1] || sw[0] % groups ||
          (count_of(ws) != 1 && count_of(ws) != size_t(sw[0])) ||
          (count_of(wz) != 1 && count_of(wz) != size_t(sw[0])))
        throw std::runtime_error("Unsupported APESM QLinearConv shape");

      std::call_once(initialized, [&] {
        const auto* zero = wz.GetTensorData<int8_t>();
        const bool per_channel = count_of(wz) != 1;
        zero_weights.resize(sw[0]);
        for (int64_t j = 0; j < sw[0]; ++j) zero_weights[j] = zero[per_channel ? j : 0];
      });

      const auto extent = [&](int axis) {
        return (sx[axis+2] + pads[axis] + pads[axis+2] - (sw[axis+2]-1)*dilation[axis]-1)
          / strides[axis] + 1;
      };
      const std::vector<int64_t> sy{sx[0], sw[0], extent(0), extent(1)};
      auto y = ctx.GetOutput(0, sy);
      const float x_scale = *ctx.GetInput(1).GetTensorData<float>();
      const float y_scale = *ctx.GetInput(6).GetTensorData<float>();
      const int32_t za = *ctx.GetInput(2).GetTensorData<uint8_t>();
      const int32_t y_zero = *ctx.GetInput(7).GetTensorData<uint8_t>();
      const auto* w_scale = ws.GetTensorData<float>();
      const bool per_channel = count_of(ws) != 1;
      std::vector<float> scales(sw[0]);
      for (int64_t i = 0; i < sw[0]; ++i)
        scales[i] = (x_scale * w_scale[per_channel ? i : 0]) / y_scale;

      // ORT CPU QLinearConv uses activation-zero-point padding in its im2col path.
      const apesm::Conv2D c{int(sx[0]), int(sx[2]), int(sx[3]), int(sx[1]), int(sy[2]), int(sy[3]),
                           int(sw[0]), int(sw[2]), int(sw[3]), int(strides[0]), int(strides[1]),
                           int(dilation[0]), int(dilation[1]), int(pads[0]), int(pads[1]), groups,
                           false, false, true};
#ifdef APESM_CUDA_CONV
      apesm::cuda_conv(c, x.GetTensorData<uint8_t>(), w.GetTensorData<int8_t>(),
                      ctx.GetInput(8).GetTensorData<int32_t>(), za, zero_weights.data(),
                      *multiply, scales.data(), y_zero, y.GetTensorMutableData<uint8_t>());
#else
      const auto requantize = [&](int64_t value, int channel) {
        const float scaled = static_cast<float>(value) * scales[channel];
        const float clipped = std::clamp(scaled, float(-y_zero), float(255-y_zero));
        return uint8_t(int(std::nearbyint(clipped)) + y_zero);
      };
      apesm::conv_centered(c, x.GetTensorData<uint8_t>(), w.GetTensorData<int8_t>(),
                           ctx.GetInput(8).GetTensorData<int32_t>(), za, zero_weights.data(),
                           *multiply, requantize, y.GetTensorMutableData<uint8_t>(), threads);
#endif
      multiplications += uint64_t(c.batch) * c.oh * c.ow * c.oc * c.kh * c.kw * (c.ic / c.groups);
      ++calls;
      return nullptr;
    } catch (const std::exception& e) {
      return api.CreateStatus(ORT_FAIL, e.what());
    }
  }
};

template<class T>
struct Operator : Ort::CustomOpBase<Operator<T>, T, true> {
  const char* name;
  const std::vector<ONNXTensorElementDataType> inputs;
  ONNXTensorElementDataType output;

  Operator(const char* name, std::vector<ONNXTensorElementDataType> inputs,
           ONNXTensorElementDataType output)
      : name(name), inputs(std::move(inputs)), output(output) {}
  const char* GetName() const { return name; }
  size_t GetInputTypeCount() const { return inputs.size(); }
  ONNXTensorElementDataType GetInputType(size_t i) const { return inputs[i]; }
  size_t GetOutputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return output; }
  OrtStatusPtr CreateKernelV2(const OrtApi& api, const OrtKernelInfo* info, void** result) const noexcept {
    try {
      *result = new T(api, info);
      return nullptr;
    } catch (const std::exception& e) {
      return api.CreateStatus(ORT_FAIL, e.what());
    }
  }
};

}  // namespace

extern "C" OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* base) {
  const auto* api = base->GetApi(ORT_API_VERSION);
  Ort::InitApi(api);
  try {
    constexpr auto u8 = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    constexpr auto i8 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    constexpr auto i32 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    constexpr auto f32 = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    static const Operator<MatMul> matmul("MatMulU8", {u8,u8,u8,u8}, i32);
    static const Operator<Conv> conv("QConvU8", {u8,f32,u8,i8,f32,i8,f32,u8,i32}, u8);
    static Ort::CustomOpDomain domain = [] {
      Ort::CustomOpDomain value("apesm");
      value.Add(&matmul);
      value.Add(&conv);
      return value;
    }();
    return api->AddCustomOpDomain(options, domain);
  } catch (const std::exception& e) {
    return api->CreateStatus(ORT_FAIL, e.what());
  }
}

extern "C" uint64_t apesm_multiplications() { return multiplications.load(); }
extern "C" uint64_t apesm_calls() { return calls.load(); }
extern "C" void apesm_reset_stats() { multiplications = 0; calls = 0; }
