#include "apesm.h"
#include "tensorflow/lite/builtin_ops.h"
#include "tensorflow/lite/core/c/builtin_op_data.h"
#include "tensorflow/lite/core/c/common.h"

#include <atomic>
#include <cmath>
#include <memory>
#include <limits>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

namespace {

std::atomic<uint64_t> multiplications{0}, calls{0};

struct State {
  apesm::Multiplier multiply;
  std::ofstream trace;
  int threads;
  TfLiteDelegate delegate{};

  State(const std::string& table, const std::string& path, int workers)
      : multiply(table), threads(workers) {
    if (!path.empty()) {
      trace.open(path, std::ios::binary);
      if (!trace) throw std::runtime_error("Cannot open TFLite output trace");
    }
  }
};

struct Operator {
  int input, weight, bias, output;
  bool depthwise;
  int sh, sw, dh, dw;
  TfLitePadding padding;
  TfLiteFusedActivation activation;
};

struct Partition {
  State* state;
  std::vector<Operator> ops;
  std::unordered_set<int> outputs;
  std::unordered_map<int, std::vector<uint8_t>> temporary;
};

void* init(TfLiteContext* ctx, const char* bytes, size_t) {
  const auto& params = *reinterpret_cast<const TfLiteDelegateParams*>(bytes);
  try {
    auto partition = std::make_unique<Partition>();
    partition->state = static_cast<State*>(params.delegate->data_);
    for (int i = 0; i < params.output_tensors->size; ++i)
      partition->outputs.insert(params.output_tensors->data[i]);
    for (int i = 0; i < params.nodes_to_replace->size; ++i) {
      TfLiteNode* node = nullptr;
      TfLiteRegistration* reg = nullptr;
      if (ctx->GetNodeAndRegistration(ctx, params.nodes_to_replace->data[i], &node, &reg) != kTfLiteOk)
        throw std::runtime_error("Cannot read delegated node");
      Operator op{node->inputs->data[0], node->inputs->data[1], node->inputs->data[2],
                  node->outputs->data[0], reg->builtin_code == kTfLiteBuiltinDepthwiseConv2d,
                  1, 1, 1, 1, kTfLitePaddingUnknown, kTfLiteActNone};
      if (op.depthwise) {
        const auto& p = *static_cast<const TfLiteDepthwiseConvParams*>(node->builtin_data);
        op.sh = p.stride_height; op.sw = p.stride_width;
        op.dh = p.dilation_height_factor; op.dw = p.dilation_width_factor;
        op.padding = p.padding; op.activation = p.activation;
      } else {
        const auto& p = *static_cast<const TfLiteConvParams*>(node->builtin_data);
        op.sh = p.stride_height; op.sw = p.stride_width;
        op.dh = p.dilation_height_factor; op.dw = p.dilation_width_factor;
        op.padding = p.padding; op.activation = p.activation;
      }
      partition->ops.push_back(op);
    }
    return partition.release();
  } catch (const std::exception& e) {
    ctx->ReportError(ctx, "%s", e.what());
    return nullptr;
  }
}

void destroy(TfLiteContext*, void* data) {
  delete static_cast<Partition*>(data);
}

int32_t multiply_quantized(int32_t value, int32_t q, int shift) {
  const int left = std::max(0, shift);
  const int right = std::max(0, -shift);
  const int64_t shifted = int64_t(value) * (int64_t(1) << left);
  const int64_t product = shifted * q;
  const int64_t nudge = product >= 0 ? (1LL << 30) : (1 - (1LL << 30));
  const int64_t rounded_high = (product + nudge) / (1LL << 31);
  const int64_t mask = (1LL << right) - 1;
  const int64_t remainder = rounded_high & mask;
  const int64_t threshold = (mask >> 1) + (rounded_high < 0);
  return static_cast<int32_t>((rounded_high >> right) + (remainder > threshold));
}

uint64_t count_multiplications(const apesm::Conv2D& c) {
  uint64_t height = 0, width = 0;
  for (int y = 0; y < c.oh; ++y)
    for (int ky = 0; ky < c.kh; ++ky) {
      int iy = y * c.stride_h + ky * c.dilation_h - c.pad_top;
      height += iy >= 0 && iy < c.ih;
    }
  for (int x = 0; x < c.ow; ++x)
    for (int kx = 0; kx < c.kw; ++kx) {
      int ix = x * c.stride_w + kx * c.dilation_w - c.pad_left;
      width += ix >= 0 && ix < c.iw;
    }
  return height * width * c.batch * c.oc * (c.ic / c.groups);
}

template<class Code>
void evaluate_quantized(TfLiteContext* ctx, Partition& part, const Operator& op) {
  const TfLiteTensor& x = ctx->tensors[op.input];
  const TfLiteTensor& w = ctx->tensors[op.weight];
  const TfLiteTensor& b = ctx->tensors[op.bias];
  TfLiteTensor& y = ctx->tensors[op.output];
  constexpr bool signed_codes = std::is_same_v<Code, int8_t>;
  constexpr auto type = signed_codes ? kTfLiteInt8 : kTfLiteUInt8;
  if (x.dims->size != 4 || w.dims->size != 4 || y.dims->size != 4 ||
      x.type != type || w.type != type || y.type != type ||
      b.type != kTfLiteInt32 || !w.data.raw_const || !b.data.i32)
    throw std::runtime_error("Expected a static quantized TFLite convolution");

  const int* xd = x.dims->data;
  const int* wd = w.dims->data;
  const int* yd = y.dims->data;
  apesm::Conv2D c{xd[0], xd[1], xd[2], xd[3], yd[1], yd[2], yd[3], wd[1], wd[2],
                  op.sh, op.sw, op.dh, op.dw, 0, 0, op.depthwise ? xd[3] : 1,
                  true, op.depthwise, false};
  if (op.padding == kTfLitePaddingSame) {
    c.pad_top = std::max(0, (c.oh - 1) * op.sh + (c.kh - 1) * op.dh + 1 - c.ih) / 2;
    c.pad_left = std::max(0, (c.ow - 1) * op.sw + (c.kw - 1) * op.dw + 1 - c.iw) / 2;
  } else if (op.padding != kTfLitePaddingValid) {
    throw std::runtime_error("Unsupported TFLite padding");
  }

  const size_t size = size_t(c.batch) * c.oh * c.ow * c.oc;
  const auto prev = part.temporary.find(op.input);
  const auto* input = prev == part.temporary.end()
    ? reinterpret_cast<const Code*>(x.data.raw_const)
    : reinterpret_cast<const Code*>(prev->second.data());
  Code* output;
  if (part.outputs.count(op.output)) {
    output = reinterpret_cast<Code*>(y.data.raw);
    if (!output || y.bytes < size) throw std::runtime_error("Missing TFLite output buffer");
  } else {
    auto& temp = part.temporary[op.output];
    temp.resize(size);
    output = reinterpret_cast<Code*>(temp.data());
  }
  if (!input) throw std::runtime_error("Missing TFLite input buffer");

  if (!(y.params.scale > 0)) throw std::runtime_error("Invalid TFLite output scale");
  const TfLiteAffineQuantization* affine = nullptr;
  if constexpr (signed_codes) {
    affine = static_cast<const TfLiteAffineQuantization*>(w.quantization.params);
    if (w.quantization.type != kTfLiteAffineQuantization || !affine ||
        !affine->scale || !affine->zero_point ||
        (affine->scale->size != 1 && affine->scale->size != c.oc) ||
        (affine->zero_point->size != 1 && affine->zero_point->size != c.oc) ||
        (affine->scale->size > 1 && affine->quantized_dimension != (op.depthwise ? 3 : 0)))
      throw std::runtime_error("Invalid INT8 TFLite filter quantization");
  }
  std::vector<int32_t> zero_w(c.oc, w.params.zero_point), scales(c.oc);
  std::vector<int> shifts(c.oc);
  for (int channel = 0; channel < c.oc; ++channel) {
    // UINT8 rounds the input/weight scale product to float.
    double product_scale = double(x.params.scale * w.params.scale);
    if constexpr (signed_codes) {
      product_scale = double(x.params.scale) *
        affine->scale->data[affine->scale->size == 1 ? 0 : channel];
      zero_w[channel] = affine->zero_point->data[affine->zero_point->size == 1 ? 0 : channel];
      if (zero_w[channel] != 0) throw std::runtime_error("INT8 filters must be symmetric");
    }
    int& shift = shifts[channel];
    int64_t q = std::llround(std::frexp(product_scale / y.params.scale, &shift) * (1LL << 31));
    if (q == 1LL << 31) { q /= 2; ++shift; }
    if (shift < -31) { q = 0; shift = 0; }
    if (shift > 7) throw std::runtime_error("Unsupported TFLite multiplier exponent");
    scales[channel] = int32_t(q);
  }

  constexpr int code_low = std::numeric_limits<Code>::min();
  constexpr int code_high = std::numeric_limits<Code>::max();
  const auto activation_code = [&](float value) {
    return std::clamp(int(std::round(value / y.params.scale)) + y.params.zero_point,
                      code_low, code_high);
  };
  int low = code_low, high = code_high;
  switch (op.activation) {
    case kTfLiteActNone: break;
    case kTfLiteActRelu: low = activation_code(0); break;
    case kTfLiteActRelu6: low = activation_code(0); high = activation_code(6); break;
    case kTfLiteActReluN1To1: low = activation_code(-1); high = activation_code(1); break;
    default: throw std::runtime_error("Unsupported fused TFLite activation");
  }
  const auto requantize = [&](int64_t value, int channel) {
    const int32_t scaled = multiply_quantized(int32_t(value), scales[channel], shifts[channel]);
    return Code(std::clamp(int64_t(scaled) + y.params.zero_point, int64_t(low), int64_t(high)));
  };
  const auto* weight = reinterpret_cast<const Code*>(w.data.raw_const);
  apesm::conv_centered(c, input, weight, b.data.i32, x.params.zero_point, zero_w.data(),
                       part.state->multiply, requantize, output, part.state->threads);
  multiplications += count_multiplications(c);
  ++calls;
  auto& trace = part.state->trace;
  if (trace.is_open()) {
    const uint32_t id = op.output, length = size;
    trace.write(reinterpret_cast<const char*>(&id), sizeof(id));
    trace.write(reinterpret_cast<const char*>(&length), sizeof(length));
    trace.write(reinterpret_cast<const char*>(output), size);
    trace.flush();
  }
}

TfLiteStatus invoke(TfLiteContext* ctx, TfLiteNode* node) {
  try {
    auto* part = static_cast<Partition*>(node->user_data);
    if (!part) throw std::runtime_error("Cannot initialize APESM delegate partition");
    for (const auto& op : part->ops) {
      if (ctx->tensors[op.input].type == kTfLiteInt8)
        evaluate_quantized<int8_t>(ctx, *part, op);
      else
        evaluate_quantized<uint8_t>(ctx, *part, op);
    }
    return kTfLiteOk;
  } catch (const std::exception& e) {
    ctx->ReportError(ctx, "%s", e.what());
    return kTfLiteError;
  }
}

TfLiteStatus prepare(TfLiteContext* ctx, TfLiteDelegate* delegate) {
  TfLiteIntArray* plan = nullptr;
  if (ctx->GetExecutionPlan(ctx, &plan) != kTfLiteOk) return kTfLiteError;
  std::vector<int> ids{0};
  for (int i = 0; i < plan->size; ++i) {
    TfLiteNode* node = nullptr;
    TfLiteRegistration* reg = nullptr;
    if (ctx->GetNodeAndRegistration(ctx, plan->data[i], &node, &reg) != kTfLiteOk)
      return kTfLiteError;
    if (reg->builtin_code == kTfLiteBuiltinConv2d || reg->builtin_code == kTfLiteBuiltinDepthwiseConv2d)
      ids.push_back(plan->data[i]);
  }
  ids[0] = int(ids.size()) - 1;
  if (!ids[0]) return kTfLiteError;
  TfLiteRegistration reg{};
  reg.init = init;
  reg.free = destroy;
  reg.invoke = invoke;
  reg.builtin_code = kTfLiteBuiltinDelegate;
  reg.custom_name = "APESMConv";
  reg.version = 1;
  return ctx->ReplaceNodeSubsetsWithDelegateKernels(ctx, reg,
    reinterpret_cast<const TfLiteIntArray*>(ids.data()), delegate);
}

}  // namespace

extern "C" TfLiteDelegate* tflite_plugin_create_delegate(
    const char* const* keys, const char* const* values, size_t count, void (*report)(const char*)) {
  try {
    std::string table, trace;
    int threads = 1;
    for (size_t i = 0; i < count; ++i) {
      const std::string key = keys[i];
      if (key == "table") table = values[i];
      if (key == "trace") trace = values[i];
      if (key == "threads") threads = std::stoi(values[i]);
    }
    auto state = std::make_unique<State>(table, trace, threads);
    state->delegate.data_ = state.get();
    state->delegate.Prepare = prepare;
    return &state.release()->delegate;
  } catch (const std::exception& e) {
    report(e.what());
    return nullptr;
  }
}

extern "C" void tflite_plugin_destroy_delegate(TfLiteDelegate* delegate) {
  if (delegate) delete static_cast<State*>(delegate->data_);
}
extern "C" uint64_t apesm_multiplications() { return multiplications.load(); }
extern "C" uint64_t apesm_calls() { return calls.load(); }
extern "C" void apesm_reset_stats() { multiplications = 0; calls = 0; }

// The training CPU reference shares the deployed dot product and requantization.
extern "C" void* apesm_training_multiplier(const char* table) {
  try {
    return new apesm::Multiplier(table);
  } catch (...) {
    return nullptr;
  }
}

extern "C" void apesm_training_free(void* handle) {
  delete static_cast<apesm::Multiplier*>(handle);
}

extern "C" int apesm_training_conv(
    const void* handle, const uint8_t* input, const uint8_t* weight,
    const int32_t* bias, const int32_t* shape, int depthwise,
    int za, int zw, int zo, int q, int shift, int low, int high,
    uint8_t* output, int threads) {
  try {
    const apesm::Conv2D c{
      shape[0], shape[1], shape[2], shape[3], shape[4], shape[5], shape[6],
      shape[7], shape[8], shape[9], shape[10], shape[11], shape[12],
      shape[13], shape[14], depthwise ? shape[3] : 1, true, bool(depthwise), false};
    const std::vector<int32_t> zero_w(c.oc, zw);
    const auto requantize = [&](int64_t v, int) {
      return uint8_t(std::clamp(int64_t(multiply_quantized(int32_t(v), q, shift)) + zo,
                                int64_t(low), int64_t(high)));
    };
    apesm::conv_centered(c, input, weight, bias, za, zero_w.data(),
                         *static_cast<const apesm::Multiplier*>(handle),
                         requantize, output, threads);
    return 0;
  } catch (...) {
    return 1;
  }
}
