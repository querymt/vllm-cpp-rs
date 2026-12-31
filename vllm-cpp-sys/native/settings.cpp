#include <algorithm>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <type_traits>

#include "vllm/entrypoints/model_loader.h"
#include "vllm/entrypoints/openai/tool_parsers/detect.h"
#include "vllm/model_executor/model_loader/gguf_keep_quant.h"
#include "vllm/model_executor/model_loader/gguf_reader.h"
#include "vt/backend.h"
#ifdef VLLM_CPP_CUDA
#include "vt/cuda/cuda_device_caps.h"
#endif
#ifdef VLLM_CPP_HIP
#include "vt/rocm/rocm_runtime.h"
#endif

namespace {
struct Settings {
  std::uint32_t threads = 0;
  char cap[2] = "0";
  char ping[2] = "1";
  char cpu[4] = {};  // Upstream's kMaxThreads is 512.
};

std::mutex settings_mutex;
Settings* settings = nullptr;
bool cap_read_without_env = false;
bool cpu_read = false;

char* CopyString(const std::string& value) {
  auto* out = static_cast<char*>(std::malloc(value.size() + 1));
  if (out) std::memcpy(out, value.c_str(), value.size() + 1);
  return out;  // Released with vllm_string_free.
}
}  // namespace

// The vllm_* prefix exports this entry point from the bundled shared build.
extern "C" __attribute__((visibility("default"))) std::int32_t
vllm_cpp_bindings_init_settings(std::uint32_t threads) noexcept {
  if (threads > 512) return -2;
  std::lock_guard lock(settings_mutex);
  if (settings && settings->threads != 0) {
    return threads == 0 || threads == settings->threads
        ? 0 : static_cast<std::int32_t>(settings->threads);
  }
  if (cap_read_without_env || (threads != 0 && cpu_read)) return -1;

  if (!settings) {
    // Published strings are immutable and survive even library unload.
    settings = new (std::nothrow) Settings;
    if (!settings) return -3;
  }
  if (threads != 0) {
    // This buffer has never been published: readers only use it once threads is set.
    std::snprintf(settings->cpu, sizeof(settings->cpu), "%u", static_cast<unsigned>(threads));
    settings->threads = threads;
  }
  return 0;
}

extern "C" __attribute__((visibility("hidden"))) char*
vllm_cpp_bindings_getenv(const char* name) noexcept {
  const bool cap = std::strcmp(name, "VT_SERVER_MAX_NEW_TOKENS") == 0;
  const bool cpu = std::strcmp(name, "VLLM_CPP_CPU_THREADS") == 0;
  // This translation unit is deliberately compiled without the forced include.
  if (!cap && !cpu && std::strcmp(name, "VT_SERVER_SSE_PING_S") != 0) {
    return std::getenv(name);
  }

  std::lock_guard lock(settings_mutex);
  if (cpu) {
    cpu_read = true;
    return settings && settings->threads != 0 ? settings->cpu : std::getenv(name);
  }
  char* env = std::getenv(name);
  if (env && env[0] != '\0') return env;
  if (!settings) {
    cap_read_without_env |= cap;
    return env;
  }
  return cap ? settings->cap : settings->ping;
}

extern "C" __attribute__((visibility("default"))) char*
vllm_cpp_bindings_detect_tool_parser(const char* data, std::size_t len) noexcept {
  try {
    return CopyString(vllm::entrypoints::openai::DetectToolParser(std::string(data, len)));
  } catch (...) {
    return nullptr;
  }
}

namespace {
struct GgufArchitecture {
  std::string_view prefix;
  const char* registry;
  bool ordinary_kv;
};

// The native GGUF dispatch is private and its builders require model metadata.
// The integration test compares these names against the bundled dispatch and builders.
constexpr GgufArchitecture kGgufArchitectures[] = {
    {"deepseek4", "DeepseekV4ForCausalLM", false},
    {"muse-glimmer", "MuseGlimmerForCausalLM", true},
    {"qwen35", "Qwen3_5ForConditionalGeneration", false},
    {"qwen35moe", "Qwen3_5MoeForConditionalGeneration", false},
    {"qwen3next", "Qwen3_5MoeForConditionalGeneration", false},
    {"qwen3", "Qwen3ForCausalLM", true},
    {"qwen4exp", "Qwen4ExpForConditionalGeneration", false},
    {"glm5next", "Glm5NextForConditionalGeneration", false},
    {"glm-dsa", "GlmMoeDsaForCausalLM", false},
    {"laguna", "LagunaForCausalLM", true},
    {"kolibri1", "Kolibri1ForCausalLM", true},
    {"flint", "FlintForCausalLM", true},
    {"olala", "OlalaForCausalLM", false},
    {"hy_v4_flash", "HyV4FlashForCausalLM", false},
    {"inkling2_loop", "Inkling2LoopForConditionalGeneration", false},
};

struct GgufTextMetadata {
  char* architecture;
  std::size_t architecture_len;
  char* chat;
  std::size_t chat_len;
  std::uint64_t context_length;
  std::uint64_t layer_count;
  std::uint64_t kv_head_count;
  std::uint64_t head_width;
  std::uint64_t embedding_width;
  std::uint64_t attention_head_count;
  std::uint64_t tensor_bytes;
};

struct GgufTextEstimate {
  GgufTextMetadata metadata;
  const char* registered_architecture;
  bool ordinary_kv;
  // CPU, CUDA, ROCm, Metal, Vulkan. Zero means no estimate.
  std::array<std::uint64_t, 5> resident_bytes;
  std::uint8_t qwen3_nk_head_devices;
  std::uint64_t cuda_check_types;
};

bool EnvOnOr(const char* name, bool fallback) {
  const char* value = std::getenv(name);
  if (!value) return fallback;
  const std::string_view v(value);
  return !v.empty() && v != "0" && v != "off" && v != "false";
}

bool AddBytes(std::uint64_t& total, std::uint64_t bytes) {
  if (bytes > std::numeric_limits<std::uint64_t>::max() - total) return false;
  total += bytes;
  return true;
}

// Mirrors the provider's checkpoint budget, not peak memory or backend repacking.
// Use native encoding admission; device defaults describe the named backend
// even if it is not registered in this build. This never probes a device.
struct GgufWeightEstimate {
  explicit GgufWeightEstimate(const GgufArchitecture* model)
      : arch(model ? model->prefix : ""), valid(model != nullptr),
        keep_quant(!EnvOnOr("VT_CPU_REF", false) && EnvOnOr("VT_GGUF_KEEP_QUANT", true)) {}

  bool Count(const vllm::GgufTensorInfo& tensor) {
    if (tensor.shape.empty() || tensor.shape.size() > 4 || tensor.nbytes == 0) return false;
    switch (tensor.ggml_type) {
      case 0: case 1: case 30: // F32, F16, BF16
      case 8: case 12: case 13: case 14: // Q8_0 and Q4_K through Q6_K
        break;
      default:
        return false;
    }
    std::uint64_t elements = 1;
    for (const auto dim : tensor.shape) {
      if (dim <= 0 || elements > UINT64_MAX / static_cast<std::uint64_t>(dim)) return false;
      elements *= static_cast<std::uint64_t>(dim);
    }
    const std::string_view name = tensor.name;
    const bool embedding = name == "token_embd.weight";
    const bool output = name == "output.weight";
    const bool norm = name.find("norm.weight") != std::string_view::npos;
    const bool f32 = (arch == "laguna" && (embedding || norm ||
                      name.ends_with(".ffn_gate_inp.weight") || name.ends_with(".exp_probs_b.bias"))) ||
                     (arch == "kolibri1" && norm);
    const std::uint64_t width = f32 ? 4 : 2;
    if (elements > UINT64_MAX / width) return false;
    const auto expanded = elements * width;
    const bool matmul = output || (name.starts_with("blk.") &&
        (name.ends_with(".attn_output.weight") || name.ends_with(".ffn_down.weight")));
    vt::DType dtype;
    const bool packed = arch == "qwen3" && keep_quant && tensor.shape.size() == 2 &&
        (embedding ? vllm::KeepQuantGatherDType(tensor.ggml_type, &dtype)
                   : matmul && vllm::KeepQuantDType(tensor.ggml_type, &dtype)) &&
        tensor.shape.back() % vt::BlockElems(dtype) == 0;
    for (std::size_t device = 0; device < resident.size(); ++device) {
      const bool keep = packed && device != 3 && (!embedding || device != 4);
      if (!AddBytes(resident[device], keep ? tensor.nbytes : std::max<std::uint64_t>(expanded, tensor.nbytes))) {
        return false;
      }
      if (embedding) tied_head[device] = keep ? tensor.nbytes : expanded;
    }
    has_head |= output;
    return true;
  }

  std::array<std::uint64_t, 5> Finish() {
    if (!valid) return {};
    if (!has_head) {
      for (std::size_t device = 0; device < resident.size(); ++device) {
        if (!AddBytes(resident[device], tied_head[device])) return {};
      }
    }
    return resident;
  }

  std::string_view arch;
  bool valid;
  bool keep_quant;
  bool has_head = false;
  std::array<std::uint64_t, 5> resident{};
  std::array<std::uint64_t, 5> tied_head{};
};

// Qwen3's separate GGUF head is consumed by Matmul, not MatmulBT.
// Match OwnMatmulWeight: retained and expand_nk tensors both stay [N, K].
std::uint8_t Qwen3NkHeadDevices(const vllm::GgufTensorInfo& head) {
  using vt::DeviceType;
  constexpr DeviceType devices[] = {DeviceType::kCPU, DeviceType::kCUDA,
      DeviceType::kROCM, DeviceType::kMETAL, DeviceType::kVULKAN};
  std::uint8_t result = 0;
  if (head.shape.size() != 2) return result;
  for (std::size_t i = 0; i < std::size(devices); ++i) {
    // Qwen3 GGUF uses BF16 activations in the supported path.
    auto policy = vllm::GgufLoadPolicy::FromEnv(devices[i], vt::DType::kBF16);
    policy.nvfp4_fp4 = false;
    policy.nvfp4_w4a4 = false;
    const auto residency = policy.Route(head, vllm::GgufTensorRole::kMatmulWeight);
    if (policy.expand_nk || vllm::GgufResidencyKeepsBlockWeights(residency)) {
      result |= static_cast<std::uint8_t>(1u << i);
    }
  }
  return result;
}

std::uint64_t ReadScalar(const vllm::GgufValue* kv) {
  if (!kv) return 0;
  return std::visit([](const auto& value) -> std::uint64_t {
    using T = std::decay_t<decltype(value)>;
    if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
      if (value > 0) return static_cast<std::uint64_t>(value);
    }
    // Do not infer a scalar from per-layer arrays.
    return 0;
  }, kv->v);
}

bool ReadGgufText(const char* path, GgufTextMetadata* out, GgufTextEstimate* estimates) noexcept {
  try {
    const auto file = vllm::GgufFile::Open(path);
    GgufTextMetadata result{};
    const GgufArchitecture* model = nullptr;
    using StringOwner = std::unique_ptr<char, decltype(&std::free)>;
    StringOwner architecture(nullptr, &std::free), chat(nullptr, &std::free);
    if (const auto* kv = file.FindKv("general.architecture")) {
      const auto* arch = std::get_if<std::string>(&kv->v);
      if (!arch || arch->empty()) return false;
      architecture.reset(CopyString(*arch));
      if (!architecture) return false;
      result.architecture_len = arch->size();
      if (estimates) {
        for (const auto& candidate : kGgufArchitectures) {
          if (candidate.prefix == *arch) {
            model = &candidate;
            break;
          }
        }
      }
      const auto scalar = [&](const char* suffix) {
        return ReadScalar(file.FindKv(*arch + suffix));
      };
      result.context_length = scalar(".context_length");
      result.layer_count = scalar(".block_count");
      result.kv_head_count = scalar(".attention.head_count_kv");
      result.head_width = scalar(".attention.key_length");
      result.embedding_width = scalar(".embedding_length");
      result.attention_head_count = scalar(".attention.head_count");
    }
    if (const auto* kv = file.FindKv("tokenizer.chat_template")) {
      const auto* value = std::get_if<std::string>(&kv->v);
      if (!value) return false;
      chat.reset(CopyString(*value));
      if (!chat) return false;
      result.chat_len = value->size();
    }
    GgufWeightEstimate estimate(model);
    const auto& tensors = file.Tensors();
    const bool untied = estimates && std::any_of(tensors.begin(), tensors.end(),
        [](const auto& tensor) { return tensor.name == "output.weight"; });
    std::uint64_t cuda_check_types = 0;
    for (const auto& tensor : tensors) {
      if (estimates && tensor.ggml_type < 64 && !(untied && tensor.name == "token_embd.weight")) {
        cuda_check_types |= std::uint64_t{1} << tensor.ggml_type;
      }
      if (!AddBytes(result.tensor_bytes, tensor.nbytes)) return false;
      if (estimate.valid) estimate.valid = estimate.Count(tensor);
      if (estimates && model && model->prefix == "qwen3" && tensor.name == "output.weight") {
        estimates->qwen3_nk_head_devices = Qwen3NkHeadDevices(tensor);
      }
    }
    if (estimates) {
      estimates->registered_architecture = model ? model->registry : nullptr;
      estimates->ordinary_kv = model && model->ordinary_kv;
      estimates->resident_bytes = estimate.Finish();
      estimates->cuda_check_types = cuda_check_types;
    }
    result.architecture = architecture.release();
    result.chat = chat.release();
    *out = result;
    return true;
  } catch (...) {
    return false;
  }
}
}  // namespace

extern "C" __attribute__((visibility("default"))) bool
vllm_cpp_bindings_gguf_text_metadata(const char* path, GgufTextMetadata* out) noexcept {
  return ReadGgufText(path, out, nullptr);
}

extern "C" __attribute__((visibility("default"))) bool
vllm_cpp_bindings_gguf_text_estimate(const char* path, GgufTextEstimate* out) noexcept {
  return ReadGgufText(path, &out->metadata, out);
}

extern "C" __attribute__((visibility("default"))) const char*
vllm_cpp_bindings_resolve_model_device(const char* arch, std::size_t len,
                                     std::int32_t requested) noexcept {
  try {
    return vt::DeviceTypeName(vllm::entrypoints::ResolveModelDeviceType(
        std::string_view(arch, len), static_cast<vllm::Device>(requested)));
  } catch (...) {
    return nullptr;
  }
}

extern "C" __attribute__((visibility("default"))) std::int32_t
vllm_cpp_bindings_device_memory_info(const char* name, std::uint64_t* free_bytes,
                                    [[maybe_unused]] bool* integrated) noexcept {
  try {
    vt::DeviceType type;
    if (!vt::DeviceTypeFromName(name, &type)) return -2;
    if (type != vt::DeviceType::kCUDA && type != vt::DeviceType::kROCM) return 0;

    // The model resolver's type-only backend lookup also uses ordinal zero.
    constexpr int index = 0;
    const auto* backend = vt::TryGetBackend(vt::Device{type, index});
    if (!backend) return 0;
    std::size_t free = 0;
    if (!backend->DeviceMemoryInfo(&free, nullptr)) return -1;

    switch (type) {
#ifdef VLLM_CPP_CUDA
      case vt::DeviceType::kCUDA: {
        const auto& caps = vt::cuda::GetDeviceCaps(index);
        if (!caps.valid) return -1;
        *integrated = caps.integrated;
        break;
      }
#endif
#ifdef VLLM_CPP_HIP
      case vt::DeviceType::kROCM:
        *integrated = vt::rocm::IntegratedDevice(index);
        break;
#endif
      default:
        return 0;
    }
    *free_bytes = free;
    return 1;
  } catch (...) {
    return -1;
  }
}
