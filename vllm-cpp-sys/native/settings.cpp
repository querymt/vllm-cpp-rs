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
}  // namespace

extern "C" __attribute__((visibility("default"))) bool
vllm_cpp_bindings_gguf_text_metadata(const char* path, GgufTextMetadata* out) noexcept {
  try {
    const auto file = vllm::GgufFile::Open(path);
    GgufTextMetadata result{};
    using StringOwner = std::unique_ptr<char, decltype(&std::free)>;
    StringOwner architecture(nullptr, &std::free), chat(nullptr, &std::free);
    if (const auto* kv = file.FindKv("general.architecture")) {
      const auto* arch = std::get_if<std::string>(&kv->v);
      if (!arch || arch->empty()) return false;
      architecture.reset(CopyString(*arch));
      if (!architecture) return false;
      result.architecture_len = arch->size();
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
    for (const auto& tensor : file.Tensors()) {
      if (tensor.nbytes > std::numeric_limits<std::uint64_t>::max() - result.tensor_bytes) {
        return false;
      }
      result.tensor_bytes += tensor.nbytes;
    }
    result.architecture = architecture.release();
    result.chat = chat.release();
    *out = result;
    return true;
  } catch (...) {
    return false;
  }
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
