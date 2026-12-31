# Included by project(vllm_cpp) in the upstream root directory.
function(vllm_cpp_bindings_settings)
  set(shim "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/settings.cpp")
  set(header "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/redirect_getenv.h")
  target_sources(vllm PRIVATE "${shim}")

  # These are the only callers that read the supported settings. Do not change
  # global flags or redirect reads made by other translation units or libraries.
  get_target_property(vllm_sources vllm SOURCES)
  foreach(file IN ITEMS
      src/vllm/entrypoints/openai/serving_chat.cpp
      src/vllm/entrypoints/openai/serving_utils.cpp
      src/vt/cpu/cpu_threadpool.cpp
      src/vllm/model_executor/models/inkling2_loop_ops.cpp)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${file}" OR NOT file IN_LIST vllm_sources)
      message(FATAL_ERROR "Native settings caller missing from the vllm target: ${file}")
    endif()
    set_property(SOURCE "${file}" APPEND PROPERTY COMPILE_OPTIONS "-include" "${header}")
  endforeach()
endfunction()

# The hook runs before the upstream project has declared its targets.
cmake_language(DEFER CALL vllm_cpp_bindings_settings)
