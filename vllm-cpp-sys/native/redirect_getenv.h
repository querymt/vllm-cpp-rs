#pragma once

#if !defined(__clang__) && !defined(__PRAGMA_REDEFINE_EXTNAME)
#error "Bundled native settings require compiler support for #pragma redefine_extname"
#endif

// GCC must see this before the libc declaration. This renames the C linkage
// symbol also imported by <cstdlib> as std::getenv, not the C++ identifier.
#if defined(__APPLE__)
// Clang writes the replacement verbatim; Mach-O C symbols have a leading '_'.
#pragma redefine_extname getenv _vllm_cpp_bindings_getenv
#else
#pragma redefine_extname getenv vllm_cpp_bindings_getenv
#endif
#include <cstdlib>
