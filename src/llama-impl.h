// llama-impl.h
//
// Internal utilities shared across all llama source files.
// Provides: string formatting, logging, tensor shape helpers,
// and the buft_list_t type for backend buffer selection.

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdarg>
#include <cstdio>
#include <string>
#include <vector>
#include <utility>

// ─────────────────────────────────────────────────────────────────────────────
// String formatting
//
// format() returns a std::string built from a printf-style format string.
// Used everywhere for error messages and tensor name construction.
// ─────────────────────────────────────────────────────────────────────────────

inline std::string format(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int n = vsnprintf(nullptr, 0, fmt, ap);
    va_end(ap);
    std::string buf(n + 1, '\0');
    vsnprintf(buf.data(), buf.size(), fmt, ap2);
    va_end(ap2);
    buf.resize(n);
    return buf;
}

// ─────────────────────────────────────────────────────────────────────────────
// Logging
//
// Only ERROR and WARN are unconditional. INFO and DEBUG are no-ops by default
// to keep output clean during normal runs. Change LLAMA_LOG_LEVEL to enable.
//
// Each macro flushes stderr so messages are visible even if the process crashes.
// ─────────────────────────────────────────────────────────────────────────────

#define LLAMA_LOG_ERROR(fmt, ...) \
    do { fprintf(stderr, "[ERROR] " fmt, ##__VA_ARGS__); fflush(stderr); } while (0)

#define LLAMA_LOG_WARN(fmt, ...) \
    do { fprintf(stderr, "[WARN]  " fmt, ##__VA_ARGS__); fflush(stderr); } while (0)

#define LLAMA_LOG_INFO(fmt, ...) \
    do { fprintf(stderr, "[INFO]  " fmt, ##__VA_ARGS__); fflush(stderr); } while (0)

// Debug logging is compiled out in release builds.
#ifdef NDEBUG
#define LLAMA_LOG_DEBUG(fmt, ...) do {} while (0)
#else
#define LLAMA_LOG_DEBUG(fmt, ...) \
    do { fprintf(stderr, "[DEBUG] " fmt, ##__VA_ARGS__); fflush(stderr); } while (0)
#endif

// ─────────────────────────────────────────────────────────────────────────────
// Tensor shape formatting
//
// Produces a string like "[4096, 28, 1, 1]" for debugging shape mismatches
// in the model loader.
// ─────────────────────────────────────────────────────────────────────────────

inline std::string llama_format_tensor_shape(const std::vector<int64_t> & ne) {
    std::string s = "[";
    for (size_t i = 0; i < ne.size(); ++i) {
        if (i > 0) s += ", ";
        s += std::to_string(ne[i]);
    }
    return s + "]";
}

inline std::string llama_format_tensor_shape(const ggml_tensor * t) {
    std::string s = "[";
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (i > 0) s += ", ";
        s += std::to_string(t->ne[i]);
        if (t->ne[i] == 1 && i >= 2) break;
    }
    return s + "]";
}

// ─────────────────────────────────────────────────────────────────────────────
// Backend buffer type list
//
// buft_list_t represents the ranked list of buffer types available for a
// given tensor placement (CPU, GPU layer, GPU input, etc.). The loader
// picks the first suitable type from this list.
//
// For single-GPU inference, the list typically has one or two entries:
//   [ (gpu_device, gpu_buffer_type) ]   — if GPU offload is enabled
//   [ (cpu_device, cpu_buffer_type) ]   — otherwise
// ─────────────────────────────────────────────────────────────────────────────

using buft_list_t = std::vector<std::pair<ggml_backend_dev_t, ggml_backend_buffer_type_t>>;

// ─────────────────────────────────────────────────────────────────────────────
// no_init<T>
//
// A trivially constructible wrapper used in load_all_data to avoid
// zero-initializing large read buffers.
// ─────────────────────────────────────────────────────────────────────────────

template<typename T>
struct no_init {
    T value;
    no_init() {} // deliberately uninitialized
    operator T & ()       { return value; }
    operator const T & () const { return value; }
    T * operator & ()     { return &value; }
};
