// llama-model-loader.cpp
//
// GGUF file loading for the educational transformer runtime.
//
// GGUF format layout (in order from file start):
//
//   [header]          magic, version, n_tensors, n_kv
//   [key-value pairs] hyperparameters, tokenizer config, etc.
//   [tensor info]     per-tensor: name, shape, dtype, data_offset
//   [padding]         aligns tensor data to GGUF_DEFAULT_ALIGNMENT bytes
//   [tensor data]     raw weight bytes, one tensor after another
//
// The four loading phases in this file mirror the four sections above:
//
//   constructor         → parse [header] + [key-value pairs] + [tensor info]
//   read_u32/f32/string → access [key-value pairs]
//   register_tensor     → select tensors from [tensor info]
//   load                → allocate buffer + copy from [tensor data]

#include "llama-model-loader.h"
#include "llama-impl.h"
#include "ggml.h"
#include "gguf.h"

#include <cstring>
#include <stdexcept>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// Phase 1: open file
//
// gguf_init_from_file() does three things:
//   a) Parses the GGUF header and key-value pairs into a gguf_context.
//   b) Populates a ggml_context with one ggml_tensor descriptor per tensor in
//      the file (shape, dtype, name are set; data pointer is null because
//      no_alloc = true).
//   c) Records each tensor's byte offset in the file, which we use in load().
// ─────────────────────────────────────────────────────────────────────────────

llama_model_loader::llama_model_loader(const std::string & path) {
    struct ggml_context * raw_ctx = nullptr;

    struct gguf_init_params params = {
        /*.no_alloc =*/ true,    // tensor metadata only — data stays in the file
        /*.ctx      =*/ &raw_ctx,
    };

    meta_ptr.reset(gguf_init_from_file(path.c_str(), params));
    metadata = meta_ptr.get();

    if (!metadata || !raw_ctx) {
        throw std::runtime_error("failed to open model file: " + path);
    }

    meta_ctx = raw_ctx;

    // Open the file for raw data reads during load().
    file.open(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("failed to open file for reading: " + path);
    }

    // Allocate the work ggml_context now, sized for the number of tensors
    // in the file (an upper bound on how many we might register).
    const int n_file_tensors = gguf_get_n_tensors(metadata);
    ggml_init_params wp = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (size_t)n_file_tensors,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    work_ctx.reset(ggml_init(wp));
    if (!work_ctx) {
        throw std::runtime_error("failed to create ggml context");
    }

    LLAMA_LOG_INFO("%s: model file '%s' — %d tensors, %d metadata keys\n",
                   __func__, path.c_str(), n_file_tensors, gguf_get_n_kv(metadata));
}

// ─────────────────────────────────────────────────────────────────────────────
// Phase 2: metadata access
//
// GGUF key-value pairs store hyperparameters, tokenizer config, etc.
// Each key is a plain string; values are typed (u32, f32, string, array, …).
// ─────────────────────────────────────────────────────────────────────────────

static int require_key(const struct gguf_context * meta, const char * key) {
    int idx = gguf_find_key(meta, key);
    if (idx < 0) {
        throw std::runtime_error(std::string("required GGUF key not found: ") + key);
    }
    return idx;
}

uint32_t llama_model_loader::read_u32(const char * key) const {
    return gguf_get_val_u32(metadata, require_key(metadata, key));
}

float llama_model_loader::read_f32(const char * key) const {
    return gguf_get_val_f32(metadata, require_key(metadata, key));
}

std::string llama_model_loader::read_string(const char * key) const {
    return gguf_get_val_str(metadata, require_key(metadata, key));
}

bool llama_model_loader::try_read_u32(const char * key, uint32_t & out) const {
    int idx = gguf_find_key(metadata, key);
    if (idx < 0) return false;
    out = gguf_get_val_u32(metadata, idx);
    return true;
}

bool llama_model_loader::try_read_f32(const char * key, float & out) const {
    int idx = gguf_find_key(metadata, key);
    if (idx < 0) return false;
    out = gguf_get_val_f32(metadata, idx);
    return true;
}

// ─────────────────────────────────────────────────────────────────────────────
// Phase 3: register tensors
//
// register_tensor() declares intent to load a named tensor.
//
// It verifies the shape declared in code matches the shape in the GGUF file —
// catching mismatches early (before any data is read), at model-load time.
//
// The returned ggml_tensor* descriptor lives in work_ctx. Its data pointer
// is null until load() allocates a backend buffer in phase 4.
// ─────────────────────────────────────────────────────────────────────────────

struct ggml_tensor * llama_model_loader::register_tensor(
        const std::string & name,
        std::initializer_list<int64_t> shape) {

    // Look up the tensor descriptor that gguf_init_from_file created.
    struct ggml_tensor * src = ggml_get_tensor(meta_ctx, name.c_str());
    if (!src) {
        throw std::runtime_error("tensor not found in model file: " + name);
    }

    // Verify that the code-declared shape matches the file.
    const std::vector<int64_t> expected(shape);
    for (int i = 0; i < (int)expected.size(); ++i) {
        if (src->ne[i] != expected[i]) {
            throw std::runtime_error(
                "shape mismatch for '" + name + "': "
                "expected " + llama_format_tensor_shape(expected) + ", "
                "got "      + llama_format_tensor_shape(src));
        }
    }

    // Copy the tensor descriptor into work_ctx (which owns the registered set).
    struct ggml_tensor * dst = ggml_dup_tensor(work_ctx.get(), src);
    ggml_set_name(dst, name.c_str());
    return dst;
}

// ─────────────────────────────────────────────────────────────────────────────
// Phase 4: load weights
//
// Two sub-steps:
//   a) Allocate: one contiguous backend buffer for all registered tensors.
//      ggml_backend_alloc_ctx_tensors_from_buft() measures total size, allocates
//      the buffer, and sets each tensor's data pointer into it.
//   b) Read: for each registered tensor, seek to its byte offset in the GGUF
//      file and read its raw weight bytes into the allocated buffer.
//      ggml_backend_tensor_set() handles the CPU→GPU copy when buft is GPU.
// ─────────────────────────────────────────────────────────────────────────────

llama_model_loader::loaded_weights llama_model_loader::load(ggml_backend_buffer_type_t buft) {
    ggml_context * ctx = work_ctx.get();

    // ── sub-step a: allocate one buffer for all tensors ──────────────────────
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buf) {
        throw std::runtime_error("failed to allocate weight buffer");
    }
    // Mark as weights so the backend scheduler places compute on the same device.
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // ── sub-step b: read tensor data from file ───────────────────────────────
    // Each tensor's byte offset in the file is:
    //   data_section_start + tensor_data_offset
    const size_t data_start = gguf_get_data_offset(metadata);

    std::vector<uint8_t> read_buf;

    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        const int tidx = gguf_find_tensor(metadata, ggml_get_name(t));
        if (tidx < 0) {
            // Should not happen: we verified existence in register_tensor().
            throw std::runtime_error(
                std::string("tensor missing from file during load: ") + ggml_get_name(t));
        }

        const size_t offset  = data_start + gguf_get_tensor_offset(metadata, tidx);
        const size_t n_bytes = ggml_nbytes(t);

        read_buf.resize(n_bytes);
        file.seekg(static_cast<std::streamoff>(offset));
        file.read(reinterpret_cast<char *>(read_buf.data()), n_bytes);

        // ggml_backend_tensor_set copies data to the backend.
        // For GPU backends this triggers a host→device (CPU→VRAM) DMA transfer.
        ggml_backend_tensor_set(t, read_buf.data(), 0, n_bytes);
    }

    LLAMA_LOG_INFO("%s: loaded %zu bytes of weights onto %s\n",
                   __func__, ggml_backend_buffer_get_size(buf),
                   ggml_backend_buft_name(buft));

    loaded_weights result;
    result.ctx = std::move(work_ctx);                  // transfer ownership to model
    result.buf = ggml_backend_buffer_ptr(buf);
    return result;
}
