// llama.cpp — backend initialization and model loading
//
// Three functions live here because they don't belong to any single object:
//
//   llama_backend_init()           — load GPU/CPU backends once at program start
//   llama_backend_free()           — release quantization tables at program exit
//   llama_model_load_from_file()   — parse a GGUF file and return a ready model
//
// Model loading pipeline (three phases matching the three GGUF file sections):
//
//   llama_model_load_from_file(path, params)
//     → llama_model_loader(path)   — parse header, index tensor byte offsets
//     → model->load_hparams(ml)    — read n_embd, n_layer, … from key-value section
//     → model->load_vocab(ml)      — read token strings and special IDs
//     → model->load_tensors(ml)    — allocate backend buffers, copy weight bytes

#include "llama.h"

#include "llama-model-loader.h"
#include "llama-model.h"
#include "llama-impl.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <stdexcept>

// ─────────────────────────────────────────────────────────────────────────────
// Backend lifecycle
//
// Call llama_backend_init() once before any model is loaded. It loads all
// available hardware backends (CPU, SYCL, CUDA, Metal, …) into the ggml
// backend registry.
//
// Call llama_backend_free() at program exit to release quantization tables.
// ─────────────────────────────────────────────────────────────────────────────

void llama_backend_init() {
    ggml_time_init();
    // Initialize f16 lookup tables used by quantized ops.
    {
        struct ggml_init_params params = { 0, nullptr, false };
        struct ggml_context * ctx = ggml_init(params);
        ggml_free(ctx);
    }

    if (!ggml_backend_reg_count()) {
        ggml_backend_load_all();
    }
}

void llama_backend_free() {
    ggml_quantize_free();
}

// ─────────────────────────────────────────────────────────────────────────────
// llama_model_load_from_file — load a model from a GGUF file
//
// Returns a heap-allocated llama_model_tiny on success, nullptr on failure.
// Caller owns the pointer; use `delete model` when done.
//
// params.n_gpu_layers < 0 offloads all layers to GPU.
// params.n_gpu_layers = 0 runs entirely on CPU.
// ─────────────────────────────────────────────────────────────────────────────

llama_model * llama_model_load_from_file(
        const char         * path,
        llama_model_params   params) {
    if (!path || !path[0]) {
        LLAMA_LOG_ERROR("%s: path is empty\n", __func__);
        return nullptr;
    }

    try {
        llama_model_loader ml(path);

        std::unique_ptr<llama_model> model(llama_model_create(ml, params));

        model->load_hparams(ml);
        model->load_vocab(ml);

        if (!model->load_tensors(ml)) {
            return nullptr;
        }

        LLAMA_LOG_INFO("%s: loaded '%s'\n", __func__, path);
        return model.release();

    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, err.what());
        return nullptr;
    }
}
