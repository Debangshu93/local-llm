#include "llama.h"
#include "llama-model.h"
#include "llama-context.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

static llama_batch make_batch(llama_token * tokens, int32_t n) {
    return { n, tokens, nullptr, nullptr, nullptr, nullptr };
}

static std::string generate(llama_context & ctx, const llama_vocab & vocab,
                             const std::vector<llama_token> & prompt_tokens,
                             int max_new_tokens) {
    llama_batch batch = make_batch(
        const_cast<llama_token *>(prompt_tokens.data()),
        (int32_t) prompt_tokens.size());

    if (ctx.decode(batch) != 0) {
        return "";
    }

    std::string output;

    for (int i = 0; i < max_new_tokens; ++i) {
        const float * logits = ctx.get_logits();
        llama_token next     = 0;
        float        best    = logits[0];

        for (uint32_t id = 1; id < vocab.n_tokens(); ++id) {
            if (logits[id] > best) {
                best = logits[id];
                next = (llama_token) id;
            }
        }

        if (next == vocab.token_eos()) break;

        char piece[256];
        int  nc = vocab.token_to_piece(next, piece, sizeof(piece), 0, true);
        if (nc > 0) {
            output.append(piece, nc);
            fwrite(piece, 1, nc, stdout);
            fflush(stdout);
        }

        llama_batch next_batch = make_batch(&next, 1);
        if (ctx.decode(next_batch) != 0) break;
    }

    printf("\n");
    return output;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    llama_model_params model_params = {};
    model_params.devices      = nullptr;
    model_params.n_gpu_layers = -1;

    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) {
        fprintf(stderr, "error: failed to load model '%s'\n", argv[1]);
        llama_backend_free();
        return 1;
    }

    llama_context_params ctx_params = {};
    ctx_params.n_ctx           = 2048;
    ctx_params.n_batch         = 512;
    ctx_params.n_ubatch        = 512;
    ctx_params.n_seq_max       = 1;
    ctx_params.n_threads       = 8;
    ctx_params.n_threads_batch = 8;
    ctx_params.offload_kqv     = true;

    llama_context ctx(*model, ctx_params);

    const llama_vocab & vocab = model->vocab;

    printf("Model loaded. Type a prompt, or /exit to quit.\n");

    while (true) {
        printf("\n> ");
        fflush(stdout);

        std::string prompt;
        if (!std::getline(std::cin, prompt)) break;
        if (prompt == "/exit") break;
        if (prompt.empty()) continue;

        std::vector<llama_token> tokens(prompt.size() + 32);
        int n = vocab.tokenize(prompt.c_str(), (int32_t) prompt.size(),
                               tokens.data(), (int32_t) tokens.size(),
                               /*add_special=*/true, /*parse_special=*/true);
        if (n <= 0) {
            fprintf(stderr, "error: tokenization failed\n");
            continue;
        }
        tokens.resize(n);

        generate(ctx, vocab, tokens, 128);
    }

    printf("\nExiting...\n");

    delete model;
    llama_backend_free();
    return 0;
}
