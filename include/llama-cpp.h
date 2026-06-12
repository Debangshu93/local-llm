#pragma once

#ifndef __cplusplus
#error "This header is for C++ only"
#endif

#include <memory>

#include "llama.h"

struct llama_model;
struct llama_context;

struct llama_model_deleter   { void operator()(llama_model   * p) { delete p; } };
struct llama_context_deleter { void operator()(llama_context * p) { delete p; } };

typedef std::unique_ptr<llama_model,   llama_model_deleter>   llama_model_ptr;
typedef std::unique_ptr<llama_context, llama_context_deleter> llama_context_ptr;
