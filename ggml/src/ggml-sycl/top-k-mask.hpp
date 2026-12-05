#ifndef GGML_SYCL_TOP_K_MASK_HPP
#define GGML_SYCL_TOP_K_MASK_HPP

#include "common.hpp"

void ggml_sycl_op_top_k_mask(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

#endif // GGML_SYCL_TOP_K_MASK_HPP
