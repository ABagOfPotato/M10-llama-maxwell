#include "common.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

// Fuse ADD -> RMS_NORM -> MUL into one launch (residual add folded into rms_norm's prologue).
// Returns false without launching anything when the addends do not qualify.
bool ggml_cuda_op_rms_norm_fused_pre_add(ggml_backend_cuda_context & ctx,
                                         ggml_tensor *               add_tensor,
                                         ggml_tensor *               dst,
                                         ggml_tensor *               mul_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// DSV4_HC_POST (identity comb, optionally with the fused [SCALE ->] SIGMOID -> SCALE gate) -> RMS_NORM -> MUL in one
// launch; hc_post's output is still written. Returns false without launching when the operands do not qualify.
bool ggml_cuda_op_hc_post_rms_norm_mul(ggml_backend_cuda_context & ctx,
                                       ggml_tensor *               hc_post,
                                       const ggml_tensor *         gate_scale_in,
                                       const ggml_tensor *         gate_scale_out,
                                       ggml_tensor *               rms,
                                       ggml_tensor *               mul_tensor);
