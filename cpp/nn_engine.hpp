#ifndef NOVA_NN_ENGINE_HPP
#define NOVA_NN_ENGINE_HPP

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum NnStatus : int32_t {
    NN_OK = 0,
    NN_ERR_NULL_PTR = -1,
    NN_ERR_INVALID_DIM = -2,
    NN_ERR_BACKEND_UNAVAILABLE = -3,
    NN_ERR_INTERNAL = -4,
} NnStatus;

typedef enum NnBackend : int32_t {
    NN_BACKEND_AUTO = 0,
    NN_BACKEND_CPU_ACCELERATE = 1,
    NN_BACKEND_APPLE_GPU = 2,
} NnBackend;

typedef enum NnActivation : int32_t {
    NN_ACT_NONE = 0,
    NN_ACT_RELU = 1,
    NN_ACT_SIGMOID = 2,
    NN_ACT_TANH = 3,
    NN_ACT_GELU = 4,
    NN_ACT_SILU = 5,
} NnActivation;

typedef struct NnLayerDesc {
    const float* weights;     /* Row-major [out_dim, in_dim] */
    const float* bias;        /* Optional [out_dim] (nullable) */
    size_t in_dim;
    size_t out_dim;
    int32_t activation;       /* NnActivation */
} NnLayerDesc;

typedef struct NnHardwareCaps {
    uint8_t has_accelerate;
    uint8_t has_apple_gpu;
    uint32_t hardware_threads;
    size_t page_size;
    char gpu_name[128];
} NnHardwareCaps;

/* Query Apple CPU/AMX & GPU capabilities. */
int32_t nn_hardware_caps(NnHardwareCaps* out_caps);

/* Page-aligned allocator for zero-copy sharing across Rust, C++ AMX, and Metal GPU. */
void* nn_alloc_aligned(size_t byte_len);
void nn_free_aligned(void* ptr);

/* Linear layer forward: Y[batch, out_dim] = act(X[batch, in_dim] * W[out_dim, in_dim]^T + bias) */
int32_t nn_linear_forward_f32(
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    size_t batch,
    size_t in_dim,
    size_t out_dim,
    int32_t activation,
    int32_t backend
);

int32_t nn_activation_backward_f32(
    const float* pre_act,
    const float* dy,
    float* dz,
    size_t len,
    int32_t activation
);
/* In-place activation directly on Rust-owned contiguous buffer (zero-copy). */
int32_t nn_activation_inplace_f32(
    float* data,
    size_t len,
    int32_t activation
);

/* Numerically stable row-wise softmax on contiguous [rows, cols]. */
int32_t nn_softmax_rows_f32(
    const float* input,
    float* output,
    size_t rows,
    size_t cols
);

/* Execute an entire multi-layer MLP batch pass in one FFI call. */
int32_t nn_mlp_forward_f32(
    const float* input,
    float* output,
    size_t batch,
    const NnLayerDesc* layers,
    size_t num_layers,
    int32_t backend
);

/* Linear layer backward pass: computes dx (nullable), dw (nullable), db (nullable) from dy. */
int32_t nn_linear_backward_f32(
    const float* x,
    const float* w,
    const float* dy,
    float* dx,
    float* dw,
    float* db,
    size_t batch,
    size_t in_dim,
    size_t out_dim
);

/* In-place SGD update: param[i] -= lr * grad[i]. */
int32_t nn_sgd_update_f32(
    float* param,
    const float* grad,
    size_t len,
    float lr
);

#ifdef __cplusplus
}
#endif

#endif /* NOVA_NN_ENGINE_HPP */
