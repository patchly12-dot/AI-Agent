#include "nn_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#include <unistd.h>
extern "C" int32_t nova_apple_gpu_query(uint8_t* out_available, char* out_name, size_t name_cap);
extern "C" int32_t nova_apple_gpu_linear_forward(
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    size_t batch,
    size_t in_dim,
    size_t out_dim,
    int32_t activation
);
#endif

namespace {

constexpr size_t kGpuDispatchThresholdMac = 262144; // batch * out_dim * in_dim

bool mul_overflows(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return true;
    }
    *out = a * b;
    return false;
}

size_t host_page_size() {
#ifdef __APPLE__
    long ps = sysconf(_SC_PAGESIZE);
    return ps > 0 ? static_cast<size_t>(ps) : 16384;
#else
    return 4096;
#endif
}
inline float activate_derivative_scalar(float z, float grad_y, int32_t activation) {
    switch (activation) {
        case NN_ACT_RELU:
            return z > 0.0f ? grad_y : 0.0f;
        case NN_ACT_SIGMOID: {
            float s = 1.0f / (1.0f + std::exp(-z));
            return grad_y * s * (1.0f - s);
        }
        case NN_ACT_TANH: {
            float t = std::tanh(z);
            return grad_y * (1.0f - t * t);
        }
        case NN_ACT_GELU: {
            constexpr float kSqrt2OverPi = 0.7978845608f;
            constexpr float kCoeff = 0.044715f;
            float z2 = z * z;
            float inner = kSqrt2OverPi * (z + kCoeff * z * z2);
            float th = std::tanh(inner);
            float sech2 = 1.0f - th * th;
            float d_inner = kSqrt2OverPi * (1.0f + 3.0f * kCoeff * z2);
            return grad_y * (0.5f * (1.0f + th) + 0.5f * z * sech2 * d_inner);
        }
        case NN_ACT_SILU: {
            float s = 1.0f / (1.0f + std::exp(-z));
            return grad_y * s * (1.0f + z * (1.0f - s));
        }
        case NN_ACT_NONE:
        default:
            return grad_y;
    }
}

inline float activate_scalar(float v, int32_t activation) {
    switch (activation) {
        case NN_ACT_RELU:
            return v > 0.0f ? v : 0.0f;
        case NN_ACT_SIGMOID:
            return 1.0f / (1.0f + std::exp(-v));
        case NN_ACT_TANH:
            return std::tanh(v);
        case NN_ACT_GELU: {
            constexpr float kSqrt2OverPi = 0.7978845608f;
            float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
            return 0.5f * v * (1.0f + std::tanh(inner));
        }
        case NN_ACT_SILU:
            return v / (1.0f + std::exp(-v));
        case NN_ACT_NONE:
        default:
            return v;
    }
}

template <typename Fn>
void parallel_for_range(size_t count, size_t min_work_per_thread, Fn&& fn) {
    if (count == 0) {
        return;
    }
    unsigned int hw = std::thread::hardware_concurrency();
    size_t max_threads = hw > 0 ? static_cast<size_t>(hw) : 1;
    size_t desired = std::min(max_threads, std::max<size_t>(1, count / std::max<size_t>(1, min_work_per_thread)));
    if (desired <= 1 || count <= 1) {
        fn(0, count);
        return;
    }

    std::vector<std::thread> workers;
    workers.reserve(desired - 1);
    size_t chunk = (count + desired - 1) / desired;
    for (size_t t = 1; t < desired; ++t) {
        size_t begin = t * chunk;
        if (begin >= count) {
            break;
        }
        size_t end = std::min(count, begin + chunk);
        workers.emplace_back([&, begin, end]() { fn(begin, end); });
    }
    fn(0, std::min(count, chunk));
    for (auto& w : workers) {
        w.join();
    }
}

void apply_bias_and_activation(
    float* y,
    const float* bias,
    size_t batch,
    size_t out_dim,
    int32_t activation
) {
    if (!bias && activation == NN_ACT_NONE) {
        return;
    }
#ifdef __APPLE__
    if (bias && activation == NN_ACT_NONE) {
        for (size_t r = 0; r < batch; ++r) {
            float* row = y + r * out_dim;
            vDSP_vadd(row, 1, bias, 1, row, 1, static_cast<vDSP_Length>(out_dim));
        }
        return;
    }
    if (!bias && activation == NN_ACT_RELU) {
        float zero = 0.0f;
        vDSP_vthres(y, 1, &zero, y, 1, static_cast<vDSP_Length>(batch * out_dim));
        return;
    }
#endif
    parallel_for_range(batch, 16, [&](size_t begin, size_t end) {
        for (size_t r = begin; r < end; ++r) {
            float* row = y + r * out_dim;
            for (size_t c = 0; c < out_dim; ++c) {
                float val = row[c] + (bias ? bias[c] : 0.0f);
                row[c] = activate_scalar(val, activation);
            }
        }
    });
}

int32_t cpu_linear_forward(
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    size_t batch,
    size_t in_dim,
    size_t out_dim,
    int32_t activation
) {
#ifdef __APPLE__
    if (batch <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        in_dim <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        out_dim <= static_cast<size_t>(std::numeric_limits<int>::max())) {
        cblas_sgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasTrans,
            static_cast<int>(batch),
            static_cast<int>(out_dim),
            static_cast<int>(in_dim),
            1.0f,
            x,
            static_cast<int>(in_dim),
            w,
            static_cast<int>(in_dim),
            0.0f,
            y,
            static_cast<int>(out_dim)
        );
        apply_bias_and_activation(y, bias, batch, out_dim, activation);
        return NN_OK;
    }
#endif
    parallel_for_range(batch, 4, [&](size_t begin, size_t end) {
        for (size_t r = begin; r < end; ++r) {
            const float* x_row = x + r * in_dim;
            float* y_row = y + r * out_dim;
            for (size_t c = 0; c < out_dim; ++c) {
                const float* w_row = w + c * in_dim;
                float acc = bias ? bias[c] : 0.0f;
                for (size_t k = 0; k < in_dim; ++k) {
                    acc += x_row[k] * w_row[k];
                }
                y_row[c] = activate_scalar(acc, activation);
            }
        }
    });
    return NN_OK;
}

bool is_valid_activation(int32_t act) {
    return act >= NN_ACT_NONE && act <= NN_ACT_SILU;
}

} // namespace

extern "C" int32_t nn_hardware_caps(NnHardwareCaps* out_caps) {
    if (!out_caps) {
        return NN_ERR_NULL_PTR;
    }
    std::memset(out_caps, 0, sizeof(NnHardwareCaps));
    unsigned int hw = std::thread::hardware_concurrency();
    out_caps->hardware_threads = hw > 0 ? hw : 1;
    out_caps->page_size = host_page_size();
#ifdef __APPLE__
    out_caps->has_accelerate = 1;
    nova_apple_gpu_query(&out_caps->has_apple_gpu, out_caps->gpu_name, sizeof(out_caps->gpu_name));
#else
    out_caps->has_accelerate = 0;
    out_caps->has_apple_gpu = 0;
#endif
    return NN_OK;
}

extern "C" void* nn_alloc_aligned(size_t byte_len) {
    if (byte_len == 0) {
        return nullptr;
    }
    size_t ps = host_page_size();
    size_t rem = byte_len % ps;
    size_t rounded = byte_len;
    if (rem != 0) {
        size_t add = ps - rem;
        if (byte_len > std::numeric_limits<size_t>::max() - add) {
            return nullptr;
        }
        rounded = byte_len + add;
    }
    void* ptr = nullptr;
    if (posix_memalign(&ptr, ps, rounded) != 0) {
        return nullptr;
    }
    std::memset(ptr, 0, rounded);
    return ptr;
}

extern "C" void nn_free_aligned(void* ptr) {
    std::free(ptr);
}

extern "C" int32_t nn_linear_forward_f32(
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    size_t batch,
    size_t in_dim,
    size_t out_dim,
    int32_t activation,
    int32_t backend
) {
    if (!x || !w || !y) {
        return NN_ERR_NULL_PTR;
    }
    if (batch == 0 || in_dim == 0 || out_dim == 0 || !is_valid_activation(activation)) {
        return NN_ERR_INVALID_DIM;
    }

    size_t bo = 0;
    size_t mac_ops = 0;
    if (mul_overflows(batch, out_dim, &bo) || mul_overflows(bo, in_dim, &mac_ops)) {
        return NN_ERR_INVALID_DIM;
    }

#ifdef __APPLE__
    if (backend == NN_BACKEND_APPLE_GPU) {
        return nova_apple_gpu_linear_forward(x, w, bias, y, batch, in_dim, out_dim, activation);
    }
    if (backend == NN_BACKEND_AUTO && mac_ops >= kGpuDispatchThresholdMac) {
        int32_t gpu_rc = nova_apple_gpu_linear_forward(x, w, bias, y, batch, in_dim, out_dim, activation);
        if (gpu_rc == NN_OK) {
            return NN_OK;
        }
    }
#else
    if (backend == NN_BACKEND_APPLE_GPU) {
        return NN_ERR_BACKEND_UNAVAILABLE;
    }
#endif

    return cpu_linear_forward(x, w, bias, y, batch, in_dim, out_dim, activation);
}

extern "C" int32_t nn_activation_inplace_f32(
    float* data,
    size_t len,
    int32_t activation
) {
    if (!data) {
        return NN_ERR_NULL_PTR;
    }
    if (len == 0 || !is_valid_activation(activation)) {
        return NN_ERR_INVALID_DIM;
    }
    if (activation == NN_ACT_NONE) {
        return NN_OK;
    }
#ifdef __APPLE__
    if (activation == NN_ACT_RELU) {
        float zero = 0.0f;
        vDSP_vthres(data, 1, &zero, data, 1, static_cast<vDSP_Length>(len));
        return NN_OK;
    }
#endif
    parallel_for_range(len, 4096, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            data[i] = activate_scalar(data[i], activation);
        }
    });
    return NN_OK;
}

extern "C" int32_t nn_softmax_rows_f32(
    const float* input,
    float* output,
    size_t rows,
    size_t cols
) {
    if (!input || !output) {
        return NN_ERR_NULL_PTR;
    }
    if (rows == 0 || cols == 0) {
        return NN_ERR_INVALID_DIM;
    }
    parallel_for_range(rows, 8, [&](size_t begin, size_t end) {
        for (size_t r = begin; r < end; ++r) {
            const float* in_row = input + r * cols;
            float* out_row = output + r * cols;
            float max_val = in_row[0];
            for (size_t c = 1; c < cols; ++c) {
                if (in_row[c] > max_val) {
                    max_val = in_row[c];
                }
            }
            float sum = 0.0f;
            for (size_t c = 0; c < cols; ++c) {
                float e = std::exp(in_row[c] - max_val);
                out_row[c] = e;
                sum += e;
            }
            float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
            for (size_t c = 0; c < cols; ++c) {
                out_row[c] *= inv;
            }
        }
    });
    return NN_OK;
}

extern "C" int32_t nn_mlp_forward_f32(
    const float* input,
    float* output,
    size_t batch,
    const NnLayerDesc* layers,
    size_t num_layers,
    int32_t backend
) {
    if (!input || !output || !layers) {
        return NN_ERR_NULL_PTR;
    }
    if (batch == 0 || num_layers == 0) {
        return NN_ERR_INVALID_DIM;
    }

    size_t max_hidden_elems = 0;
    for (size_t i = 0; i < num_layers; ++i) {
        if (!layers[i].weights || layers[i].in_dim == 0 || layers[i].out_dim == 0 ||
            !is_valid_activation(layers[i].activation)) {
            return layers[i].weights ? NN_ERR_INVALID_DIM : NN_ERR_NULL_PTR;
        }
        if (i + 1 < num_layers && layers[i].out_dim != layers[i + 1].in_dim) {
            return NN_ERR_INVALID_DIM;
        }
        if (i + 1 < num_layers) {
            size_t elems = 0;
            if (mul_overflows(batch, layers[i].out_dim, &elems)) {
                return NN_ERR_INVALID_DIM;
            }
            max_hidden_elems = std::max(max_hidden_elems, elems);
        }
    }

    if (num_layers == 1) {
        return nn_linear_forward_f32(
            input,
            layers[0].weights,
            layers[0].bias,
            output,
            batch,
            layers[0].in_dim,
            layers[0].out_dim,
            layers[0].activation,
            backend
        );
    }

    std::vector<float> buf_a(max_hidden_elems);
    std::vector<float> buf_b;
    if (num_layers > 2) {
        buf_b.resize(max_hidden_elems);
    }

    const float* cur_in = input;
    for (size_t i = 0; i < num_layers; ++i) {
        const bool is_last = (i + 1 == num_layers);
        float* cur_out = is_last ? output : ((i % 2 == 0) ? buf_a.data() : buf_b.data());
        int32_t rc = nn_linear_forward_f32(
            cur_in,
            layers[i].weights,
            layers[i].bias,
            cur_out,
            batch,
            layers[i].in_dim,
            layers[i].out_dim,
            layers[i].activation,
            backend
        );
        if (rc != NN_OK) {
            return rc;
        }
        cur_in = cur_out;
    }

    return NN_OK;
}

extern "C" int32_t nn_linear_backward_f32(
    const float* x,
    const float* w,
    const float* dy,
    float* dx,
    float* dw,
    float* db,
    size_t batch,
    size_t in_dim,
    size_t out_dim
) {
    if (!x || !w || !dy) {
        return NN_ERR_NULL_PTR;
    }
    if (batch == 0 || in_dim == 0 || out_dim == 0) {
        return NN_ERR_INVALID_DIM;
    }

#ifdef __APPLE__
    const bool can_blas =
        batch <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        in_dim <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        out_dim <= static_cast<size_t>(std::numeric_limits<int>::max());
#endif

    // dX[batch, in_dim] = dY[batch, out_dim] * W[out_dim, in_dim]
    if (dx) {
#ifdef __APPLE__
        if (can_blas) {
            cblas_sgemm(
                CblasRowMajor,
                CblasNoTrans,
                CblasNoTrans,
                static_cast<int>(batch),
                static_cast<int>(in_dim),
                static_cast<int>(out_dim),
                1.0f,
                dy,
                static_cast<int>(out_dim),
                w,
                static_cast<int>(in_dim),
                0.0f,
                dx,
                static_cast<int>(in_dim)
            );
        } else
#endif
        {
            parallel_for_range(batch, 4, [&](size_t begin, size_t end) {
                for (size_t r = begin; r < end; ++r) {
                    const float* dy_row = dy + r * out_dim;
                    float* dx_row = dx + r * in_dim;
                    std::fill(dx_row, dx_row + in_dim, 0.0f);
                    for (size_t o = 0; o < out_dim; ++o) {
                        float g = dy_row[o];
                        const float* w_row = w + o * in_dim;
                        for (size_t i = 0; i < in_dim; ++i) {
                            dx_row[i] += g * w_row[i];
                        }
                    }
                }
            });
        }
    }

    // dW[out_dim, in_dim] = dY^T[out_dim, batch] * X[batch, in_dim]
    if (dw) {
#ifdef __APPLE__
        if (can_blas) {
            cblas_sgemm(
                CblasRowMajor,
                CblasTrans,
                CblasNoTrans,
                static_cast<int>(out_dim),
                static_cast<int>(in_dim),
                static_cast<int>(batch),
                1.0f,
                dy,
                static_cast<int>(out_dim),
                x,
                static_cast<int>(in_dim),
                0.0f,
                dw,
                static_cast<int>(in_dim)
            );
        } else
#endif
        {
            parallel_for_range(out_dim, 4, [&](size_t begin, size_t end) {
                for (size_t o = begin; o < end; ++o) {
                    float* dw_row = dw + o * in_dim;
                    std::fill(dw_row, dw_row + in_dim, 0.0f);
                    for (size_t r = 0; r < batch; ++r) {
                        float g = dy[r * out_dim + o];
                        const float* x_row = x + r * in_dim;
                        for (size_t i = 0; i < in_dim; ++i) {
                            dw_row[i] += g * x_row[i];
                        }
                    }
                }
            });
        }
    }

    // db[out_dim] = sum_r dY[r, out_dim]
    if (db) {
        std::fill(db, db + out_dim, 0.0f);
        for (size_t r = 0; r < batch; ++r) {
            const float* dy_row = dy + r * out_dim;
#ifdef __APPLE__
            vDSP_vadd(db, 1, dy_row, 1, db, 1, static_cast<vDSP_Length>(out_dim));
#else
            for (size_t o = 0; o < out_dim; ++o) {
                db[o] += dy_row[o];
            }
#endif
        }
    }

    return NN_OK;
}

extern "C" int32_t nn_sgd_update_f32(
    float* param,
    const float* grad,
    size_t len,
    float lr
) {
    if (!param || !grad) {
        return NN_ERR_NULL_PTR;
    }
    if (len == 0) {
        return NN_ERR_INVALID_DIM;
    }
#ifdef __APPLE__
    float neg_lr = -lr;
    vDSP_vsma(grad, 1, &neg_lr, param, 1, param, 1, static_cast<vDSP_Length>(len));
#else
    for (size_t i = 0; i < len; ++i) {
        param[i] -= lr * grad[i];
    }
#endif
    return NN_OK;
}
extern "C" int32_t nn_activation_backward_f32(
    const float* pre_act,
    const float* dy,
    float* dz,
    size_t len,
    int32_t activation
) {
    if (!pre_act || !dy || !dz) {
        return NN_ERR_NULL_PTR;
    }
    if (len == 0 || !is_valid_activation(activation)) {
        return NN_ERR_INVALID_DIM;
    }
    if (activation == NN_ACT_NONE) {
        if (dz != dy) {
            std::memcpy(dz, dy, len * sizeof(float));
        }
        return NN_OK;
    }
    parallel_for_range(len, 4096, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            dz[i] = activate_derivative_scalar(pre_act[i], dy[i], activation);
        }
    });
    return NN_OK;
}