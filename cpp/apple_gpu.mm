#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "nn_engine.hpp"

#include <cstring>
#include <mutex>
#include <stdint.h>
#include <unistd.h>

namespace {

static const char* kLinearForwardShader = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct LinearParams {
    uint batch;
    uint in_dim;
    uint out_dim;
    int activation;
    int has_bias;
};

inline float apply_activation(float v, int act) {
    switch (act) {
        case 1: // RELU
            return max(v, 0.0f);
        case 2: // SIGMOID
            return 1.0f / (1.0f + exp(-v));
        case 3: // TANH
            return tanh(v);
        case 4: { // GELU (tanh approximation)
            const float c = 0.7978845608f;
            float inner = c * (v + 0.044715f * v * v * v);
            return 0.5f * v * (1.0f + tanh(inner));
        }
        case 5: // SILU
            return v / (1.0f + exp(-v));
        default:
            return v;
    }
}

kernel void linear_forward_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant LinearParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x; // out_dim
    uint row = gid.y; // batch
    if (row >= p.batch || col >= p.out_dim) {
        return;
    }

    device const float* x_row = x + row * p.in_dim;
    device const float* w_row = w + col * p.in_dim;

    float acc = 0.0f;
    uint k = 0;
    for (; k + 4 <= p.in_dim; k += 4) {
        float4 xv = float4(x_row[k], x_row[k + 1], x_row[k + 2], x_row[k + 3]);
        float4 wv = float4(w_row[k], w_row[k + 1], w_row[k + 2], w_row[k + 3]);
        acc += dot(xv, wv);
    }
    for (; k < p.in_dim; ++k) {
        acc += x_row[k] * w_row[k];
    }

    if (p.has_bias != 0) {
        acc += bias[col];
    }
    y[row * p.out_dim + col] = apply_activation(acc, p.activation);
}
)METAL";

struct LinearParamsHost {
    uint32_t batch;
    uint32_t in_dim;
    uint32_t out_dim;
    int32_t activation;
    int32_t has_bias;
};

struct MetalRuntime {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> linearPipeline = nil;
    size_t pageSize = 16384;
    bool initialized = false;
};

MetalRuntime& get_runtime() {
    static MetalRuntime rt;
    static std::once_flag once;
    std::call_once(once, []() {
        long ps = sysconf(_SC_PAGESIZE);
        rt.pageSize = ps > 0 ? static_cast<size_t>(ps) : 16384;

        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) {
                return;
            }
            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:kLinearForwardShader];
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
            if (!lib || err) {
                return;
            }
            id<MTLFunction> fn = [lib newFunctionWithName:@"linear_forward_f32"];
            if (!fn) {
                return;
            }
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso || err) {
                return;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (!q) {
                return;
            }
            rt.device = dev;
            rt.queue = q;
            rt.linearPipeline = pso;
            rt.initialized = true;
        }
    });
    return rt;
}

id<MTLBuffer> wrap_or_copy_buffer(
    id<MTLDevice> device,
    const void* ptr,
    size_t byte_len,
    size_t page_size
) {
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if ((addr % page_size) == 0 && byte_len > 0 && (byte_len % page_size) == 0) {
        id<MTLBuffer> nocopy = [device newBufferWithBytesNoCopy:const_cast<void*>(ptr)
                                                        length:byte_len
                                                       options:MTLResourceStorageModeShared
                                                   deallocator:nil];
        if (nocopy) {
            return nocopy;
        }
    }
    return [device newBufferWithBytes:ptr length:byte_len options:MTLResourceStorageModeShared];
}

id<MTLBuffer> wrap_unified_buffer(
    id<MTLDevice> device,
    const void* ptr,
    size_t byte_len,
    size_t page_size
) {
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if ((addr % page_size) == 0 && byte_len > 0) {
        size_t padded_len = byte_len;
        size_t remainder = byte_len % page_size;
        if (remainder != 0) {
            size_t padding = page_size - remainder;
            if (byte_len <= SIZE_MAX - padding) {
                padded_len += padding;
                id<MTLBuffer> nocopy = [device newBufferWithBytesNoCopy:const_cast<void*>(ptr)
                                                                 length:padded_len
                                                                options:MTLResourceStorageModeShared
                                                            deallocator:nil];
                if (nocopy) {
                    return nocopy;
                }
            }
        } else {
            id<MTLBuffer> nocopy = [device newBufferWithBytesNoCopy:const_cast<void*>(ptr)
                                                             length:byte_len
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
            if (nocopy) {
                return nocopy;
            }
        }
    }
    return [device newBufferWithBytes:ptr length:byte_len options:MTLResourceStorageModeShared];
}

id<MTLBuffer> wrap_or_alloc_output(
    id<MTLDevice> device,
    void* ptr,
    size_t byte_len,
    size_t page_size,
    bool* is_nocopy
) {
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if ((addr % page_size) == 0 && byte_len > 0 && (byte_len % page_size) == 0) {
        id<MTLBuffer> nocopy = [device newBufferWithBytesNoCopy:ptr
                                                        length:byte_len
                                                       options:MTLResourceStorageModeShared
                                                   deallocator:nil];
        if (nocopy) {
            *is_nocopy = true;
            return nocopy;
        }
    }
    *is_nocopy = false;
    return [device newBufferWithLength:byte_len options:MTLResourceStorageModeShared];
}

} // namespace

extern "C" int32_t nova_apple_gpu_query(uint8_t* out_available, char* out_name, size_t name_cap) {
    MetalRuntime& rt = get_runtime();
    if (out_available) {
        *out_available = rt.initialized ? 1 : 0;
    }
    if (out_name && name_cap > 0) {
        std::memset(out_name, 0, name_cap);
        if (rt.initialized && rt.device) {
            @autoreleasepool {
                const char* utf8 = [[rt.device name] UTF8String];
                if (utf8) {
                    std::strncpy(out_name, utf8, name_cap - 1);
                }
            }
        }
    }
    return NN_OK;
}

extern "C" int32_t nova_apple_gpu_linear_forward(
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    size_t batch,
    size_t in_dim,
    size_t out_dim,
    int32_t activation
) {
    MetalRuntime& rt = get_runtime();
    if (!rt.initialized) {
        return NN_ERR_BACKEND_UNAVAILABLE;
    }
    if (batch > UINT32_MAX || in_dim > UINT32_MAX || out_dim > UINT32_MAX) {
        return NN_ERR_INVALID_DIM;
    }

    @autoreleasepool {
        const size_t x_bytes = batch * in_dim * sizeof(float);
        const size_t w_bytes = out_dim * in_dim * sizeof(float);
        const size_t y_bytes = batch * out_dim * sizeof(float);
        const size_t b_bytes = bias ? out_dim * sizeof(float) : sizeof(float);

        id<MTLBuffer> x_buf = wrap_or_copy_buffer(rt.device, x, x_bytes, rt.pageSize);
        id<MTLBuffer> w_buf = wrap_unified_buffer(rt.device, w, w_bytes, rt.pageSize);
        float dummy_bias = 0.0f;
        id<MTLBuffer> b_buf = bias
            ? wrap_unified_buffer(rt.device, bias, b_bytes, rt.pageSize)
            : wrap_or_copy_buffer(rt.device, &dummy_bias, b_bytes, rt.pageSize);
        bool y_nocopy = false;
        id<MTLBuffer> y_buf = wrap_or_alloc_output(rt.device, y, y_bytes, rt.pageSize, &y_nocopy);

        if (!x_buf || !w_buf || !b_buf || !y_buf) {
            return NN_ERR_INTERNAL;
        }

        LinearParamsHost params{
            static_cast<uint32_t>(batch),
            static_cast<uint32_t>(in_dim),
            static_cast<uint32_t>(out_dim),
            activation,
            bias ? 1 : 0,
        };

        id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
        if (!cmd) {
            return NN_ERR_INTERNAL;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) {
            return NN_ERR_INTERNAL;
        }

        [enc setComputePipelineState:rt.linearPipeline];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:w_buf offset:0 atIndex:1];
        [enc setBuffer:b_buf offset:0 atIndex:2];
        [enc setBuffer:y_buf offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];

        MTLSize grid = MTLSizeMake(out_dim, batch, 1);
        NSUInteger maxThreads = [rt.linearPipeline maxTotalThreadsPerThreadgroup];
        NSUInteger tgW = std::min<NSUInteger>(16, std::max<NSUInteger>(1, out_dim));
        NSUInteger tgH = std::max<NSUInteger>(1, std::min<NSUInteger>(maxThreads / tgW, batch));
        MTLSize tg = MTLSizeMake(tgW, tgH, 1);

        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        if (cmd.status != MTLCommandBufferStatusCompleted) {
            return NN_ERR_INTERNAL;
        }
        if (!y_nocopy) {
            std::memcpy(y, [y_buf contents], y_bytes);
        }
    }

    return NN_OK;
}
