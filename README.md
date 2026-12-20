# nova-neural-core

Hybrid C++ / Rust neural network core built for Apple Silicon (`Accelerate` CPU/AMX + `Metal` GPU) with a safe Rust protective wrapper.

## Architecture

- **Inner Core (`cpp/`):**
  - `cpp/nn_engine.hpp`: Pure `extern "C"` C ABI (no C++ name mangling, no exceptions across FFI).
  - `cpp/nn_engine.cpp`: Parallel matrix kernels (`cblas_sgemm` & `vDSP` via Apple `Accelerate` on macOS, `std::thread` fallback elsewhere), batched multi-layer pass (`nn_mlp_forward_f32`), row-wise softmax, backward pass, and SGD update.
  - `cpp/apple_gpu.mm`: Apple `Metal` compute shader (`linear_forward_f32`) using `MTLResourceStorageModeShared` and `newBufferWithBytesNoCopy` when buffers are page-aligned.
- **Outer Protective Lattice (`src/`):**
  - `#![deny(unsafe_code)]` at crate level; all `unsafe` FFI calls are isolated inside `src/ffi.rs`.
  - `TensorView`, `TensorViewMut`, `Tensor2D`, and page-aligned `UnifiedTensor2D` validate shapes before crossing FFI and pass contiguous 1D slices zero-copy.
  - `LinearLayer` and `MlpNetwork` enforce dimension invariants and dispatch full batches in one FFI call.

## Verify

```bash
cd nova-neural-core
cargo test
```
# AI-Agent
