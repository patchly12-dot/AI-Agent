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
- **Tiny text model (`src/transformer.rs`):**
  - A one-block, one-head causal Transformer with a UTF-8 byte tokenizer, next-byte corpus training, greedy or temperature sampling, JSON config, and versioned binary checkpoints.
  - Saves and loads this Nova architecture as `config.json`, a byte-level BPE `tokenizer.json`, and an F32 `model.safetensors` package.
  - Dense forward projections dispatch through the existing C++ FFI. Attention and training backprop are currently implemented in Rust; this prototype does not yet use Metal for the whole Transformer.
  - This is a small proof-of-flow model, not a pretrained or production chat model. The SafeTensors loader accepts only Nova's tensor names/shapes and F32 weights; it does not import arbitrary Hugging Face architectures/checkpoints or quantized weights. Output quality depends on model capacity, corpus quality, and training.

## Train and generate text

The built-in tokenizer maps each UTF-8 byte to one of 256 tokens. Provide a plain UTF-8 corpus, preferably with representative conversation turns such as `User: ...\nAssistant: ...`. Larger and more varied corpora require more training steps and time.

```rust
use nova_neural_core::{ComputeBackend, TransformerConfig, TransformerModel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let corpus = std::fs::read_to_string("examples/tiny_corpus.txt")?;
    let config = TransformerConfig {
        d_model: 8,
        max_sequence_len: 32,
        learning_rate: 0.02,
        seed: 7,
    };
    let mut model = TransformerModel::new(config.clone())?;
    let losses = model.train_corpus(&corpus, 250, ComputeBackend::Auto)?;
    model.save_pretrained("checkpoints/my-model")?;

    let loaded = TransformerModel::load_pretrained("checkpoints/my-model")?;
    let response = loaded.generate(
        "User: Hello!\nAssistant:",
        120,
        0.8,
        42,
        ComputeBackend::Auto,
    )?;
    println!("loss: {} | response: {response}", losses[losses.len() - 1]);
    Ok(())
}
```

## Verify

```bash
cargo test
```
# AI-Agent
