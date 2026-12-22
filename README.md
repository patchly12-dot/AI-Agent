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

Train with a local corpus and save the resulting model package (training data and checkpoints under `checkpoints/` are excluded from Git):

```bash
cargo run --release --example train_corpus -- path/to/your-corpus.txt checkpoints/my-model 1000
```

Continue from that model instead of resetting its weights by adding `--resume`:

```bash
cargo run --release --example train_corpus -- path/to/your-corpus.txt checkpoints/my-model 1000 --resume
```

The checked-in architecture is intentionally tiny and the supplied sales examples are only a smoke-test corpus; a lower training loss does not mean the model can reliably answer unseen questions. Use a much larger, permission-cleared dataset and evaluate held-out prompts before relying on its outputs.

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

## Local RAG retrieval

`RagIndex` chunks local text, ranks matching chunks with BM25-style lexical scoring (including character bigrams for Thai), and builds a context-bounded prompt. Retrieved text is labeled as untrusted reference material; this is retrieval, not a guarantee that a small model will follow sources accurately.

```rust
use std::error::Error;
use nova_neural_core::{ComputeBackend, RagIndex, TransformerModel};

fn main() -> Result<(), Box<dyn Error>> {
    let model = TransformerModel::load_pretrained("checkpoints/my-model")?;
    let text = std::fs::read_to_string("sales-guide.txt")?;
    let mut index = RagIndex::new();
    index.add_document("sales-guide.txt", &text)?;
    let prompt = index.build_prompt("ลูกค้าบอกว่าสินค้าแพง ควรตอบอย่างไร", 3, 256)?;
    let answer = model.generate(&prompt, 120, 0.4, 7, ComputeBackend::Auto)?;
    println!("{answer}");
    Ok(())
}
```

Tool execution and MCP transport are intentionally not implemented in this crate: Nova's backend must expose tools to the model, validate arguments, and require its existing policy/approval gate before executing anything. The backend source is not part of this repository, so this change does not bypass that boundary.

## Deterministic tools and output verification

The native Rust verifier provides arithmetic and policy checks without asking the model to calculate or authorizing side effects. Campaign `net_profit` here means gross profit less ad spend; it excludes shipping, payment fees, operating costs, taxes, and refunds:

```rust
use nova_neural_core::{
    calculate_roas, generate_with_critic, BusinessRules, CampaignStatus,
};

let metrics = calculate_roas(10_000.0, 18_000.0, 50.0)?;
assert_eq!(metrics.status, CampaignStatus::Loss);
assert_eq!(metrics.net_profit, -1_000.0);

let rules = BusinessRules::default(); // default maximum discount: 15%
let report = rules.validate_discount(20.0);
assert!(!report.passed());

let checked = generate_with_critic(
    "Draft a response",
    3,
    |prompt| model.generate(prompt, 200, 0.2, 7, ComputeBackend::Auto),
    |text| rules.validate_marketing_copy(text, &[]),
)?;
println!("{}", checked.content);
```

`BusinessRules` also checks prohibited/required phrases and validates strict JSON syntax, top-level required fields, and their value types. The critic loop feeds validation errors back to the generator and stops after at most five attempts; rejected output is returned as an error, not accepted as a success. This crate does not execute generated code, connect MCP, send emails, or bypass a backend approval gate. Any external tool with side effects must still be separately authorized by Nova's backend.

## Verify

```bash
cargo test
```
# AI-Agent
