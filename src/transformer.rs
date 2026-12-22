use std::fs;
use std::io::{Cursor, Read, Write};
use std::path::Path;

use crate::safetensors;
use crate::{Activation, ComputeBackend, NeuralError, ffi};

const VOCAB_SIZE: usize = 256;
const CHECKPOINT_MAGIC: &[u8; 8] = b"NOVATRF1";
const MAX_D_MODEL: usize = 1024;
const MAX_SEQUENCE_LEN: usize = 2048;

/// A tokenizer that maps UTF-8 bytes directly to token IDs in `0..256`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ByteTokenizer;

impl ByteTokenizer {
    pub fn encode(&self, text: &str) -> Vec<usize> {
        text.as_bytes()
            .iter()
            .map(|byte| usize::from(*byte))
            .collect()
    }

    pub fn decode(&self, tokens: &[usize]) -> Result<String, NeuralError> {
        let bytes = tokens
            .iter()
            .map(|token| {
                u8::try_from(*token).map_err(|_| {
                    NeuralError::InvalidDimension(format!(
                        "byte tokenizer token {token} is outside 0..{VOCAB_SIZE}"
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        String::from_utf8(bytes).map_err(|_| {
            NeuralError::InvalidDimension(
                "byte tokenizer sequence does not form valid UTF-8".to_string(),
            )
        })
    }

    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<(), NeuralError> {
        fs::write(path, byte_tokenizer_json()).map_err(io_error)
    }

    pub fn load_json(path: impl AsRef<Path>) -> Result<Self, NeuralError> {
        let json = fs::read_to_string(path).map_err(io_error)?;
        if json.trim() != byte_tokenizer_json() {
            return Err(NeuralError::InvalidModelFile(
                "tokenizer.json is not the supported Nova byte-level BPE tokenizer".to_string(),
            ));
        }
        Ok(Self)
    }
}

/// Configuration for a one-block, one-head causal Transformer language model.
#[derive(Clone, Debug, PartialEq)]
pub struct TransformerConfig {
    pub d_model: usize,
    pub max_sequence_len: usize,
    pub learning_rate: f32,
    pub seed: u64,
}

impl Default for TransformerConfig {
    fn default() -> Self {
        Self {
            d_model: 32,
            max_sequence_len: 64,
            learning_rate: 0.01,
            seed: 7,
        }
    }
}

impl TransformerConfig {
    pub fn validate(&self) -> Result<(), NeuralError> {
        if self.d_model == 0 || self.max_sequence_len == 0 {
            return Err(NeuralError::InvalidDimension(
                "d_model and max_sequence_len must be greater than zero".to_string(),
            ));
        }
        if self.d_model > MAX_D_MODEL || self.max_sequence_len > MAX_SEQUENCE_LEN {
            return Err(NeuralError::InvalidDimension(format!(
                "model dimensions exceed supported limits ({MAX_D_MODEL} hidden units, {MAX_SEQUENCE_LEN} context tokens)"
            )));
        }
        self.d_model
            .checked_mul(4)
            .and_then(|ff_dim| ff_dim.checked_mul(self.d_model))
            .and_then(|_| VOCAB_SIZE.checked_mul(self.d_model))
            .and_then(|_| self.max_sequence_len.checked_mul(self.d_model))
            .and_then(|_| self.max_sequence_len.checked_mul(self.max_sequence_len))
            .ok_or_else(|| {
                NeuralError::InvalidDimension("model dimensions overflow".to_string())
            })?;
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(NeuralError::InvalidDimension(
                "learning_rate must be finite and greater than zero".to_string(),
            ));
        }
        Ok(())
    }

    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<(), NeuralError> {
        self.validate()?;
        let json = format!(
            "{{\n  \"model_type\": \"nova_tiny_transformer\",\n  \"vocab_size\": {VOCAB_SIZE},\n  \"d_model\": {},\n  \"max_sequence_len\": {},\n  \"learning_rate\": {},\n  \"seed\": {}\n}}\n",
            self.d_model, self.max_sequence_len, self.learning_rate, self.seed
        );
        fs::write(path, json).map_err(io_error)
    }

    pub fn load_json(path: impl AsRef<Path>) -> Result<Self, NeuralError> {
        let json = fs::read_to_string(path).map_err(io_error)?;
        if json_string(&json, "model_type")? != "nova_tiny_transformer"
            || json_usize(&json, "vocab_size")? != VOCAB_SIZE
        {
            return Err(NeuralError::InvalidDimension(
                "config model_type or vocab_size is unsupported".to_string(),
            ));
        }
        let config = Self {
            d_model: json_usize(&json, "d_model")?,
            max_sequence_len: json_usize(&json, "max_sequence_len")?,
            learning_rate: json_f32(&json, "learning_rate")?,
            seed: json_u64(&json, "seed")?,
        };
        config.validate()?;
        Ok(config)
    }
}

#[derive(Clone, Debug)]
struct Weights {
    token_embedding: Vec<f32>,
    position_embedding: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    attention_output: Vec<f32>,
    ff_in: Vec<f32>,
    ff_in_bias: Vec<f32>,
    ff_out: Vec<f32>,
    ff_out_bias: Vec<f32>,
    language_head: Vec<f32>,
    language_bias: Vec<f32>,
}

impl Weights {
    fn new(config: &TransformerConfig) -> Result<Self, NeuralError> {
        config.validate()?;
        let d = config.d_model;
        let ff = d.checked_mul(4).ok_or_else(|| {
            NeuralError::InvalidDimension("feed-forward dimension overflow".to_string())
        })?;
        let mut rng = Rng::new(config.seed);
        Ok(Self {
            token_embedding: rng.values(VOCAB_SIZE.checked_mul(d).ok_or_else(|| {
                NeuralError::InvalidDimension("embedding size overflow".to_string())
            })?),
            position_embedding: rng.values(config.max_sequence_len.checked_mul(d).ok_or_else(
                || NeuralError::InvalidDimension("position embedding size overflow".to_string()),
            )?),
            query: rng.values(d * d),
            key: rng.values(d * d),
            value: rng.values(d * d),
            attention_output: rng.values(d * d),
            ff_in: rng.values(ff * d),
            ff_in_bias: vec![0.0; ff],
            ff_out: rng.values(d * ff),
            ff_out_bias: vec![0.0; d],
            language_head: rng.values(VOCAB_SIZE * d),
            language_bias: vec![0.0; VOCAB_SIZE],
        })
    }

    fn parameter_count(&self) -> usize {
        self.token_embedding.len()
            + self.position_embedding.len()
            + self.query.len()
            + self.key.len()
            + self.value.len()
            + self.attention_output.len()
            + self.ff_in.len()
            + self.ff_in_bias.len()
            + self.ff_out.len()
            + self.ff_out_bias.len()
            + self.language_head.len()
            + self.language_bias.len()
    }

    fn arrays(&self) -> [&[f32]; 12] {
        [
            &self.token_embedding,
            &self.position_embedding,
            &self.query,
            &self.key,
            &self.value,
            &self.attention_output,
            &self.ff_in,
            &self.ff_in_bias,
            &self.ff_out,
            &self.ff_out_bias,
            &self.language_head,
            &self.language_bias,
        ]
    }

    fn arrays_mut(&mut self) -> [&mut [f32]; 12] {
        [
            &mut self.token_embedding,
            &mut self.position_embedding,
            &mut self.query,
            &mut self.key,
            &mut self.value,
            &mut self.attention_output,
            &mut self.ff_in,
            &mut self.ff_in_bias,
            &mut self.ff_out,
            &mut self.ff_out_bias,
            &mut self.language_head,
            &mut self.language_bias,
        ]
    }
}

struct ForwardCache {
    inputs: Vec<f32>,
    queries: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    attention: Vec<f32>,
    contexts: Vec<f32>,
    attention_hidden: Vec<f32>,
    ff_activated: Vec<f32>,
    hidden: Vec<f32>,
    logits: Vec<f32>,
}

/// A small trainable causal Transformer for proving the tokenizer-to-checkpoint flow.
pub struct TransformerModel {
    config: TransformerConfig,
    weights: Weights,
    tokenizer: ByteTokenizer,
}

impl TransformerModel {
    pub fn new(config: TransformerConfig) -> Result<Self, NeuralError> {
        let weights = Weights::new(&config)?;
        Ok(Self {
            config,
            weights,
            tokenizer: ByteTokenizer,
        })
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn tokenizer(&self) -> ByteTokenizer {
        self.tokenizer
    }

    /// Train next-byte prediction on a UTF-8 corpus; returns the loss before each update.
    pub fn train_corpus(
        &mut self,
        corpus: &str,
        steps: usize,
        backend: ComputeBackend,
    ) -> Result<Vec<f32>, NeuralError> {
        let tokens = self.tokenizer.encode(corpus);
        if tokens.len() < 2 {
            return Err(NeuralError::InvalidDimension(
                "training corpus must contain at least two bytes".to_string(),
            ));
        }
        if steps == 0 {
            return Err(NeuralError::InvalidDimension(
                "training steps must be greater than zero".to_string(),
            ));
        }

        let sequence_len = self.config.max_sequence_len.min(tokens.len() - 1);
        let max_start = tokens.len() - sequence_len - 1;
        let mut rng = Rng::new(self.config.seed ^ 0x9e37_79b9_7f4a_7c15);
        let mut losses = Vec::new();
        losses
            .try_reserve_exact(steps)
            .map_err(|_| NeuralError::AllocationFailed)?;

        for _ in 0..steps {
            let start = if max_start == 0 {
                0
            } else {
                rng.next_usize(max_start + 1)
            };
            let input = &tokens[start..start + sequence_len];
            let target = &tokens[start + 1..start + sequence_len + 1];
            losses.push(self.train_sequence(input, target, backend)?);
        }
        Ok(losses)
    }

    /// Measure mean next-byte cross entropy over every adjacent byte pair in a corpus.
    pub fn training_loss(&self, corpus: &str, backend: ComputeBackend) -> Result<f32, NeuralError> {
        let tokens = self.tokenizer.encode(corpus);
        if tokens.len() < 2 {
            return Err(NeuralError::InvalidDimension(
                "training corpus must contain at least two bytes".to_string(),
            ));
        }
        let max_sequence_len = self.config.max_sequence_len;
        let mut total_loss = 0.0f64;
        let mut total_tokens = 0usize;
        let mut start = 0;
        while start + 1 < tokens.len() {
            let input_end = (start + max_sequence_len).min(tokens.len() - 1);
            let input = &tokens[start..input_end];
            let targets = &tokens[start + 1..input_end + 1];
            let cache = self.forward(input, backend)?;
            for (position, expected) in targets.iter().enumerate() {
                let logits = &cache.logits[position * VOCAB_SIZE..(position + 1) * VOCAB_SIZE];
                let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum: f64 = logits
                    .iter()
                    .map(|value| f64::from((*value - max_logit).exp()))
                    .sum();
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(NeuralError::NumericalError);
                }
                total_loss += f64::from(max_logit) + sum.ln() - f64::from(logits[*expected]);
                total_tokens += 1;
            }
            start = input_end;
        }
        let mean = (total_loss / total_tokens as f64) as f32;
        if !mean.is_finite() {
            return Err(NeuralError::NumericalError);
        }
        Ok(mean)
    }

    /// Generate a continuation using greedy decoding when temperature is zero.
    pub fn generate(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
        seed: u64,
        backend: ComputeBackend,
    ) -> Result<String, NeuralError> {
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(NeuralError::InvalidDimension(
                "temperature must be finite and non-negative".to_string(),
            ));
        }
        let mut tokens = self.tokenizer.encode(prompt);
        tokens
            .try_reserve(max_new_tokens)
            .map_err(|_| NeuralError::AllocationFailed)?;
        let mut generated = Vec::new();
        generated
            .try_reserve_exact(max_new_tokens)
            .map_err(|_| NeuralError::AllocationFailed)?;
        if tokens.is_empty() {
            tokens.push(0);
        }
        let mut rng = Rng::new(seed);
        let mut utf8_state = Utf8State::default();

        for step in 0..max_new_tokens {
            if tokens.len() > self.config.max_sequence_len {
                let keep_from = tokens.len() - self.config.max_sequence_len;
                tokens.drain(..keep_from);
            }
            let cache = self.forward(&tokens, backend)?;
            let last = tokens.len() - 1;
            let logits = &cache.logits[last * VOCAB_SIZE..(last + 1) * VOCAB_SIZE];
            let remaining = max_new_tokens - step - 1;
            let (next, next_state) =
                sample_utf8_token(logits, temperature, &mut rng, utf8_state, remaining)?;
            utf8_state = next_state;
            tokens.push(next);
            generated.push(next);
        }
        self.tokenizer.decode(&generated)
    }

    /// Save model config and all trained parameters in a versioned binary checkpoint.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>) -> Result<(), NeuralError> {
        let mut file = fs::File::create(path).map_err(io_error)?;
        file.write_all(CHECKPOINT_MAGIC).map_err(io_error)?;
        write_u64(&mut file, self.config.d_model as u64)?;
        write_u64(&mut file, self.config.max_sequence_len as u64)?;
        write_f32(&mut file, self.config.learning_rate)?;
        write_u64(&mut file, self.config.seed)?;
        write_u64(&mut file, self.weights.parameter_count() as u64)?;
        for values in self.weights.arrays() {
            for value in values {
                write_f32(&mut file, *value)?;
            }
        }
        file.flush().map_err(io_error)
    }

    /// Save a self-contained model directory using config/tokenizer JSON and SafeTensors.
    pub fn save_pretrained(&self, directory: impl AsRef<Path>) -> Result<(), NeuralError> {
        let directory = directory.as_ref();
        fs::create_dir_all(directory).map_err(io_error)?;
        self.config.save_json(directory.join("config.json"))?;
        self.tokenizer.save_json(directory.join("tokenizer.json"))?;

        let d = self.config.d_model;
        let ff = d.checked_mul(4).ok_or_else(|| {
            NeuralError::InvalidDimension("feed-forward size overflow".to_string())
        })?;
        let arrays = self.weights.arrays();
        let tensors = [
            ("token_embedding.weight", vec![VOCAB_SIZE, d], arrays[0]),
            (
                "position_embedding.weight",
                vec![self.config.max_sequence_len, d],
                arrays[1],
            ),
            ("attention.query.weight", vec![d, d], arrays[2]),
            ("attention.key.weight", vec![d, d], arrays[3]),
            ("attention.value.weight", vec![d, d], arrays[4]),
            ("attention.output.weight", vec![d, d], arrays[5]),
            ("feed_forward.input.weight", vec![ff, d], arrays[6]),
            ("feed_forward.input.bias", vec![ff], arrays[7]),
            ("feed_forward.output.weight", vec![d, ff], arrays[8]),
            ("feed_forward.output.bias", vec![d], arrays[9]),
            ("language_head.weight", vec![VOCAB_SIZE, d], arrays[10]),
            ("language_head.bias", vec![VOCAB_SIZE], arrays[11]),
        ];
        let metadata = [
            ("format", "pt".to_string()),
            ("model_type", "nova_tiny_transformer".to_string()),
        ];
        safetensors::write(&directory.join("model.safetensors"), &metadata, &tensors)
    }

    /// Load this crate's model architecture from its config, tokenizer, and SafeTensors files.
    pub fn load_pretrained(directory: impl AsRef<Path>) -> Result<Self, NeuralError> {
        let directory = directory.as_ref();
        let config = TransformerConfig::load_json(directory.join("config.json"))?;
        let tokenizer = ByteTokenizer::load_json(directory.join("tokenizer.json"))?;
        let (mut tensors, metadata) = safetensors::read(&directory.join("model.safetensors"))?;
        if metadata.get("model_type").map(String::as_str) != Some("nova_tiny_transformer") {
            return Err(NeuralError::InvalidModelFile(
                "SafeTensors model_type is missing or unsupported".to_string(),
            ));
        }

        let d = config.d_model;
        let ff = d.checked_mul(4).ok_or_else(|| {
            NeuralError::InvalidDimension("feed-forward size overflow".to_string())
        })?;
        let specs = [
            ("token_embedding.weight", vec![VOCAB_SIZE, d]),
            (
                "position_embedding.weight",
                vec![config.max_sequence_len, d],
            ),
            ("attention.query.weight", vec![d, d]),
            ("attention.key.weight", vec![d, d]),
            ("attention.value.weight", vec![d, d]),
            ("attention.output.weight", vec![d, d]),
            ("feed_forward.input.weight", vec![ff, d]),
            ("feed_forward.input.bias", vec![ff]),
            ("feed_forward.output.weight", vec![d, ff]),
            ("feed_forward.output.bias", vec![d]),
            ("language_head.weight", vec![VOCAB_SIZE, d]),
            ("language_head.bias", vec![VOCAB_SIZE]),
        ];
        if tensors.len() != specs.len() {
            return Err(NeuralError::InvalidModelFile(
                "SafeTensors file does not contain the exact expected model tensors".to_string(),
            ));
        }
        for (name, expected_shape) in &specs {
            let tensor = tensors.get(*name).ok_or_else(|| {
                NeuralError::InvalidModelFile(format!("SafeTensors is missing tensor {name}"))
            })?;
            if &tensor.shape != expected_shape {
                return Err(NeuralError::InvalidModelFile(format!(
                    "SafeTensors tensor {name} has an unexpected shape"
                )));
            }
        }
        let weights = Weights {
            token_embedding: take_tensor(&mut tensors, "token_embedding.weight")?,
            position_embedding: take_tensor(&mut tensors, "position_embedding.weight")?,
            query: take_tensor(&mut tensors, "attention.query.weight")?,
            key: take_tensor(&mut tensors, "attention.key.weight")?,
            value: take_tensor(&mut tensors, "attention.value.weight")?,
            attention_output: take_tensor(&mut tensors, "attention.output.weight")?,
            ff_in: take_tensor(&mut tensors, "feed_forward.input.weight")?,
            ff_in_bias: take_tensor(&mut tensors, "feed_forward.input.bias")?,
            ff_out: take_tensor(&mut tensors, "feed_forward.output.weight")?,
            ff_out_bias: take_tensor(&mut tensors, "feed_forward.output.bias")?,
            language_head: take_tensor(&mut tensors, "language_head.weight")?,
            language_bias: take_tensor(&mut tensors, "language_head.bias")?,
        };
        Ok(Self {
            config,
            weights,
            tokenizer,
        })
    }

    pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<Self, NeuralError> {
        let metadata = fs::metadata(path.as_ref()).map_err(io_error)?;
        if metadata.len() > 256 * 1024 * 1024 {
            return Err(NeuralError::InvalidDimension(
                "checkpoint exceeds the 256 MiB safety limit".to_string(),
            ));
        }
        let bytes = fs::read(path).map_err(io_error)?;
        let mut reader = Cursor::new(bytes.as_slice());
        let mut magic = [0; 8];
        reader.read_exact(&mut magic).map_err(io_error)?;
        if &magic != CHECKPOINT_MAGIC {
            return Err(NeuralError::InvalidDimension(
                "checkpoint magic/version is invalid".to_string(),
            ));
        }
        let d_model = read_usize(&mut reader)?;
        let max_sequence_len = read_usize(&mut reader)?;
        let learning_rate = read_f32(&mut reader)?;
        let seed = read_u64(&mut reader)?;
        let config = TransformerConfig {
            d_model,
            max_sequence_len,
            learning_rate,
            seed,
        };
        config.validate()?;
        let mut model = Self::new(config)?;
        let stored_count = read_usize(&mut reader)?;
        if stored_count != model.weights.parameter_count() {
            return Err(NeuralError::InvalidDimension(
                "checkpoint parameter count does not match model config".to_string(),
            ));
        }
        for values in model.weights.arrays_mut() {
            for value in values {
                *value = read_f32(&mut reader)?;
                if !value.is_finite() {
                    return Err(NeuralError::InvalidDimension(
                        "checkpoint contains a non-finite weight".to_string(),
                    ));
                }
            }
        }
        if reader.position() != bytes.len() as u64 {
            return Err(NeuralError::InvalidDimension(
                "checkpoint has unexpected trailing data".to_string(),
            ));
        }
        Ok(model)
    }

    fn forward(
        &self,
        tokens: &[usize],
        backend: ComputeBackend,
    ) -> Result<ForwardCache, NeuralError> {
        let d = self.config.d_model;
        let ff = 4 * d;
        let seq = tokens.len();
        if seq == 0 || seq > self.config.max_sequence_len {
            return Err(NeuralError::InvalidDimension(
                "sequence length is outside model limits".to_string(),
            ));
        }
        if tokens.iter().any(|token| *token >= VOCAB_SIZE) {
            return Err(NeuralError::InvalidDimension(
                "input contains token outside the byte vocabulary".to_string(),
            ));
        }

        let mut cache = ForwardCache {
            inputs: vec![0.0; seq * d],
            queries: vec![0.0; seq * d],
            keys: vec![0.0; seq * d],
            values: vec![0.0; seq * d],
            attention: vec![0.0; seq * seq],
            contexts: vec![0.0; seq * d],
            attention_hidden: vec![0.0; seq * d],
            ff_activated: vec![0.0; seq * ff],
            hidden: vec![0.0; seq * d],
            logits: vec![0.0; seq * VOCAB_SIZE],
        };

        for t in 0..seq {
            for i in 0..d {
                cache.inputs[t * d + i] = self.weights.token_embedding[tokens[t] * d + i]
                    + self.weights.position_embedding[t * d + i];
            }
        }
        dense_forward(
            &cache.inputs,
            &self.weights.query,
            None,
            &mut cache.queries,
            seq,
            d,
            d,
            backend,
        )?;
        dense_forward(
            &cache.inputs,
            &self.weights.key,
            None,
            &mut cache.keys,
            seq,
            d,
            d,
            backend,
        )?;
        dense_forward(
            &cache.inputs,
            &self.weights.value,
            None,
            &mut cache.values,
            seq,
            d,
            d,
            backend,
        )?;

        let scale = (d as f32).sqrt().recip();
        for t in 0..seq {
            let mut max_score = f32::NEG_INFINITY;
            for j in 0..=t {
                let score = dot(
                    &cache.queries[t * d..(t + 1) * d],
                    &cache.keys[j * d..(j + 1) * d],
                ) * scale;
                cache.attention[t * seq + j] = score;
                max_score = max_score.max(score);
            }
            let mut sum = 0.0;
            for j in 0..=t {
                let score = (cache.attention[t * seq + j] - max_score).exp();
                cache.attention[t * seq + j] = score;
                sum += score;
            }
            for j in 0..=t {
                let weight = cache.attention[t * seq + j] / sum;
                cache.attention[t * seq + j] = weight;
                for i in 0..d {
                    cache.contexts[t * d + i] += weight * cache.values[j * d + i];
                }
            }
        }
        let mut attention_projected = vec![0.0; seq * d];
        dense_forward(
            &cache.contexts,
            &self.weights.attention_output,
            None,
            &mut attention_projected,
            seq,
            d,
            d,
            backend,
        )?;
        for t in 0..seq {
            for i in 0..d {
                cache.attention_hidden[t * d + i] =
                    (attention_projected[t * d + i] + cache.inputs[t * d + i]).tanh();
            }
        }
        let mut ff_pre = vec![0.0; seq * ff];
        dense_forward(
            &cache.attention_hidden,
            &self.weights.ff_in,
            Some(&self.weights.ff_in_bias),
            &mut ff_pre,
            seq,
            d,
            ff,
            backend,
        )?;
        for (activated, value) in cache.ff_activated.iter_mut().zip(ff_pre) {
            *activated = value.tanh();
        }
        let mut ff_projected = vec![0.0; seq * d];
        dense_forward(
            &cache.ff_activated,
            &self.weights.ff_out,
            Some(&self.weights.ff_out_bias),
            &mut ff_projected,
            seq,
            ff,
            d,
            backend,
        )?;
        for t in 0..seq {
            for i in 0..d {
                cache.hidden[t * d + i] =
                    cache.attention_hidden[t * d + i] + ff_projected[t * d + i];
            }
        }
        dense_forward(
            &cache.hidden,
            &self.weights.language_head,
            Some(&self.weights.language_bias),
            &mut cache.logits,
            seq,
            d,
            VOCAB_SIZE,
            backend,
        )?;
        Ok(cache)
    }

    fn train_sequence(
        &mut self,
        input: &[usize],
        target: &[usize],
        backend: ComputeBackend,
    ) -> Result<f32, NeuralError> {
        let cache = self.forward(input, backend)?;
        let d = self.config.d_model;
        let ff = 4 * d;
        let seq = input.len();
        let mut grads = Weights {
            token_embedding: vec![0.0; self.weights.token_embedding.len()],
            position_embedding: vec![0.0; self.weights.position_embedding.len()],
            query: vec![0.0; self.weights.query.len()],
            key: vec![0.0; self.weights.key.len()],
            value: vec![0.0; self.weights.value.len()],
            attention_output: vec![0.0; self.weights.attention_output.len()],
            ff_in: vec![0.0; self.weights.ff_in.len()],
            ff_in_bias: vec![0.0; self.weights.ff_in_bias.len()],
            ff_out: vec![0.0; self.weights.ff_out.len()],
            ff_out_bias: vec![0.0; self.weights.ff_out_bias.len()],
            language_head: vec![0.0; self.weights.language_head.len()],
            language_bias: vec![0.0; self.weights.language_bias.len()],
        };
        let mut d_hidden = vec![0.0; seq * d];
        let mut loss = 0.0;

        for t in 0..seq {
            let logits = &cache.logits[t * VOCAB_SIZE..(t + 1) * VOCAB_SIZE];
            let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probabilities: Vec<f32> = logits
                .iter()
                .map(|value| (value - max_logit).exp())
                .collect();
            let sum: f32 = probabilities.iter().sum();
            for probability in &mut probabilities {
                *probability /= sum;
            }
            let expected = target[t];
            loss -= probabilities[expected].max(f32::MIN_POSITIVE).ln() / seq as f32;
            probabilities[expected] -= 1.0;
            for probability in &mut probabilities {
                *probability /= seq as f32;
            }

            for token in 0..VOCAB_SIZE {
                let gradient = probabilities[token];
                grads.language_bias[token] += gradient;
                for i in 0..d {
                    grads.language_head[token * d + i] += gradient * cache.hidden[t * d + i];
                    d_hidden[t * d + i] += self.weights.language_head[token * d + i] * gradient;
                }
            }
        }

        let mut d_attention_hidden = vec![0.0; seq * d];
        let mut d_context = vec![0.0; seq * d];
        for t in 0..seq {
            for i in 0..d {
                let hidden_gradient = d_hidden[t * d + i];
                d_attention_hidden[t * d + i] += hidden_gradient;
                grads.ff_out_bias[i] += hidden_gradient;
                for j in 0..ff {
                    grads.ff_out[i * ff + j] += hidden_gradient * cache.ff_activated[t * ff + j];
                }
            }
            for j in 0..ff {
                let mut gradient = 0.0;
                for i in 0..d {
                    gradient += self.weights.ff_out[i * ff + j] * d_hidden[t * d + i];
                }
                let activated = cache.ff_activated[t * ff + j];
                let pre_gradient = gradient * (1.0 - activated * activated);
                grads.ff_in_bias[j] += pre_gradient;
                for i in 0..d {
                    grads.ff_in[j * d + i] += pre_gradient * cache.attention_hidden[t * d + i];
                    d_attention_hidden[t * d + i] += self.weights.ff_in[j * d + i] * pre_gradient;
                }
            }

            let mut projected_gradient = vec![0.0; d];
            for i in 0..d {
                let hidden = cache.attention_hidden[t * d + i];
                projected_gradient[i] = d_attention_hidden[t * d + i] * (1.0 - hidden * hidden);
            }
            for i in 0..d {
                for j in 0..d {
                    grads.attention_output[i * d + j] +=
                        projected_gradient[i] * cache.contexts[t * d + j];
                    d_context[t * d + j] +=
                        self.weights.attention_output[i * d + j] * projected_gradient[i];
                }
            }
            for i in 0..d {
                grads.token_embedding[input[t] * d + i] += projected_gradient[i];
                grads.position_embedding[t * d + i] += projected_gradient[i];
            }
        }

        let scale = (d as f32).sqrt().recip();
        let mut d_queries = vec![0.0; seq * d];
        let mut d_keys = vec![0.0; seq * d];
        let mut d_values = vec![0.0; seq * d];
        for t in 0..seq {
            let mut attention_dot = 0.0;
            for j in 0..=t {
                attention_dot += cache.attention[t * seq + j]
                    * dot(
                        &d_context[t * d..(t + 1) * d],
                        &cache.values[j * d..(j + 1) * d],
                    );
            }
            for j in 0..=t {
                let attention = cache.attention[t * seq + j];
                let score_gradient = attention
                    * (dot(
                        &d_context[t * d..(t + 1) * d],
                        &cache.values[j * d..(j + 1) * d],
                    ) - attention_dot);
                for i in 0..d {
                    d_values[j * d + i] += attention * d_context[t * d + i];
                    d_queries[t * d + i] += score_gradient * cache.keys[j * d + i] * scale;
                    d_keys[j * d + i] += score_gradient * cache.queries[t * d + i] * scale;
                }
            }
        }

        for t in 0..seq {
            let mut d_input = vec![0.0; d];
            for i in 0..d {
                for j in 0..d {
                    grads.query[i * d + j] += d_queries[t * d + i] * cache.inputs[t * d + j];
                    grads.key[i * d + j] += d_keys[t * d + i] * cache.inputs[t * d + j];
                    grads.value[i * d + j] += d_values[t * d + i] * cache.inputs[t * d + j];
                    d_input[j] += self.weights.query[i * d + j] * d_queries[t * d + i]
                        + self.weights.key[i * d + j] * d_keys[t * d + i]
                        + self.weights.value[i * d + j] * d_values[t * d + i];
                }
            }
            for i in 0..d {
                grads.token_embedding[input[t] * d + i] += d_input[i];
                grads.position_embedding[t * d + i] += d_input[i];
            }
        }

        if !loss.is_finite() {
            return Err(NeuralError::NumericalError);
        }
        let learning_rate = self.config.learning_rate;
        let mut squared_norm = 0.0f32;
        for array in grads.arrays() {
            for value in array {
                squared_norm += value * value;
            }
        }
        let norm = squared_norm.sqrt();
        let clip_scale = if norm > 1.0 { 1.0 / norm } else { 1.0 };
        let weights = self.weights.arrays_mut();
        for (parameters, gradients) in weights.into_iter().zip(grads.arrays()) {
            for (parameter, gradient) in parameters.iter_mut().zip(gradients) {
                *parameter -= learning_rate * gradient * clip_scale;
            }
        }
        Ok(loss)
    }
}

#[allow(clippy::too_many_arguments)]
fn dense_forward(
    input: &[f32],
    weights: &[f32],
    bias: Option<&[f32]>,
    output: &mut [f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    backend: ComputeBackend,
) -> Result<(), NeuralError> {
    ffi::linear_forward(
        input,
        weights,
        bias,
        output,
        batch,
        in_dim,
        out_dim,
        Activation::None as i32,
        backend,
    )
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn take_tensor(
    tensors: &mut std::collections::BTreeMap<String, safetensors::TensorData>,
    name: &str,
) -> Result<Vec<f32>, NeuralError> {
    tensors
        .remove(name)
        .map(|tensor| tensor.values)
        .ok_or_else(|| {
            NeuralError::InvalidModelFile(format!("SafeTensors is missing tensor {name}"))
        })
}

#[derive(Clone, Copy, Default)]
struct Utf8State {
    remaining: usize,
    next_min: u8,
    next_max: u8,
}

impl Utf8State {
    fn advance(self, byte: u8) -> Option<Self> {
        if self.remaining > 0 {
            if !(self.next_min..=self.next_max).contains(&byte) {
                return None;
            }
            return Some(Self {
                remaining: self.remaining - 1,
                next_min: 0x80,
                next_max: 0xbf,
            });
        }
        match byte {
            0x20..=0x7e | b'\t' | b'\n' | b'\r' => Some(Self::default()),
            0xc2..=0xdf => Some(Self {
                remaining: 1,
                next_min: 0x80,
                next_max: 0xbf,
            }),
            0xe0 => Some(Self {
                remaining: 2,
                next_min: 0xa0,
                next_max: 0xbf,
            }),
            0xe1..=0xec | 0xee..=0xef => Some(Self {
                remaining: 2,
                next_min: 0x80,
                next_max: 0xbf,
            }),
            0xed => Some(Self {
                remaining: 2,
                next_min: 0x80,
                next_max: 0x9f,
            }),
            0xf0 => Some(Self {
                remaining: 3,
                next_min: 0x90,
                next_max: 0xbf,
            }),
            0xf1..=0xf3 => Some(Self {
                remaining: 3,
                next_min: 0x80,
                next_max: 0xbf,
            }),
            0xf4 => Some(Self {
                remaining: 3,
                next_min: 0x80,
                next_max: 0x8f,
            }),
            _ => None,
        }
    }
}

fn sample_utf8_token(
    logits: &[f32],
    temperature: f32,
    rng: &mut Rng,
    state: Utf8State,
    remaining_tokens: usize,
) -> Result<(usize, Utf8State), NeuralError> {
    if logits.len() != VOCAB_SIZE || logits.iter().any(|value| !value.is_finite()) {
        return Err(NeuralError::NumericalError);
    }
    let mut candidates = Vec::new();
    for (token, logit) in logits.iter().copied().enumerate() {
        let Some(next_state) = state.advance(token as u8) else {
            continue;
        };
        if next_state.remaining <= remaining_tokens {
            candidates.push((token, logit, next_state));
        }
    }
    if candidates.is_empty() {
        return Err(NeuralError::NumericalError);
    }
    if temperature == 0.0 {
        return Ok(candidates
            .iter()
            .max_by(|left, right| left.1.total_cmp(&right.1))
            .map(|(token, _, state)| (*token, *state))
            .unwrap_or((0, Utf8State::default())));
    }
    let max = candidates
        .iter()
        .map(|(_, logit, _)| *logit)
        .fold(f32::NEG_INFINITY, f32::max);
    let probabilities: Vec<f32> = candidates
        .iter()
        .map(|(_, logit, _)| ((*logit - max) / temperature).exp())
        .collect();
    let sum: f32 = probabilities.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(NeuralError::NumericalError);
    }
    let threshold = rng.next_f32() * sum;
    let mut accumulated = 0.0;
    for (candidate, probability) in candidates.iter().zip(probabilities) {
        accumulated += probability;
        if accumulated >= threshold {
            return Ok((candidate.0, candidate.2));
        }
    }
    let (token, _, state) = candidates[candidates.len() - 1];
    Ok((token, state))
}

fn byte_tokenizer_json() -> String {
    let mut tokens = vec![None; VOCAB_SIZE];
    for byte in (33u8..=126).chain(161u8..=172).chain(174u8..=255) {
        tokens[usize::from(byte)] = Some(char::from(byte));
    }
    let mut extra_codepoint = 0u32;
    for token in &mut tokens {
        if token.is_none() {
            let codepoint = 256 + extra_codepoint;
            *token = char::from_u32(codepoint);
            extra_codepoint += 1;
        }
    }

    let mut json = String::from(
        "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[],\"normalizer\":null,\
         \"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false},\
         \"post_processor\":null,\
         \"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false},\
         \"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":null,\
         \"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,\"vocab\":{",
    );
    for (byte, token) in tokens.into_iter().enumerate() {
        if byte != 0 {
            json.push(',');
        }
        let token = token.unwrap_or('\u{fffd}');
        json.push_str(&format!("{}:{byte}", json_escape(&token.to_string())));
    }
    json.push_str("},\"merges\":[]}}");
    json
}

fn json_escape(value: &str) -> String {
    let mut output = String::with_capacity(value.len() + 2);
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            character if character.is_control() => {
                output.push_str(&format!("\\u{:04x}", character as u32));
            }
            character => output.push(character),
        }
    }
    output.push('"');
    output
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0xa076_1d64_78bd_642f
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }

    fn next_usize(&mut self, upper_exclusive: usize) -> usize {
        (self.next_u64() % upper_exclusive as u64) as usize
    }

    fn values(&mut self, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| (self.next_f32() * 2.0 - 1.0) * 0.08)
            .collect()
    }
}

fn json_value<'a>(json: &'a str, key: &str) -> Result<&'a str, NeuralError> {
    let key = format!("\"{key}\"");
    let (_, after_key) = json
        .split_once(&key)
        .ok_or_else(|| NeuralError::InvalidDimension(format!("config is missing {key}")))?;
    let (_, value) = after_key
        .split_once(':')
        .ok_or_else(|| NeuralError::InvalidDimension(format!("config field {key} has no value")))?;
    let value = value.trim_start();
    let end = value.find([',', '}', '\n']).unwrap_or(value.len());
    Ok(value[..end].trim())
}

fn json_string<'a>(json: &'a str, key: &str) -> Result<&'a str, NeuralError> {
    json_value(json, key)?
        .strip_prefix('"')
        .and_then(|value| value.strip_suffix('"'))
        .ok_or_else(|| NeuralError::InvalidDimension(format!("config field {key} is invalid")))
}

fn json_usize(json: &str, key: &str) -> Result<usize, NeuralError> {
    json_value(json, key)?
        .parse()
        .map_err(|_| NeuralError::InvalidDimension(format!("config field {key} is invalid")))
}

fn json_u64(json: &str, key: &str) -> Result<u64, NeuralError> {
    json_value(json, key)?
        .parse()
        .map_err(|_| NeuralError::InvalidDimension(format!("config field {key} is invalid")))
}

fn json_f32(json: &str, key: &str) -> Result<f32, NeuralError> {
    json_value(json, key)?
        .parse()
        .map_err(|_| NeuralError::InvalidDimension(format!("config field {key} is invalid")))
}

fn io_error(error: std::io::Error) -> NeuralError {
    NeuralError::Io(error.to_string())
}

fn write_u64(writer: &mut impl Write, value: u64) -> Result<(), NeuralError> {
    writer.write_all(&value.to_le_bytes()).map_err(io_error)
}

fn write_f32(writer: &mut impl Write, value: f32) -> Result<(), NeuralError> {
    writer.write_all(&value.to_le_bytes()).map_err(io_error)
}

fn read_u64(reader: &mut impl Read) -> Result<u64, NeuralError> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes).map_err(io_error)?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_usize(reader: &mut impl Read) -> Result<usize, NeuralError> {
    usize::try_from(read_u64(reader)?)
        .map_err(|_| NeuralError::InvalidDimension("checkpoint dimension is too large".to_string()))
}

fn read_f32(reader: &mut impl Read) -> Result<f32, NeuralError> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes).map_err(io_error)?;
    Ok(f32::from_le_bytes(bytes))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn sequence_loss(model: &TransformerModel, input: &[usize], target: &[usize]) -> f32 {
        let cache = model
            .forward(input, ComputeBackend::CpuAccelerate)
            .expect("forward");
        let mut loss = 0.0;
        for (t, expected) in target.iter().enumerate() {
            let logits = &cache.logits[t * VOCAB_SIZE..(t + 1) * VOCAB_SIZE];
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = logits.iter().map(|value| (value - max).exp()).sum();
            loss += max + sum.ln() - logits[*expected];
        }
        loss / target.len() as f32
    }

    fn set_parameter(weights: &mut Weights, array_index: usize, index: usize, value: f32) {
        weights.arrays_mut()[array_index][index] = value;
    }

    fn parameter(weights: &Weights, array_index: usize, index: usize) -> f32 {
        weights.arrays()[array_index][index]
    }

    fn temp_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("nova-neural-core-{}-{name}", std::process::id()))
    }

    #[test]
    fn byte_tokenizer_round_trips_utf8() {
        let tokenizer = ByteTokenizer;
        let text = "สวัสดี Transformer";
        assert_eq!(
            tokenizer.decode(&tokenizer.encode(text)).expect("decode"),
            text
        );
        assert!(tokenizer.decode(&[0xff]).is_err());
    }

    #[test]
    fn generation_always_returns_valid_utf8_for_thai_prompts() {
        let model = TransformerModel::new(TransformerConfig {
            d_model: 4,
            max_sequence_len: 16,
            learning_rate: 0.01,
            seed: 53,
        })
        .expect("model");
        for temperature in [0.0, 0.8] {
            let generated = model
                .generate(
                    "ภาษาไทย",
                    101,
                    temperature,
                    9,
                    ComputeBackend::CpuAccelerate,
                )
                .expect("UTF-8 constrained generation");
            assert!(!generated.contains('\u{fffd}'));
            assert!(generated.chars().all(|character| {
                !character.is_control() || matches!(character, '\t' | '\n' | '\r')
            }));
            assert!(std::str::from_utf8(generated.as_bytes()).is_ok());
        }
    }

    #[test]
    fn config_and_checkpoint_round_trip_generation() {
        let config_path = temp_path("config.json");
        let checkpoint_path = temp_path("model.nvc");
        let config = TransformerConfig {
            d_model: 8,
            max_sequence_len: 24,
            learning_rate: 0.015,
            seed: 17,
        };
        config.save_json(&config_path).expect("save config");
        assert_eq!(
            TransformerConfig::load_json(&config_path).expect("load config"),
            config
        );

        let mut model = TransformerModel::new(config).expect("new model");
        let corpus = "User: สวัสดี\nAssistant: สวัสดีครับ\n".repeat(4);
        model
            .train_corpus(&corpus, 3, ComputeBackend::CpuAccelerate)
            .expect("train");
        model
            .save_checkpoint(&checkpoint_path)
            .expect("save checkpoint");
        let loaded = TransformerModel::load_checkpoint(&checkpoint_path).expect("load checkpoint");
        assert_eq!(
            model
                .generate("Assistant:", 8, 0.0, 1, ComputeBackend::CpuAccelerate)
                .expect("generate before"),
            loaded
                .generate("Assistant:", 8, 0.0, 1, ComputeBackend::CpuAccelerate)
                .expect("generate after")
        );

        fs::remove_file(config_path).expect("remove config");
        fs::remove_file(checkpoint_path).expect("remove checkpoint");
    }

    #[test]
    fn pretrained_safetensors_round_trip_generation() {
        let directory = temp_path("pretrained");
        let config = TransformerConfig {
            d_model: 8,
            max_sequence_len: 24,
            learning_rate: 0.015,
            seed: 17,
        };
        let mut model = TransformerModel::new(config).expect("new model");
        model
            .train_corpus(
                "User: สวัสดี\nAssistant: สวัสดีครับ\n".repeat(4).as_str(),
                3,
                ComputeBackend::CpuAccelerate,
            )
            .expect("train");
        let expected = model
            .generate("Assistant:", 8, 0.0, 1, ComputeBackend::CpuAccelerate)
            .expect("generate before save");
        model.save_pretrained(&directory).expect("save pretrained");

        assert_eq!(
            ByteTokenizer::load_json(directory.join("tokenizer.json"))
                .expect("load tokenizer")
                .decode(&ByteTokenizer.encode("ไทย"))
                .expect("decode tokenizer bytes"),
            "ไทย"
        );
        let loaded = TransformerModel::load_pretrained(&directory).expect("load pretrained");
        assert_eq!(
            loaded
                .generate("Assistant:", 8, 0.0, 1, ComputeBackend::CpuAccelerate)
                .expect("generate after load"),
            expected
        );
        assert!(directory.join("model.safetensors").exists());
        assert!(directory.join("config.json").exists());
        assert!(directory.join("tokenizer.json").exists());

        fs::remove_dir_all(directory).expect("remove pretrained directory");
    }

    #[test]
    fn pretrained_loader_rejects_truncated_safetensors() {
        let directory = temp_path("truncated-pretrained");
        let model = TransformerModel::new(TransformerConfig {
            d_model: 4,
            max_sequence_len: 8,
            learning_rate: 0.01,
            seed: 3,
        })
        .expect("new model");
        model.save_pretrained(&directory).expect("save pretrained");
        fs::write(
            directory.join("model.safetensors"),
            [8, 0, 0, 0, 0, 0, 0, 0, b'{'],
        )
        .expect("write truncated file");
        assert!(TransformerModel::load_pretrained(&directory).is_err());
        fs::remove_dir_all(directory).expect("remove pretrained directory");
    }

    #[test]
    fn training_returns_finite_losses_and_generation_continuation() {
        let mut model = TransformerModel::new(TransformerConfig {
            d_model: 8,
            max_sequence_len: 32,
            learning_rate: 0.02,
            seed: 31,
        })
        .expect("model");
        let corpus = "abababababab";
        let corpus_loss_before = model
            .training_loss(corpus, ComputeBackend::CpuAccelerate)
            .expect("initial corpus loss");
        let losses = model
            .train_corpus(corpus, 160, ComputeBackend::CpuAccelerate)
            .expect("training");
        let corpus_loss_after = model
            .training_loss(corpus, ComputeBackend::CpuAccelerate)
            .expect("final corpus loss");
        assert_eq!(losses.len(), 160);
        assert!(
            corpus_loss_after < corpus_loss_before,
            "full-corpus loss did not decrease: {corpus_loss_before} -> {corpus_loss_after}"
        );
        assert!(
            losses.last().expect("training loss") < &losses[0],
            "training loss did not decrease: {} -> {}",
            losses[0],
            losses.last().expect("training loss")
        );
        assert!(losses.iter().all(|loss| loss.is_finite() && *loss > 0.0));
        let continuation = model
            .generate("a", 10, 0.0, 5, ComputeBackend::CpuAccelerate)
            .expect("generation");
        assert_eq!(continuation.len(), 10);
    }

    #[test]
    fn transformer_backprop_matches_finite_differences() {
        let config = TransformerConfig {
            d_model: 2,
            max_sequence_len: 4,
            learning_rate: 1e-4,
            seed: 11,
        };
        let mut initial_model = TransformerModel::new(config.clone()).expect("model");
        {
            let mut arrays = initial_model.weights.arrays_mut();
            for values in &mut arrays {
                values.fill(0.0);
            }
            arrays[0][b'a' as usize * 2] = 0.2;
            arrays[0][b'a' as usize * 2 + 1] = -0.1;
            arrays[0][b'b' as usize * 2] = -0.1;
            arrays[0][b'b' as usize * 2 + 1] = 0.3;
            arrays[1][0] = 0.05;
            arrays[1][1] = 0.2;
            arrays[1][2] = -0.2;
            arrays[1][3] = 0.1;
            arrays[2].copy_from_slice(&[0.2, -0.1, 0.15, 0.25]);
            arrays[3].copy_from_slice(&[0.3, 0.1, -0.2, 0.25]);
            arrays[4].copy_from_slice(&[0.2, 0.3, 0.1, -0.2]);
            arrays[5].copy_from_slice(&[0.3, -0.2, 0.15, 0.25]);
            for (index, value) in arrays[10].iter_mut().enumerate() {
                *value = ((index % 7) as f32 - 3.0) * 0.03;
            }
        }

        let original_weights = initial_model.weights.clone();
        let input = [b'a' as usize, b'b' as usize];
        let target = [b'b' as usize, b'a' as usize];
        let mut trained_model = TransformerModel::new(config.clone()).expect("training model");
        trained_model.weights = original_weights.clone();
        trained_model
            .train_sequence(&input, &target, ComputeBackend::CpuAccelerate)
            .expect("one training step");

        let probes = [
            (0, b'a' as usize * 2),
            (1, 0),
            (2, 0),
            (3, 0),
            (4, 0),
            (5, 0),
            (6, 0),
            (7, 0),
            (8, 0),
            (9, 0),
            (10, b'b' as usize * 2),
            (11, b'b' as usize),
        ];
        let epsilon = 1e-2;
        let mut numerical = Vec::new();
        for (array_index, index) in probes {
            let original_value = parameter(&original_weights, array_index, index);
            let mut plus = TransformerModel::new(config.clone()).expect("plus model");
            plus.weights = original_weights.clone();
            set_parameter(
                &mut plus.weights,
                array_index,
                index,
                original_value + epsilon,
            );
            let mut minus = TransformerModel::new(config.clone()).expect("minus model");
            minus.weights = original_weights.clone();
            set_parameter(
                &mut minus.weights,
                array_index,
                index,
                original_value - epsilon,
            );
            let gradient = (sequence_loss(&plus, &input, &target)
                - sequence_loss(&minus, &input, &target))
                / (2.0 * epsilon);
            numerical.push((array_index, index, gradient));
        }

        let reference = numerical
            .iter()
            .find(|(array_index, index, _)| *array_index == 11 && *index == b'b' as usize)
            .map(|(_, _, gradient)| *gradient)
            .expect("bias reference gradient");
        let actual_reference = (parameter(&original_weights, 11, b'b' as usize)
            - parameter(&trained_model.weights, 11, b'b' as usize))
            / config.learning_rate;
        let clip_scale = actual_reference / reference;
        assert!(clip_scale.is_finite() && clip_scale > 0.0 && clip_scale <= 1.001);

        for (array_index, index, numeric_gradient) in numerical {
            let actual_gradient = (parameter(&original_weights, array_index, index)
                - parameter(&trained_model.weights, array_index, index))
                / config.learning_rate;
            let expected_gradient = numeric_gradient * clip_scale;
            assert!(
                (actual_gradient - expected_gradient).abs() < 5e-3,
                "parameter [{array_index}][{index}]: backprop {actual_gradient}, finite difference {expected_gradient}"
            );
        }
    }
}
