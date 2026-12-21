use std::env;
use std::error::Error;
use std::fs;

use nova_neural_core::{ComputeBackend, TransformerConfig, TransformerModel};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let corpus_path = args
        .next()
        .unwrap_or_else(|| "checkpoints/sales_training.txt".to_string());
    let output_path = args
        .next()
        .unwrap_or_else(|| "checkpoints/sales-model".to_string());
    let steps = args
        .next()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(1_000);
    if args.next().is_some() {
        return Err(
            "usage: cargo run --example train_corpus -- [corpus.txt] [output_dir] [steps]".into(),
        );
    }

    let corpus = fs::read_to_string(&corpus_path)?;
    let config = TransformerConfig {
        d_model: 16,
        max_sequence_len: 256,
        learning_rate: 0.01,
        seed: 7,
    };
    let mut model = TransformerModel::new(config)?;
    let losses = model.train_corpus(&corpus, steps, ComputeBackend::Auto)?;
    model.save_pretrained(&output_path)?;

    let first = losses.first().ok_or("training returned no loss values")?;
    let last = losses.last().ok_or("training returned no loss values")?;
    println!("trained {steps} steps; loss {first:.4} -> {last:.4}");
    println!("saved model to {output_path}");
    Ok(())
}
