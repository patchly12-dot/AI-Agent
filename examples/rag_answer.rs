use std::env;
use std::error::Error;
use std::fs;

use nova_neural_core::{ComputeBackend, RagIndex, TransformerModel};

fn flush_qa(
    index: &mut RagIndex,
    source_number: &mut usize,
    question: &mut Option<String>,
    answer: &mut String,
) -> Result<(), Box<dyn Error>> {
    if let Some(question) = question.take() {
        if !answer.trim().is_empty() {
            *source_number += 1;
            index.add_qa(
                &format!("sales_training.txt#{}", *source_number),
                &question,
                answer.trim(),
            )?;
        }
    }
    answer.clear();
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let query = env::args().skip(1).collect::<Vec<_>>().join(" ");
    if query.trim().is_empty() {
        return Err("usage: cargo run --example rag_answer -- <question>".into());
    }

    let model = TransformerModel::load_pretrained("checkpoints/sales-model")?;
    let corpus = fs::read_to_string("checkpoints/sales_training.txt")?;
    let mut index = RagIndex::new();
    let mut question = None;
    let mut answer = String::new();
    let mut in_answer = false;
    let mut source_number = 0;
    for line in corpus.lines() {
        if line.starts_with("หมวดหมู่:") {
            flush_qa(&mut index, &mut source_number, &mut question, &mut answer)?;
            in_answer = false;
        } else if let Some(value) = line.strip_prefix("User: ") {
            flush_qa(&mut index, &mut source_number, &mut question, &mut answer)?;
            question = Some(value.to_string());
            in_answer = false;
        } else if let Some(value) = line.strip_prefix("Assistant: ") {
            answer.push_str(value);
            in_answer = true;
        } else if in_answer {
            answer.push('\n');
            answer.push_str(line);
        }
    }
    flush_qa(&mut index, &mut source_number, &mut question, &mut answer)?;
    for reference in index.search(&query, 3) {
        println!(
            "[{}; relevance {:.3}]\n{}",
            reference.source, reference.score, reference.text
        );
    }
    let prompt = index.build_prompt(&query, 3, model.config().max_sequence_len)?;
    let answer = model.generate(&prompt, 160, 0.7, 42, ComputeBackend::Auto)?;
    println!("Model draft:\n{answer}");
    Ok(())
}
