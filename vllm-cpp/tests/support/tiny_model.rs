//! Offline, deterministic causal-LM checkpoint for native lifecycle tests.

use serde_json::{json, Map, Value};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const WIDTH: usize = 2;
const INTERMEDIATE: usize = 1;
const EOS: usize = 27;
const VOCAB: usize = EOS + 1;
const BF16_ONE: u16 = 0x3f80;

/// Owns the generated model directory and removes it on drop.
pub(crate) struct TinyModel(PathBuf);

impl TinyModel {
    pub(crate) fn new() -> io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let model = loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("vllm-cpp-tiny-{}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => break Self(path),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        };
        write_checkpoint(model.path())?;
        Ok(model)
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TinyModel {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_checkpoint(dir: &Path) -> io::Result<()> {
    let config = json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": WIDTH,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": WIDTH,
        "intermediate_size": INTERMEDIATE,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "vocab_size": VOCAB,
        "max_position_embeddings": 128,
        "torch_dtype": "bfloat16",
        "eos_token_id": EOS,
        "tie_word_embeddings": false
    });
    fs::write(dir.join("config.json"), config.to_string())?;

    // Same character IDs and Metaspace BPE as upstream's llama_embed_e2e fixture.
    let vocab: Map<String, Value> = std::iter::once("\u{2581}".to_owned())
        .chain(('a'..='z').map(String::from))
        .chain(std::iter::once("</s>".to_owned()))
        .enumerate()
        .map(|(i, token)| (token, json!(i)))
        .collect();
    let metaspace = json!({
        "type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true
    });
    let tokenizer = json!({
        "version": "1.0",
        "pre_tokenizer": metaspace,
        "decoder": metaspace,
        "model": {"type": "BPE", "unk_token": null, "vocab": vocab, "merges": []},
        "added_tokens": [{"id": EOS, "content": "</s>", "special": true}]
    });
    fs::write(dir.join("tokenizer.json"), tokenizer.to_string())?;
    let tokenizer_config = json!({
        "eos_token": "</s>",
        "chat_template": "{% for message in messages %}{{ message.content }} {% endfor %}{% if add_generation_prompt %}a{% endif %}"
    });
    fs::write(
        dir.join("tokenizer_config.json"),
        tokenizer_config.to_string(),
    )?;

    let mut weights = Weights::default();
    // The output head reads the first two residual coordinates: a -> b -> c -> b.
    weights.tensor("model.embed_tokens.weight", &[VOCAB, WIDTH], |i| {
        let (token, lane) = (i / WIDTH, i % WIDTH);
        u16::from(lane == usize::from(token == 2)) * BF16_ONE
    });
    weights.tensor("lm_head.weight", &[VOCAB, WIDTH], |i| {
        let (token, lane) = (i / WIDTH, i % WIDTH);
        u16::from(matches!((token, lane), (2, 0) | (3, 1))) * BF16_ONE
    });
    for name in [
        "model.norm.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
    ] {
        weights.tensor(name, &[WIDTH], |_| BF16_ONE);
    }
    for (name, shape) in [
        ("self_attn.q_proj", [WIDTH, WIDTH]),
        ("self_attn.k_proj", [WIDTH, WIDTH]),
        ("self_attn.v_proj", [WIDTH, WIDTH]),
        ("self_attn.o_proj", [WIDTH, WIDTH]),
        ("mlp.gate_proj", [INTERMEDIATE, WIDTH]),
        ("mlp.up_proj", [INTERMEDIATE, WIDTH]),
        ("mlp.down_proj", [WIDTH, INTERMEDIATE]),
    ] {
        // Nonzero attention and MLP weights, small enough not to reverse the argmax.
        weights.tensor(&format!("model.layers.0.{name}.weight"), &shape, |_| 0x3c80);
    }
    weights.write(File::create(dir.join("model.safetensors"))?)
}

#[derive(Default)]
struct Weights {
    header: Map<String, Value>,
    data: Vec<u8>,
}

impl Weights {
    fn tensor(&mut self, name: &str, shape: &[usize], bits: impl Fn(usize) -> u16) {
        let start = self.data.len();
        self.data
            .extend((0..shape.iter().product()).flat_map(|i| bits(i).to_le_bytes()));
        self.header.insert(
            name.into(),
            json!({
                "dtype": "BF16", "shape": shape, "data_offsets": [start, self.data.len()]
            }),
        );
    }

    fn write(self, mut file: File) -> io::Result<()> {
        let mut header = Value::Object(self.header).to_string().into_bytes();
        header.resize(header.len().next_multiple_of(8), b' ');
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        file.write_all(&self.data)
    }
}
