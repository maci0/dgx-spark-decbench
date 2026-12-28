//! Resident stdin/stdout JSONL batch inference worker for qwen4-lb2 (1.0 bpp QAT + MTP-3).
//! Loads the LittleBit-2 Qwen4-35B-A3B student ONCE into GPU VRAM and processes
//! independent DecBench prompts with zero reload overhead.

use anyhow::{Context, Result};
use clap::Parser;
use lb2::{
    config::TextConfig,
    gpu::Gpu,
    model::{Model, MtpConfig, Weights},
    weights::Checkpoint,
};
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn load_tokenizer(dir: &Path) -> Result<tokenizers::Tokenizer> {
    for p in ["tokenizer.json", "tokenizer-compat/tokenizer.json"] {
        let f = dir.join(p);
        if f.exists() {
            return tokenizers::from_file(&f)
                .map_err(|e| anyhow::anyhow!("loading {}: {e}", f.display()));
        }
    }
    anyhow::bail!("no tokenizer.json in {}", dir.display())
}

fn encode(tok: &tokenizers::Tokenizer, text: &str) -> Result<Vec<u32>> {
    let mut opts = tokenizers::EncodeOptions::default();
    opts.add_special_tokens = false;
    let enc = tok
        .encode(text, &opts)
        .wait()
        .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
    Ok(enc
        .first()
        .context("tokenizer returned no encoding")?
        .ids()
        .to_vec())
}

fn stop_ids(tok: &tokenizers::Tokenizer, cfg: &TextConfig) -> Vec<u32> {
    [
        Some(cfg.eos_token_id),
        tok.token_to_id("<|im_end|>"),
        tok.token_to_id("<|endoftext|>"),
    ]
    .into_iter()
    .flatten()
    .collect()
}

#[derive(Parser)]
struct Args {
    /// Path to exported 1.0 bpp LittleBit-2 checkpoint (e.g. ~/qwen4-lb2/runs/v10-stage1)
    #[arg(long)]
    model: PathBuf,
    #[arg(long, default_value_t = true)]
    fp16: bool,
    #[arg(long, default_value_t = true)]
    mixer12: bool,
    #[arg(long, default_value_t = true)]
    fp16_state: bool,
    #[arg(long, default_value_t = 3)]
    mtp: usize,
    #[arg(long, default_value_t = 65536)]
    mtp_topv: usize,
}

#[derive(Deserialize)]
struct Req {
    id: String,
    prompt: String,
    #[serde(default = "default_max_new")]
    max_new: usize,
    #[serde(default = "default_chat")]
    chat: bool,
    #[serde(default)]
    thinking: bool,
}

fn default_max_new() -> usize {
    1536
}
fn default_chat() -> bool {
    true
}

#[derive(Serialize)]
struct Resp {
    id: String,
    ok: bool,
    error: Option<String>,
    text: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    wall_s: f64,
    ttft_s: f64,
    decode_tok_s: f64,
    mtp_accepted: usize,
    mtp_proposed: usize,
    mtp_accept_rate: f64,
    tokens_per_step: f64,
}

fn format_prompt(prompt: &str, chat: bool, thinking: bool) -> String {
    if !chat {
        return prompt.to_string();
    }
    if thinking {
        format!(
            "<|im_start|>system\nYou are an expert reverse engineer performing manual binary decompilation.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        )
    } else {
        lb2::prompt::chat(prompt)
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let t0 = Instant::now();
    let bk = Gpu::new(None)?;
    let cfg = TextConfig::load(&args.model)?;
    let tok = load_tokenizer(&args.model)?;
    let stops = stop_ids(&tok, &cfg);

    let mut m = Model::new(
        &bk,
        cfg,
        Weights {
            cks: vec![Checkpoint::open_dir(&args.model)?],
        },
    )?;
    m.load_for_decode_with_mixers(args.fp16, args.mixer12)?;
    let has_mtp = if args.mtp > 0 {
        m.load_mtp(args.fp16, args.mixer12)?
    } else {
        false
    };
    let _screen = m.prepare_greedy()?;
    eprintln!(
        "[lb2-worker] loaded {:?} in {:.1}s (fp16={} mixer12={} fp16_state={} mtp={})",
        args.model,
        t0.elapsed().as_secs_f64(),
        args.fp16,
        args.mixer12,
        args.fp16_state,
        if has_mtp { args.mtp } else { 0 }
    );

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Req = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let err_resp = Resp {
                    id: "parse_error".into(),
                    ok: false,
                    error: Some(format!("json parse: {e}")),
                    text: String::new(),
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    wall_s: 0.0,
                    ttft_s: 0.0,
                    decode_tok_s: 0.0,
                    mtp_accepted: 0,
                    mtp_proposed: 0,
                    mtp_accept_rate: 0.0,
                    tokens_per_step: 0.0,
                };
                writeln!(stdout, "{}", serde_json::to_string(&err_resp)?)?;
                stdout.flush()?;
                continue;
            }
        };

        let formatted = format_prompt(&req.prompt, req.chat, req.thinking);
        let ids = encode(&tok, &formatted)?;
        let cap = ids.len() + req.max_new + 16;
        let t_req = Instant::now();

        let res: Result<Resp> = (|| {
            let mut sess = m
                .new_session(cap)
                .with_context(|| format!("allocating session cap={cap}"))?;
            let mut first: Option<Instant> = None;
            let mut emit = |_id: u32| -> Result<bool> {
                first.get_or_insert_with(Instant::now);
                Ok(false)
            };

            let (out_ids, accepted, proposed, acc_rate, tps_step) = if has_mtp && args.mtp > 0 {
                let mcfg = MtpConfig {
                    draft_k: args.mtp,
                    top_v: args.mtp_topv,
                    adaptive: true,
                    ngram_fast_path: false,
                    fp16_state: args.fp16_state,
                };
                let (out, stats) =
                    m.greedy_mtp_generate(&mut sess, &ids, req.max_new, mcfg, &stops, &mut emit)?;
                (
                    out,
                    stats.drafts_accepted,
                    stats.drafts_proposed,
                    stats.acceptance_rate(),
                    stats.mean_tokens_per_step(),
                )
            } else {
                let (out, stats) = m.greedy_ngram_generate(
                    &mut sess,
                    &ids,
                    req.max_new,
                    0,
                    args.fp16_state,
                    &stops,
                    &mut emit,
                )?;
                (
                    out,
                    stats.drafts_accepted,
                    stats.drafts_proposed,
                    stats.acceptance_rate(),
                    stats.mean_tokens_per_step(),
                )
            };

            let wall_s = t_req.elapsed().as_secs_f64();
            let ttft_s = first
                .map(|f| f.duration_since(t_req).as_secs_f64())
                .unwrap_or(wall_s);
            let gen_s = (wall_s - ttft_s).max(1e-6);
            let decode_tok_s = if out_ids.len() > 1 {
                (out_ids.len() - 1) as f64 / gen_s
            } else {
                out_ids.len() as f64 / wall_s.max(1e-6)
            };
            let text = tok
                .decode(&out_ids, &tokenizers::DecodeOptions::default())
                .map_err(|e| anyhow::anyhow!("decode: {e}"))?;

            Ok(Resp {
                id: req.id.clone(),
                ok: true,
                error: None,
                text,
                prompt_tokens: ids.len(),
                completion_tokens: out_ids.len(),
                wall_s,
                ttft_s,
                decode_tok_s,
                mtp_accepted: accepted,
                mtp_proposed: proposed,
                mtp_accept_rate: acc_rate,
                tokens_per_step: tps_step,
            })
        })();

        let resp = match res {
            Ok(r) => r,
            Err(e) => Resp {
                id: req.id,
                ok: false,
                error: Some(format!("{e:#}")),
                text: String::new(),
                prompt_tokens: ids.len(),
                completion_tokens: 0,
                wall_s: t_req.elapsed().as_secs_f64(),
                ttft_s: 0.0,
                decode_tok_s: 0.0,
                mtp_accepted: 0,
                mtp_proposed: 0,
                mtp_accept_rate: 0.0,
                tokens_per_step: 0.0,
            },
        };
        writeln!(stdout, "{}", serde_json::to_string(&resp)?)?;
        stdout.flush()?;
    }
    Ok(())
}
