//! Chat server for RWKV-7 (`serve::Own`): the GGUF's Jinja chat template (FLA World style),
//! streaming or JSON, prompt-state reuse when the request extends the previous sequence.

use super::Rwkv7Model;
use crate::chat::{Hold, Jinja, Msg};
use crate::gguf::Gguf;
use crate::ops::{Sampler, dry_breakers, seed as rng_seed};
use crate::tokenizer::Tokenizer;
use anyhow::Context;
use serde_json::json;
use std::io::Write;

/// Bot✿ style fallback when the GGUF carries no chat template.
fn fallback_render(msgs: &[Msg]) -> String {
    let mut s = String::new();
    for m in msgs {
        let label = match m.role.as_str() {
            "system" => "System",
            "assistant" => "Bot",
            _ => "User",
        };
        s.push_str(label);
        s.push('✿');
        s.push_str(m.content.trim_end());
        s.push('✿');
        s.push('\n');
    }
    s.push_str("Bot✿<think");
    s
}

/// The chat of `rustingstrata serve` for RWKV-7 GGUF files: one request at a time, JSON or SSE.
/// The prompt comes from the GGUF's `tokenizer.chat_template`; sampling follows the request's
/// OpenAI fields (greedy when temperature is 0, the default).
pub fn serve<'a>(
    g: &'a Gguf,
    tok: &'a Tokenizer,
    name: &'a str,
    base: Sampler,
    seed: Option<u64>,
) -> anyhow::Result<crate::serve::Own<'a>> {
    let mut m = Rwkv7Model::new(g)?;
    let max_ctx = m.max_ctx();
    let template = g
        .meta
        .get("tokenizer.chat_template")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let jinja = match template {
        Some(src) => Some(Jinja::new("rwkv7", src, "<s>", "<s>", false).context("loading rwkv7 chat template")?),
        None => None,
    };
    Ok(Box::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
        let text = match &jinja {
            Some(j) => j.render(&q.messages, &q.tools, q.think.unwrap_or(false), q.preserve_thinking.unwrap_or(false), None, true)?,
            None => fallback_render(&q.messages),
        };
        let ids = tok.encode(&text).context("cannot encode prompt")?;
        anyhow::ensure!(!ids.is_empty(), "empty prompt");
        anyhow::ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));

        let mut smp = base.clone();
        smp.temp = q.temperature.unwrap_or(smp.temp);
        smp.think_temp = q.think_temperature.or(smp.think_temp);
        smp.answer_temp = q.answer_temperature.or(smp.answer_temp);
        smp.top_k = q.top_k.unwrap_or(smp.top_k);
        smp.top_p = q.top_p.unwrap_or(smp.top_p);
        smp.min_p = q.min_p.unwrap_or(smp.min_p);
        smp.presence = q.presence_penalty.unwrap_or(smp.presence);
        smp.frequency = q.frequency_penalty.unwrap_or(smp.frequency);
        smp.repeat = q.repeat_penalty.unwrap_or(smp.repeat);
        smp.last_n = q.penalty_last_n.unwrap_or(smp.last_n);
        smp.dry_mult = q.dry_multiplier.unwrap_or(smp.dry_mult);
        smp.dry_base = q.dry_base.unwrap_or(smp.dry_base);
        smp.dry_allowed = q.dry_allowed_length.unwrap_or(smp.dry_allowed);
        if smp.dry_mult > 0.0 {
            smp.dry_breakers = dry_breakers(tok, name);
        }
        smp.rng = rng_seed(q.seed.or(seed));
        smp.limit = crate::grammar::Constraint::new(q, tok)?;

        let t = std::time::Instant::now();
        let keep = if !m.toks.is_empty() && m.toks.len() < ids.len() && ids.starts_with(&m.toks) {
            m.toks.len()
        } else {
            m.reset();
            0
        };
        if q.stream && !q.head_sent {
            let _ = write!(c, "{}", crate::serve::sse_head(c));
        }
        let mut logits = crate::serve::alive_prompt(c, q, name, ids.len(), || {
            crate::term::reused(keep);
            m.prefill(&ids[keep..])
        })?;
        let prefill_s = t.elapsed().as_secs_f64();
        let n = q.max_tokens.unwrap_or(usize::MAX).min(max_ctx - ids.len());
        let eos = tok.eos_ids();
        let chunk = |d: serde_json::Value, fin: Option<&str>| {
            json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]})
        };
        let mut hold = Hold::new(false, q.stop.clone());
        let mut out: Vec<u32> = Vec::new();
        let mut shown = 0usize;
        let mut alive = std::time::Instant::now();
        let mut stopped = false;
        for i in 0..n {
            let next = smp.pick_mut(&mut logits)? as u32;
            if eos.contains(&next) {
                stopped = true;
                break;
            }
            out.push(next);
            crate::term::decoded(1);
            // Advance even on the last token so the cached state covers the whole reply.
            logits = m.step(next)?;
            let s = tok.decode(&out).unwrap_or_default();
            if !s.ends_with('\u{FFFD}') && s.len() > shown && s.is_char_boundary(shown) {
                let piece = &s[shown..];
                shown = s.len();
                let t = hold.push(piece);
                if q.stream {
                    if !t.is_empty() {
                        if write!(c, "data: {}\n\n", chunk(json!({"content": t}), None)).is_err() {
                            break;
                        }
                    } else {
                        let _ = crate::serve::held(c, &mut alive);
                    }
                }
            }
            if hold.stopped {
                stopped = true;
                break;
            }
            if i + 1 >= n {
                break;
            }
        }
        let done = if stopped || hold.stopped { "stop" } else { "length" };
        let d = crate::serve::Done {
            prompt: ids.len(),
            cached: keep,
            completion: out.len(),
            prefill_s,
            finish: done,
            drafts: None,
        };
        let timings = d.timings(t);
        let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(),
            "prompt_tokens_details": {"cached_tokens": keep}});
        if q.stream {
            if !hold.rest().is_empty() {
                let _ = write!(c, "data: {}\n\n", chunk(json!({"content": hold.rest()}), None));
            }
            let mut last = chunk(json!({}), Some(done));
            last["usage"] = usage;
            last["timings"] = timings;
            let _ = write!(c, "data: {last}\n\ndata: [DONE]\n\n");
        } else {
            let b = json!({"object": "chat.completion", "model": name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": hold.text}, "finish_reason": done}],
                "usage": usage, "timings": timings});
            crate::serve::send(c, "200 OK", "application/json", &b.to_string());
        }
        Ok(d)
    }))
}
