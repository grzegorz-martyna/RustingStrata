//! `rustingstrata serve` chat handler for EXL3 Qwen4 checkpoints (an `Own` handler: one request at a time,
//! streaming or whole JSON, Qwen4 template with reasoning effort, sampling, stops, tool calls, thinking budget and
//! cancellation).

use super::qwen4::Exl3Qwen4;
use crate::chat::{Hold, Template, Think};
use crate::ops::Sampler;
use crate::serve::{ChatRequest, Done, Own};
use crate::tokenizer::Tokenizer;
use anyhow::Context;
use serde_json::json;
use std::io::Write;
use std::net::TcpStream;
use std::path::Path;
use std::sync::Arc;

/// End a request after a failed generation step. Once the stream head is out, a cancellation goes through
/// `serve::own_stopped` (SSE abort event); any other error becomes an SSE error event instead of a second HTTP
/// response written into the stream.
fn fail(c: &mut TcpStream, err: anyhow::Error, head_out: bool, done: Done) -> anyhow::Result<Done> {
    if head_out && crate::serve::is_cancelled(&err).is_none() {
        let ev = json!({"error": {"message": format!("{err:#}"), "type": "server_error"}});
        let _ = write!(c, "data: {ev}\n\n");
        return Ok(Done { finish: "error", ..done });
    }
    crate::serve::own_stopped(c, err, head_out, done)
}

/// Open an EXL3 Qwen4 checkpoint and return the `serve::Own` chat handler. `sampler` carries the server's
/// sampling flags; each request's fields override them. `thinking_budget` is the server's `--thinking-budget`
/// default; a request's `thinking_budget` overrides it.
#[allow(clippy::too_many_arguments)]
pub fn serve<'a>(
    root: &Path,
    tok: &'a Tokenizer,
    name: &'a str,
    kind: crate::exl3::Exl3BackendKind,
    gpu: Option<Arc<crate::cuda::Gpu>>,
    sampler: Sampler,
    seed: Option<u64>,
    think_default: bool,
    preserve_default: bool,
    thinking_budget: usize,
    max_ctx: usize,
) -> anyhow::Result<Own<'a>> {
    let mut m = Exl3Qwen4::open(root, kind, gpu)
        .with_context(|| format!("opening EXL3 Qwen4 checkpoint {}", root.display()))?;
    let max_ctx = max_ctx.min(m.cfg.max_position_embeddings);
    let eos = tok.eos_ids();
    Ok(Box::new(move |c: &mut TcpStream, q: &ChatRequest, cancel: &crate::cancel::CancellationToken| {
        let tpl0 = Template::Qwen4 { effort: None };
        let (tpl, think) = tpl0.with_effort(q.reasoning_effort.as_deref(), q.think.or(Some(think_default)));
        let think = think.unwrap_or(think_default);
        let preserve = q.preserve_thinking.unwrap_or(preserve_default);
        let prompt = tpl.render(&q.messages, &q.tools, think, preserve, true);
        let ids = tok.encode(&prompt).context("cannot encode prompt")?;
        anyhow::ensure!(!ids.is_empty(), "cannot encode prompt");
        anyhow::ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
        let mut smp = sampler.clone();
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
            smp.dry_breakers = crate::ops::dry_breakers(tok, name);
        }
        smp.tool_tags = tok.token_id("<tool_call>").zip(tok.token_id("</tool_call>")).map(|(a, b)| (a as usize, b as usize));
        smp.rng = crate::ops::seed(q.seed.or(seed));
        smp.limit = crate::grammar::Constraint::new(q, tok)?;
        if think && let (Some(c), Some(close)) = (smp.limit.as_mut(), tok.token_id("</think>")) {
            c.after_think(close);
        }
        let base_temp = smp.temp;
        let mut in_think = think;
        let mut saw_close = !think;
        smp.temp = smp.phase_temp(in_think, base_temp);
        let budget = q.thinking_budget.unwrap_or(thinking_budget);

        let t = std::time::Instant::now();
        let keep = if m.tokens().len() < ids.len() && ids.starts_with(m.tokens()) {
            m.tokens().len()
        } else {
            m.reset();
            0
        };
        let head_out = crate::serve::own_head(c, q);
        let logits = match crate::serve::alive_prompt(c, q, name, ids.len(), || {
            crate::term::reused(keep);
            m.prefill_cancel(&ids[keep..], cancel)
        }) {
            Ok(x) => x,
            Err(err) => {
                let d = Done { prompt: ids.len(), cached: keep, completion: 0, prefill_s: t.elapsed().as_secs_f64(), finish: "cancelled", drafts: None };
                return fail(c, err, head_out, d);
            }
        };
        let prefill_s = t.elapsed().as_secs_f64();
        let n = q.max_tokens.unwrap_or(usize::MAX).min(max_ctx - ids.len());
        let chunk = |d: serde_json::Value, fin: Option<&str>| {
            json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]})
        };
        let tools = q.tool_calls && !q.tools.is_empty();
        let mut hold = Hold::new(tools, q.stop.clone()).tagged(tpl.call_tag());
        let mut think_state = Think::new(think);
        let mut out: Vec<u32> = Vec::new();
        let mut start = 0usize;
        let mut stopped = false;
        let mut write_failed = false;
        let mut alive = std::time::Instant::now();
        let mut logits = logits;
        let mut cancelled_err: Option<anyhow::Error> = None;
        let mut forced: std::collections::VecDeque<u32> = Default::default();

        while out.len() < n {
            if let Err(e) = cancel.check(crate::cancel::Boundary::Token) {
                cancelled_err = Some(e);
                break;
            }
            let (next, is_forced) = if let Some(ct) = forced.pop_front() {
                (ct, true)
            } else {
                smp.temp = smp.phase_temp(in_think, base_temp);
                match smp.pick(&logits) {
                    Ok(i) => (i as u32, false),
                    Err(e) => {
                        m.reset();
                        let d = Done { prompt: ids.len(), cached: keep, completion: out.len(), prefill_s, finish: "error", drafts: None };
                        return fail(c, e, head_out, d);
                    }
                }
            };
            if !is_forced && eos.contains(&next) {
                stopped = true;
                break;
            }
            out.push(next);
            crate::term::decoded(1);
            let s = tok.decode(&out[start..]).unwrap_or_default();
            if !s.ends_with('\u{FFFD}') && !s.is_empty() {
                start = out.len();
                let piece = hold.push(&s);
                if q.stream {
                    if !piece.is_empty() {
                        let (r, a) = think_state.feed(piece);
                        if !r.is_empty() && write!(c, "data: {}\n\n", chunk(json!({"reasoning_content": r}), None)).is_err() {
                            write_failed = true;
                        }
                        if !a.is_empty() && write!(c, "data: {}\n\n", chunk(json!({"content": a}), None)).is_err() {
                            write_failed = true;
                        }
                    } else if !crate::serve::held(c, &mut alive) {
                        write_failed = true;
                    }
                }
                if think && in_think && hold.text.contains("</think>") {
                    in_think = false;
                    saw_close = true;
                    smp.temp = smp.phase_temp(false, base_temp);
                }
                if hold.stopped || write_failed {
                    stopped = hold.stopped;
                    break;
                }
            }
            if out.len() < n {
                logits = match m.step(next, cancel) {
                    Ok(l) => l,
                    Err(e) => {
                        if crate::serve::is_cancelled(&e).is_some() {
                            cancelled_err = Some(e);
                            break;
                        }
                        m.reset();
                        let d = Done { prompt: ids.len(), cached: keep, completion: out.len(), prefill_s, finish: "error", drafts: None };
                        return fail(c, e, head_out, d);
                    }
                };
            }
            // `--thinking-budget`: once the budget is spent inside the open think block, force the template's
            // closing tag into the sequence and continue from the answer side. Qwen4 closes with bare `</think>`.
            if budget > 0 && in_think && !saw_close && out.len() >= budget && out.len() < n && forced.is_empty() {
                let mut close_ids = tok.encode("</think>")?;
                close_ids.truncate(n - out.len());
                if !close_ids.is_empty() {
                    if let Some(c) = smp.limit.as_mut() {
                        for &ct in &close_ids {
                            if !c.waiting() { break; }
                            c.accept(ct);
                        }
                    }
                    forced.extend(close_ids);
                    in_think = false;
                    saw_close = true;
                    smp.temp = smp.phase_temp(false, base_temp);
                }
            }
        }
        if write_failed {
            m.reset();
        }
        if let Some(err) = cancelled_err {
            m.reset();
            let d = Done { prompt: ids.len(), cached: keep, completion: out.len(), prefill_s, finish: "cancelled", drafts: None };
            return fail(c, err, head_out, d);
        }
        if cancel.cancelled() {
            m.reset();
            let err = crate::serve::cancelled(cancel, crate::cancel::Boundary::Token);
            let d = Done { prompt: ids.len(), cached: keep, completion: out.len(), prefill_s, finish: "cancelled", drafts: None };
            return fail(c, err, head_out, d);
        }
        let calls = if tools {
            tpl.parse_calls(&hold.text, &q.tools).or_else(|| {
                (stopped || hold.stopped).then(|| tpl.finished_calls(&hold.text, &q.tools)).flatten()
            })
        } else {
            None
        };
        let done = if calls.is_some() { "tool_calls" } else if stopped || hold.stopped { "stop" } else { "length" };
        let calls_json = |(content, calls): &(String, Vec<(String, String)>), stream: bool| {
            let c: Vec<_> = calls
                .iter()
                .enumerate()
                .map(|(k, (f, a))| {
                    let mut c = json!({"id": format!("call_{k}"), "type": "function", "function": {"name": f, "arguments": a}});
                    if stream {
                        c["index"] = k.into();
                    }
                    c
                })
                .collect();
            if stream {
                json!({"tool_calls": c})
            } else {
                let mut th = Think::new(think);
                let (mut r, mut a) = th.feed(content);
                let (r2, a2) = th.finish();
                r += &r2;
                a += &a2;
                let mut m = json!({"role": "assistant", "content": if a.is_empty() { None } else { Some(a) }, "tool_calls": c});
                if !r.is_empty() {
                    m["reasoning_content"] = r.into();
                }
                m
            }
        };
        let d = Done { prompt: ids.len(), cached: keep, completion: out.len(), prefill_s, finish: done, drafts: None };
        let timings = d.timings(t);
        let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(), "prompt_tokens_details": {"cached_tokens": keep}});
        if q.stream {
            if calls.is_none() {
                let rest = hold.rest();
                if !rest.is_empty() {
                    let (r, a) = think_state.feed(rest);
                    if !r.is_empty() {
                        let _ = write!(c, "data: {}\n\n", chunk(json!({"reasoning_content": r}), None));
                    }
                    if !a.is_empty() {
                        let _ = write!(c, "data: {}\n\n", chunk(json!({"content": a}), None));
                    }
                }
                let (r, a) = think_state.finish();
                if !r.is_empty() {
                    let _ = write!(c, "data: {}\n\n", chunk(json!({"reasoning_content": r}), None));
                }
                if !a.is_empty() {
                    let _ = write!(c, "data: {}\n\n", chunk(json!({"content": a}), None));
                }
            } else {
                let (r, a) = think_state.finish();
                if !r.is_empty() {
                    let _ = write!(c, "data: {}\n\n", chunk(json!({"reasoning_content": r}), None));
                }
                if !a.is_empty() {
                    let _ = write!(c, "data: {}\n\n", chunk(json!({"content": a}), None));
                }
                if let Some(x) = &calls {
                    let _ = write!(c, "data: {}\n\n", chunk(calls_json(x, true), None));
                }
            }
            let mut last = chunk(json!({}), Some(done));
            last["usage"] = usage.clone();
            last["timings"] = timings;
            let _ = write!(c, "data: {last}\n\n");
            if q.include_usage {
                let _ = write!(c, "data: {}\n\n", json!({"object": "chat.completion.chunk", "model": name, "choices": [], "usage": usage}));
            }
            let _ = write!(c, "data: [DONE]\n\n");
        } else {
            let message = match &calls {
                Some(x) => calls_json(x, false),
                None => {
                    let mut th = Think::new(think);
                    let (mut r, mut a) = th.feed(&hold.text);
                    let (r2, a2) = th.finish();
                    r += &r2;
                    a += &a2;
                    if r.is_empty() {
                        json!({"role": "assistant", "content": a})
                    } else {
                        json!({"role": "assistant", "content": a, "reasoning_content": r})
                    }
                }
            };
            let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": done}],
                "usage": usage, "timings": timings});
            crate::serve::send(c, "200 OK", "application/json", &b.to_string());
        }
        Ok(d)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_think_budget_closes_with_bare_tag() {
        // Qwen4's rendered history has `<think>...</think>` with no newlines around the tag, so the forced close
        // must be the bare tag.
        assert!(!Template::Qwen4 { effort: None }.think_close_newlines());
        assert_eq!(Template::Qwen4 { effort: None }.call_tag(), "<tool_call>");
    }
}
