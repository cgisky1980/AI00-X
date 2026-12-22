//! The text half of an audio model: `Model` (CPU) or `GpuModel` (GPU), driven by precomputed input embeddings and
//! returning both the logits and the last hidden state after `output_norm` (the embedding llama.cpp exposes for TTS).

use crate::backend::{Backend, Buf, GpuTensor};
use crate::config::ModelConfig;
use crate::gguf::Gguf;
use crate::gpu_model::{GpuModel, GpuSampler, SampleCfg};
use crate::model::{Model, State};
use crate::ops::Sampler;
use anyhow::{Context, Result};

pub struct TextLlm {
    model: &'static Model<'static>,
    mode: Mode,
    out_norm: Vec<f32>,
    pub cfg: ModelConfig,
    /// Device copy of `token_embd.weight`, uploaded lazily by `token_embed_dev`.
    tok_emb_dev: Option<GpuTensor>,
}

enum Mode {
    Cpu(Box<State>),
    Gpu(Box<GpuModel<'static>>),
}

/// Where audio tokens are sampled: on the device from logits that never leave VRAM (CUDA), or on the CPU from
/// downloaded logits. Both paths sample the same candidate window (`0..n` plus optional `extra`) and keep the same
/// penalty history / RNG semantics.
pub struct AudioSampler {
    base: usize,
    n: usize,
    extra: i32,
    kind: SamplerKind,
}

enum SamplerKind {
    Gpu { dev: GpuSampler, cfg: SampleCfg },
    Cpu(Sampler),
}

impl AudioSampler {
    /// Candidates are token ids `0..n` (logit at `logits[base + id]`) plus `extra` when >= 0.
    pub fn set_window(&mut self, base: usize, n: usize, extra: i32) {
        self.base = base;
        self.n = n;
        self.extra = extra;
    }

    fn is_gpu(&self) -> bool {
        matches!(self.kind, SamplerKind::Gpu { .. })
    }

    /// Sample on the device from the model's current logits row.
    fn sample_gpu(&mut self, g: &GpuModel, base: usize, n: usize, extra: i32) -> Result<u32> {
        match &mut self.kind {
            SamplerKind::Gpu { dev, cfg } => g.sample_gpu(dev, cfg, base, n, extra),
            SamplerKind::Cpu(_) => anyhow::bail!("sample_gpu called on a CPU sampler"),
        }
    }

    /// Sample on the CPU from a downloaded logits row.
    fn pick_cpu(&mut self, logits: &[f32]) -> Result<u32> {
        let mut cand = Vec::with_capacity(self.n + usize::from(self.extra >= 0));
        cand.extend_from_slice(logits.get(self.base..self.base + self.n).context("sampler window out of range")?);
        if self.extra >= 0 {
            cand.push(*logits.get(self.base + self.extra as usize).context("sampler extra out of range")?);
        }
        let idx = match &mut self.kind {
            SamplerKind::Cpu(smp) => smp.pick_mut(&mut cand)?,
            SamplerKind::Gpu { .. } => anyhow::bail!("pick_cpu called on a GPU sampler"),
        };
        Ok(if idx < self.n { idx as u32 } else { self.extra as u32 })
    }
}

impl TextLlm {
    /// Load `g` as a CPU `Model` (fast matvec) and, when `gpu`, also onto GPU device 0 with a `gpu` context;
    /// a GPU load failure falls back to the CPU path with a log line.
    pub fn load(g: &'static Gguf, gpu: bool, ctx: usize, chunk: usize) -> Result<Self> {
        let model: &'static Model<'static> = Box::leak(Box::new(Model::load_with_matvec(g, None, &[], true)?));
        let cfg = model.cfg.clone();
        let out_norm = model.w.get("output_norm.weight").context("output_norm.weight")?.to_f32();
        let mode = if gpu {
            match Self::gpu_mode(model, ctx, chunk) {
                Ok(m) => m,
                Err(e) => {
                    crate::say!("audio: GPU load failed ({e:#}); using the CPU path");
                    Mode::Cpu(Box::new(State::new(&model.cfg)))
                }
            }
        } else {
            Mode::Cpu(Box::new(State::new(&model.cfg)))
        };
        Ok(Self { model, mode, out_norm, cfg, tok_emb_dev: None })
    }

    fn gpu_mode(model: &'static Model<'static>, ctx: usize, chunk: usize) -> Result<Mode> {
        let be = crate::backend::open(None, 0).context("opening GPU device 0")?;
        let types = crate::gpu_model::gpu_weight_types(model.w.g);
        be.preflight(&types, false).context("GPU preflight")?;
        let g = GpuModel::load(model, be, ctx, chunk, 0, 0).context("GpuModel::load")?;
        Ok(Mode::Gpu(Box::new(g)))
    }

    pub fn is_gpu(&self) -> bool {
        matches!(self.mode, Mode::Gpu(_))
    }

    pub fn n_embd(&self) -> usize {
        self.cfg.n_embd
    }

    pub fn n_vocab(&self) -> usize {
        self.cfg.n_vocab
    }

    pub fn embed_token(&self, id: u32) -> Vec<f32> {
        self.model.embed(id)
    }

    pub fn reset(&mut self) -> Result<()> {
        match &mut self.mode {
            Mode::Cpu(st) => {
                **st = State::new(&self.cfg);
                Ok(())
            }
            Mode::Gpu(g) => g.reset().context("GpuModel::reset"),
        }
    }

    fn pos(&self) -> usize {
        match &self.mode {
            Mode::Cpu(st) => st.pos,
            Mode::Gpu(g) => g.slot_position(0),
        }
    }

    fn normed(&self, x: &[f32]) -> Vec<f32> {
        let mut h = vec![0f32; self.cfg.n_embd];
        crate::ops::rms_norm(&x[..self.cfg.n_embd], &self.out_norm, self.cfg.eps, &mut h);
        h
    }

    /// Feed `embs` (one row per token) with placeholder token ids `ids` from the current position; returns the
    /// logits after the last row and its hidden state after `output_norm`.
    pub fn prefill_embeds(&mut self, embs: &[Vec<f32>], ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        anyhow::ensure!(embs.len() == ids.len() && !embs.is_empty(), "prefill_embeds: bad input");
        match &mut self.mode {
            Mode::Cpu(st) => {
                let cfg_n = self.cfg.n_embd;
                let mut logits = Vec::new();
                let mut hidden = Vec::new();
                for (e, &id) in embs.iter().zip(ids) {
                    anyhow::ensure!(e.len() == cfg_n, "embedding width {} != {cfg_n}", e.len());
                    let p = st.pos as i32;
                    let (l, h) = self.model.step_embed_h(st, e.clone(), [p, p, p, 0], id);
                    logits = l;
                    hidden = h;
                }
                Ok((logits, self.normed(&hidden)))
            }
            Mode::Gpu(g) => {
                let base = g.slot_position(0) as i32;
                let pos: Vec<[i32; 4]> = (0..embs.len()).map(|i| [base + i as i32, base + i as i32, base + i as i32, 0]).collect();
                let (logits, hidden) = g.prefill_embeds_io(embs, &pos, ids)?;
                Ok((logits, hidden))
            }
        }
    }

    /// Feed one embedding at the current position; returns logits and the hidden state after `output_norm`.
    pub fn step_embed(&mut self, x: &[f32], id: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        let cfg_n = self.cfg.n_embd;
        anyhow::ensure!(x.len() == cfg_n, "embedding width {} != {cfg_n}", x.len());
        match &mut self.mode {
            Mode::Cpu(st) => {
                let p = st.pos as i32;
                let (logits, hidden) = self.model.step_embed_h(st, x.to_vec(), [p, p, p, 0], id);
                Ok((logits, self.normed(&hidden)))
            }
            Mode::Gpu(g) => {
                let p = g.slot_position(0) as i32;
                g.step_embed_io(x, [p, p, p, 0], id)
            }
        }
    }

    pub fn position(&self) -> usize {
        self.pos()
    }

    /// Whether device sampling is available: GPU forward on a backend with the sampling kernels (CUDA).
    pub fn gpu_sampling(&self) -> bool {
        matches!(&self.mode, Mode::Gpu(g) if g.gpu_sampling())
    }

    /// Whether audio sampling actually runs on the device (kernels available and not forced to CPU by
    /// `STRATA_AUDIO_CPU_SAMPLE=1`).
    pub fn sampling_on_gpu(&self) -> bool {
        self.gpu_sampling() && std::env::var_os("STRATA_AUDIO_CPU_SAMPLE").is_none_or(|v| v == "0")
    }

    /// Build the sampler for one audio token stream from its `Sampler` configuration. The device sampler is used
    /// when available (`STRATA_AUDIO_CPU_SAMPLE=1` forces the CPU path for A/B checks).
    pub fn audio_sampler(&self, smp: Sampler, base: usize, n: usize, extra: i32) -> Result<AudioSampler> {
        if let (true, Mode::Gpu(g)) = (self.sampling_on_gpu(), &self.mode) {
            let dev = g.new_gpu_sampler(smp.rng)?;
            let cfg = SampleCfg::from_sampler(&smp);
            return Ok(AudioSampler { base, n, extra, kind: SamplerKind::Gpu { dev, cfg } });
        }
        Ok(AudioSampler { base, n, extra, kind: SamplerKind::Cpu(smp) })
    }

    /// Feed `embs` (`ids` placeholders) and sample the next token with `sampler`. Returns the token and, when
    /// `want_hidden`, the hidden state after output_norm (empty otherwise).
    pub fn prefill_embeds_next(&mut self, embs: &[Vec<f32>], ids: &[u32], sampler: &mut AudioSampler, want_hidden: bool) -> Result<(u32, Vec<f32>)> {
        anyhow::ensure!(embs.len() == ids.len() && !embs.is_empty(), "prefill_embeds: bad input");
        let (base, n, extra) = (sampler.base, sampler.n, sampler.extra);
        match &mut self.mode {
            Mode::Cpu(st) => {
                let cfg_n = self.cfg.n_embd;
                let mut logits = Vec::new();
                let mut hidden = Vec::new();
                for (e, &id) in embs.iter().zip(ids) {
                    anyhow::ensure!(e.len() == cfg_n, "embedding width {} != {cfg_n}", e.len());
                    let p = st.pos as i32;
                    let (l, h) = self.model.step_embed_h(st, e.clone(), [p, p, p, 0], id);
                    logits = l;
                    hidden = h;
                }
                let hidden = if want_hidden { self.normed(&hidden) } else { Vec::new() };
                let tok = sampler.pick_cpu(&logits)?;
                Ok((tok, hidden))
            }
            Mode::Gpu(g) => {
                let p0 = g.slot_position(0) as i32;
                let pos: Vec<[i32; 4]> = (0..embs.len()).map(|i| [p0 + i as i32, p0 + i as i32, p0 + i as i32, 0]).collect();
                if sampler.is_gpu() {
                    g.prefill_embeds_run(embs, &pos, ids)?;
                    let tok = sampler.sample_gpu(g, base, n, extra)?;
                    let hidden = if want_hidden { g.hidden_normed()? } else { Vec::new() };
                    Ok((tok, hidden))
                } else {
                    let (logits, hidden) = g.prefill_embeds_io(embs, &pos, ids)?;
                    let tok = sampler.pick_cpu(&logits)?;
                    Ok((tok, if want_hidden { hidden } else { Vec::new() }))
                }
            }
        }
    }

    /// Feed one embedding `x` (placeholder `id`) and sample the next token with `sampler`.
    pub fn step_embed_next(&mut self, x: &[f32], id: u32, sampler: &mut AudioSampler, want_hidden: bool) -> Result<(u32, Vec<f32>)> {
        let cfg_n = self.cfg.n_embd;
        anyhow::ensure!(x.len() == cfg_n, "embedding width {} != {cfg_n}", x.len());
        let (base, n, extra) = (sampler.base, sampler.n, sampler.extra);
        match &mut self.mode {
            Mode::Cpu(st) => {
                let p = st.pos as i32;
                let (logits, hidden) = self.model.step_embed_h(st, x.to_vec(), [p, p, p, 0], id);
                let hidden = if want_hidden { self.normed(&hidden) } else { Vec::new() };
                let tok = sampler.pick_cpu(&logits)?;
                Ok((tok, hidden))
            }
            Mode::Gpu(g) => {
                let p = g.slot_position(0) as i32;
                if sampler.is_gpu() {
                    g.step_embed_run(x, [p, p, p, 0], id)?;
                    let tok = sampler.sample_gpu(g, base, n, extra)?;
                    let hidden = if want_hidden { g.hidden_normed()? } else { Vec::new() };
                    Ok((tok, hidden))
                } else {
                    let (logits, hidden) = g.step_embed_io(x, [p, p, p, 0], id)?;
                    let tok = sampler.pick_cpu(&logits)?;
                    Ok((tok, if want_hidden { hidden } else { Vec::new() }))
                }
            }
        }
    }

    /// Whether embeddings can stay on the device for this model (GPU forward, device sampling kernels, no PLE or
    /// hyper-connection stacks).
    pub fn device_embeds_ok(&self) -> bool {
        self.sampling_on_gpu() && matches!(&self.mode, Mode::Gpu(g) if g.dev_embeds_ok())
    }

    /// Allocate a device buffer on this model's backend (`None` on the CPU path).
    pub fn alloc_dev(&self, bytes: usize) -> Result<Option<Buf>> {
        match &self.mode {
            Mode::Gpu(g) => Ok(Some(g.gpu.alloc(bytes)?)),
            Mode::Cpu(_) => Ok(None),
        }
    }

    /// The model's backend for device-side helpers (audio assets and hidden state); `None` on the CPU path.
    pub fn gpu_backend(&self) -> Option<&dyn Backend> {
        match &self.mode {
            Mode::Gpu(g) => Some(&*g.gpu),
            Mode::Cpu(_) => None,
        }
    }

    /// The output_norm weights (for `hidden_normed_into`).
    pub fn out_norm(&self) -> &[f32] {
        &self.out_norm
    }

    fn ensure_tok_emb_dev(&mut self) -> Result<()> {
        if self.tok_emb_dev.is_some() { return Ok(()); }
        let Mode::Gpu(g) = &self.mode else { anyhow::bail!("token_embed_dev: CPU model"); };
        let t = super::tensor(self.model.w.g, "token_embd.weight")?;
        anyhow::ensure!(t.cols == self.cfg.n_embd, "token_embd.weight: cols {} != {}", t.cols, self.cfg.n_embd);
        let gt = g.gpu.upload(&t).context("upload token_embd.weight")?;
        self.tok_emb_dev = Some(gt);
        Ok(())
    }

    /// Upload `token_embd.weight` now instead of lazily inside the first `token_embed_dev`.
    pub fn preload_token_emb(&mut self) -> Result<()> {
        self.ensure_tok_emb_dev()
    }

    /// Copy the embedding row of `token` into device buffer `dst` at byte offset `off` (no host transfer).
    pub fn token_embed_dev(&mut self, token: u32, dst: &Buf, off: usize) -> Result<()> {
        self.ensure_tok_emb_dev()?;
        let ne = self.cfg.n_embd;
        anyhow::ensure!(dst.len() >= off + ne * 4, "token_embed_dev: destination too small");
        let row = (token as usize).min(self.cfg.n_vocab.saturating_sub(1));
        let gt = self.tok_emb_dev.as_ref().unwrap();
        anyhow::ensure!(row < gt.rows, "token_embed_dev: token {token} out of range");
        let view = gt.row_view(row);
        if let Mode::Gpu(g) = &self.mode {
            g.gpu.dequant(&view, 1, dst.addr() + off as u64)?;
        }
        Ok(())
    }

    /// `hidden_normed` computed on the device into `dst` (the model's last hidden state times `norm_w`).
    pub fn hidden_normed_into(&self, norm_w: &Buf, dst: &Buf) -> Result<()> {
        match &self.mode {
            Mode::Gpu(g) => g.hidden_normed_into(norm_w, dst),
            Mode::Cpu(_) => anyhow::bail!("hidden_normed_into on CPU model"),
        }
    }

    /// Restrict the model's output head to `n` rows chosen per step (`set_head_slice`) instead of the full vocab.
    pub fn enable_head_slice(&mut self, n: usize) -> Result<()> {
        match &mut self.mode {
            Mode::Gpu(g) => g.enable_head_slice(n),
            Mode::Cpu(_) => anyhow::bail!("enable_head_slice on CPU model"),
        }
    }

    /// Whether the output head uses a per-step row slice.
    pub fn head_sliced(&self) -> bool {
        matches!(&self.mode, Mode::Gpu(g) if g.has_head_slice())
    }

    /// Select rows `base .. base + n` of the output head for the next forward(s); the logits then start at offset 0.
    pub fn set_head_slice(&mut self, base: usize) -> Result<()> {
        if let Mode::Gpu(g) = &self.mode {
            g.set_head_ids(base)?;
        }
        Ok(())
    }

    /// Prefill from embeddings already in device memory (`emb`, rows at byte offset `off`) and sample the next token.
    pub fn prefill_embeds_dev_next(&mut self, emb: &Buf, off: usize, ids: &[u32], sampler: &mut AudioSampler, want_hidden: bool) -> Result<(u32, Vec<f32>)> {
        anyhow::ensure!(!ids.is_empty(), "prefill_embeds_dev: no tokens");
        let (base, n, extra) = (sampler.base, sampler.n, sampler.extra);
        match &mut self.mode {
            Mode::Cpu(_) => anyhow::bail!("prefill_embeds_dev_next on CPU model"),
            Mode::Gpu(g) => {
                anyhow::ensure!(sampler.is_gpu(), "prefill_embeds_dev_next needs a GPU sampler");
                let p0 = g.slot_position(0) as i32;
                let pos: Vec<[i32; 4]> = (0..ids.len()).map(|i| [p0 + i as i32, p0 + i as i32, p0 + i as i32, 0]).collect();
                g.prefill_embeds_dev(emb, off, &pos, ids)?;
                let tok = sampler.sample_gpu(g, base, n, extra)?;
                let hidden = if want_hidden { g.hidden_normed()? } else { Vec::new() };
                Ok((tok, hidden))
            }
        }
    }

    /// Two device embedding rows (`emb` at byte offset `off`, contiguous) in one decode forward, sampling the next
    /// token from the second row's logits slice (caller sets the sampler window base to the slice length).
    pub fn step_embed_dev2_next(&mut self, emb: &Buf, off: usize, sampler: &mut AudioSampler, want_hidden: bool) -> Result<(u32, Vec<f32>)> {
        anyhow::ensure!(!want_hidden, "step_embed_dev2_next: hidden state of the second row is not exposed");
        let (base, n, extra) = (sampler.base, sampler.n, sampler.extra);
        match &mut self.mode {
            Mode::Cpu(_) => anyhow::bail!("step_embed_dev2_next on CPU model"),
            Mode::Gpu(g) => {
                anyhow::ensure!(sampler.is_gpu(), "step_embed_dev2_next needs a GPU sampler");
                g.step_embed_dev2_run(emb, off)?;
                let tok = sampler.sample_gpu(g, base, n, extra)?;
                Ok((tok, Vec::new()))
            }
        }
    }

    /// Queue the two-row device-embedding forward (positions pos, pos+1) without sampling; the sliced head writes
    /// row 1's logits at float offset `slice_len`.
    pub fn forward_dev2(&mut self, emb: &Buf, off: usize) -> Result<()> {
        match &mut self.mode {
            Mode::Cpu(_) => anyhow::bail!("forward_dev2 on CPU model"),
            Mode::Gpu(g) => g.step_embed_dev2_run(emb, off),
        }
    }

    /// Queue one embedding-input forward step from device memory without sampling (async chain).
    pub fn forward_dev_step(&mut self, emb: &Buf, off: usize, id: u32) -> Result<()> {
        match &mut self.mode {
            Mode::Cpu(_) => anyhow::bail!("forward_dev_step on CPU model"),
            Mode::Gpu(g) => {
                let p = g.slot_position(0) as i32;
                g.step_embed_dev_run(emb, off, [p, p, p, 0], id)
            }
        }
    }

    /// Queue a device sample from the current logits window into `out` at byte offset `out_off`; no host wait.
    pub fn sample_dev_into(&mut self, sampler: &mut AudioSampler, base: usize, n: usize, extra: i32, out: &Buf, out_off: usize) -> Result<()> {
        anyhow::ensure!(out_off + 4 <= out.len(), "sample_dev_into: destination too small");
        let addr = out.addr() + out_off as u64;
        let (base, n, extra) = (base, n, extra);
        match &mut self.mode {
            Mode::Cpu(_) => anyhow::bail!("sample_dev_into on CPU model"),
            Mode::Gpu(g) => match &mut sampler.kind {
                SamplerKind::Gpu { dev, cfg } => g.launch_sample_at(dev, cfg, base, n, extra, addr),
                SamplerKind::Cpu(_) => anyhow::bail!("sample_dev_into needs a GPU sampler"),
            },
        }
    }

    /// One embedding-input step from a device embedding row (`emb` at byte offset `off`), then sample the next token.
    pub fn step_embed_dev_next(&mut self, emb: &Buf, off: usize, id: u32, sampler: &mut AudioSampler, want_hidden: bool) -> Result<(u32, Vec<f32>)> {
        let (base, n, extra) = (sampler.base, sampler.n, sampler.extra);
        match &mut self.mode {
            Mode::Cpu(_) => anyhow::bail!("step_embed_dev_next on CPU model"),
            Mode::Gpu(g) => {
                anyhow::ensure!(sampler.is_gpu(), "step_embed_dev_next needs a GPU sampler");
                let p = g.slot_position(0) as i32;
                g.step_embed_dev_run(emb, off, [p, p, p, 0], id)?;
                let tok = sampler.sample_gpu(g, base, n, extra)?;
                let hidden = if want_hidden { g.hidden_normed()? } else { Vec::new() };
                Ok((tok, hidden))
            }
        }
    }
}
