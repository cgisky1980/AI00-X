//! The text half of an audio model: `Model` (CPU) or `GpuModel` (GPU), driven by precomputed input embeddings and
//! returning both the logits and the last hidden state after `output_norm` (the embedding llama.cpp exposes for TTS).

use crate::config::ModelConfig;
use crate::gguf::Gguf;
use crate::gpu_model::GpuModel;
use crate::model::{Model, State};
use anyhow::{Context, Result};

pub struct TextLlm {
    model: &'static Model<'static>,
    mode: Mode,
    out_norm: Vec<f32>,
    pub cfg: ModelConfig,
}

enum Mode {
    Cpu(Box<State>),
    Gpu(Box<GpuModel<'static>>),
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
        Ok(Self { model, mode, out_norm, cfg })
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
}
