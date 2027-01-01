//! The MiniMax-H3 denoiser for text-to-video.
//!
//! The structure follows the diffusers `MiniMaxH3Transformer3DModel` (Apache-2.0, Copyright 2025
//! The MiniMax Team and The HuggingFace Team): one packed sequence of text, audio and video rows,
//! full self-attention over it, AdaLN modulation chosen per row by (timestep, modality), and one
//! output head per modality. The weights are the pruned INT8 ConvRot checkpoint. Its tensor names
//! and its time-conditioning table differ from diffusers, so the loader maps them onto this
//! structure and keeps the table as stored.

use std::path::Path;

use candle_core::{DType, Device, Module, Result, Tensor, D};
use krea2::attention::attention;
use krea2::laps::note;
use krea2::linear::Linear;
use krea2::lora;
use krea2::stack::{self, Stack};
use krea2::weights::Weights;

pub const LAYERS: usize = 50;
pub const LATENTS: usize = 24;
pub const AUDIO_LATENTS: usize = 32;
const HIDDEN: usize = 5376;
const REFINER_LAYERS: usize = 2;
const HEADS: usize = 56;
const HEAD_DIM: usize = 128;
const ROTARY_PAIRS: usize = 48;
const EPS: f64 = 1e-5;
const MAX_SCORES: usize = 1 << 27;
const PATCH: usize = 2;
/// Modulation rows per time index: video or vision text, word text, audio.
const MODALITIES: usize = 3;
const TIME_VIDEO: usize = 0;
const TIME_AUDIO: usize = 1;
const TAG_WORD: usize = 1;
const TAG_AUDIO: usize = 2;
/// Pixel frames per latent token along time: the first token covers one, the rest four, in
/// units of 5/3 of a frame.
const FRAME_RESCALE: f64 = 5.0 / 3.0;
const FRAME_PER_TOKEN: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
/// Conditioning rows are shown to the model as nearly clean, at a timestep just below 1.
const VISUAL_COND_TIMESTEP: f32 = 0.999;
/// Held-clean audio rows (LongTake anchor) are shown as fully clean, as H3's masked hold does.
const AUDIO_COND_TIMESTEP: f32 = 1.0;

/// An encoded keyframe picture: one latent frame of `[24, 1, H/16, W/16]`, normalised with the
/// video VAE's `latents_mean` and `latents_std`.
pub struct Keyframe<'a> {
    /// Pixel frame it stands for: 0 for the first frame, `frame_count - 1` for the last.
    pub frame_index: usize,
    pub latent: &'a Tensor,
}

/// A reference picture for Ref2VA (the identity references): one latent frame `[24, 1, h, w]`
/// from the video VAE encoder, at the reference's own resolution. It rides before the target
/// streams as `ref_img` rows, shown to the model at the conditioning timestep.
pub struct Reference<'a> {
    pub latent: &'a Tensor,
}

/// Rows of the second dimension to work on at once: about 4 million numbers a chunk, so the
/// working tensors of a long clip stay small instead of several gigabytes.
fn chunk_rows(dims: &[usize]) -> usize {
    let per: usize = dims.get(2..).map_or(1, |d| d.iter().product::<usize>()).max(1);
    (4_000_000 / per).max(1)
}

/// Runs `f` over the second dimension of `x` in chunks and joins the results. Every row is
/// independent, so the result is the same as working on all of it at once, with less memory
/// in between (a 15-second clip has about 42,000 rows).
fn in_chunks(x: &Tensor, mut f: impl FnMut(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    let dims = x.dims();
    if dims.len() < 2 {
        return f(x);
    }
    let n = dims[1];
    let step = chunk_rows(dims);
    if step >= n {
        return f(x);
    }
    let mut out = Vec::with_capacity(n.div_ceil(step));
    let mut start = 0;
    while start < n {
        let len = step.min(n - start);
        out.push(f(&x.narrow(1, start, len)?)?);
        start += len;
    }
    Tensor::cat(&out, 1)
}

fn rms(x: &Tensor, scale: &Tensor) -> Result<Tensor> {
    in_chunks(x, |part| {
        let t = part.to_dtype(DType::F32)?;
        let r = (t.sqr()?.mean_keepdim(D::Minus1)? + EPS)?.sqrt()?;
        t.broadcast_div(&r)?.broadcast_mul(scale)?.to_dtype(part.dtype())
    })
}

#[derive(Clone)]
struct Rms {
    scale: Tensor,
}

impl Rms {
    fn load(w: &mut Weights, name: &str, device: &Device) -> Result<Self> {
        Ok(Self { scale: w.take(&format!("{name}.weight"), DType::F32)?.to_device(device)? })
    }

    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        rms(x, &self.scale)
    }
}

/// The AdaLN projection of one block: the time features to `parts` vectors for each
/// `(time, modality)` row. A `Linear`, so that a LoRA fits it as it fits the other layers.
#[derive(Clone)]
struct Adaln {
    linear: Linear,
    parts: usize,
    modalities: usize,
}

impl Adaln {
    fn load(w: &mut Weights, name: &str, parts: usize, modalities: usize, device: &Device) -> Result<Self> {
        let weight = w.take(&format!("{name}.weight"), DType::F32)?.to_device(device)?;
        let bias = w.take(&format!("{name}.bias"), DType::F32)?.to_device(device)?;
        Ok(Self { linear: Linear::new(weight, Some(bias)), parts, modalities })
    }

    fn to_device(&self, d: &Device) -> Result<Self> {
        Ok(Self { linear: self.linear.to_device(d)?, parts: self.parts, modalities: self.modalities })
    }

    fn size(&self) -> usize {
        self.linear.size() + self.parts * self.modalities * HIDDEN * 4
    }

    /// `time`: `[times, dim]` -> `parts` tensors of `[times * modalities, HIDDEN]`.
    fn forward(&self, time: &Tensor) -> Result<Vec<Tensor>> {
        let n = time.dim(0)?;
        let y = self.linear.forward(&time.unsqueeze(0)?)?;
        y.reshape((n * self.modalities, self.parts * HIDDEN))?.chunk(self.parts, D::Minus1)
    }
}

/// The checkpoint's time-conditioning table, read as a piecewise-linear curve over `[0, 1]`.
/// Checkpoints come with different table sizes: 1025 x 8 (rank 8), or 4097 x 16 (rank 16,
/// as PinkCherry's finetunes are); the table's width is the AdaLN projection's input width.
struct TimeCurve {
    table: Vec<f32>,
    grid: usize,
    dim: usize,
}

impl TimeCurve {
    fn load(w: &mut Weights) -> Result<Self> {
        let t = w.take("adaln_t_table", DType::F32)?;
        let (grid, dim) = t.dims2()?;
        if grid < 2 || dim == 0 {
            candle_core::bail!("adaln_t_table is {grid} x {dim}, too small to be a curve")
        }
        Ok(Self { table: t.flatten_all()?.to_vec1::<f32>()?, grid, dim })
    }

    /// `[n, dim]` features for the given times, clamped to `[0, 1]`.
    fn at(&self, times: &[f32], device: &Device) -> Result<Tensor> {
        let last = self.grid - 1;
        let mut out = Vec::with_capacity(times.len() * self.dim);
        for &t in times {
            let pos = t.clamp(0.0, 1.0) * last as f32;
            let i0 = (pos.floor() as usize).min(last - 1);
            let frac = pos - i0 as f32;
            for k in 0..self.dim {
                let a = self.table[i0 * self.dim + k];
                let b = self.table[(i0 + 1) * self.dim + k];
                out.push(a + (b - a) * frac);
            }
        }
        Tensor::from_vec(out, (times.len(), self.dim), device)
    }
}

/// Rotary angles for the three position axes, 16 frequencies each. Every pair of channels
/// `(i, i + 48)` of the first 96 channels of a head is turned by the angle for row `i`.
struct Rope {
    cos: Tensor,
    sin: Tensor,
}

impl Rope {
    fn new(positions: &[[f64; 3]], inv_freq: &[f32], device: &Device) -> Result<Self> {
        let n = positions.len();
        let mut cos = Vec::with_capacity(n * ROTARY_PAIRS);
        let mut sin = Vec::with_capacity(n * ROTARY_PAIRS);
        for p in positions {
            for &axis in p {
                for &f in inv_freq {
                    let a = axis as f32 * f;
                    cos.push(a.cos());
                    sin.push(a.sin());
                }
            }
        }
        Ok(Self {
            cos: Tensor::from_vec(cos, (n, ROTARY_PAIRS), device)?,
            sin: Tensor::from_vec(sin, (n, ROTARY_PAIRS), device)?,
        })
    }

    /// `x`: `[1, heads, S, HEAD_DIM]`. Heads are taken a few at a time, so the f32 working
    /// tensors do not grow with the whole clip.
    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        in_chunks(x, |part| {
            let p = part.to_dtype(DType::F32)?;
            let a = p.narrow(3, 0, ROTARY_PAIRS)?;
            let b = p.narrow(3, ROTARY_PAIRS, ROTARY_PAIRS)?;
            let rot_a = (a.broadcast_mul(&self.cos)? - b.broadcast_mul(&self.sin)?)?;
            let rot_b = (b.broadcast_mul(&self.cos)? + a.broadcast_mul(&self.sin)?)?;
            let rest = p.narrow(3, 2 * ROTARY_PAIRS, HEAD_DIM - 2 * ROTARY_PAIRS)?;
            Tensor::cat(&[rot_a, rot_b, rest], 3)?.to_dtype(dt)
        })
    }
}

#[derive(Clone)]
struct Attention {
    qkv: Linear,
    out: Linear,
    q_norm: Tensor,
    k_norm: Tensor,
}

impl Attention {
    fn load(w: &mut Weights, name: &str, device: &Device, int8: bool) -> Result<Self> {
        let lin = |w: &mut Weights, n: String| -> Result<Linear> {
            if int8 {
                Linear::load(w, &n, device)
            } else {
                Ok(Linear::new(w.take(&n, DType::BF16)?.to_device(device)?, None))
            }
        };
        Ok(Self {
            qkv: lin(w, format!("{name}.attn.qkv_proj.weight"))?,
            out: lin(w, format!("{name}.attn.out_proj.weight"))?,
            q_norm: w.take(&format!("{name}.attn.q_norm.weight"), DType::F32)?.to_device(device)?,
            k_norm: w.take(&format!("{name}.attn.k_norm.weight"), DType::F32)?.to_device(device)?,
        })
    }

    fn to_device(&self, d: &Device) -> Result<Self> {
        Ok(Self {
            qkv: self.qkv.to_device(d)?,
            out: self.out.to_device(d)?,
            q_norm: self.q_norm.to_device(d)?,
            k_norm: self.k_norm.to_device(d)?,
        })
    }

    fn size(&self) -> usize {
        self.qkv.size() + self.out.size() + (self.q_norm.elem_count() + self.k_norm.elem_count()) * 4
    }

    /// `x`: `[1, S, HIDDEN]`. `rope` is `None` for the token refiner.
    fn forward(&self, x: &Tensor, rope: Option<&Rope>) -> Result<Tensor> {
        let (_, s, _) = x.dims3()?;
        let parts = self.qkv.forward(x)?.chunk(3, D::Minus1)?;
        let heads = |t: &Tensor| -> Result<Tensor> { t.reshape((1, s, HEADS, HEAD_DIM))?.transpose(1, 2)?.contiguous() };
        let mut q = rms(&heads(&parts[0])?, &self.q_norm)?;
        let mut k = rms(&heads(&parts[1])?, &self.k_norm)?;
        let v = heads(&parts[2])?;
        if let Some(rope) = rope {
            q = rope.apply(&q)?;
            k = rope.apply(&k)?;
        }
        let y = attention(&q, &k, &v, MAX_SCORES)?.reshape((1, s, HEADS * HEAD_DIM))?;
        self.out.forward(&y)
    }
}

#[derive(Clone)]
struct Mlp {
    fc1: Linear,
    fc2: Linear,
}

impl Mlp {
    fn load(w: &mut Weights, name: &str, device: &Device, int8: bool) -> Result<Self> {
        if int8 {
            Ok(Self {
                fc1: Linear::load(w, &format!("{name}.fc1.weight"), device)?,
                fc2: Linear::load(w, &format!("{name}.fc2.weight"), device)?,
            })
        } else {
            Ok(Self {
                fc1: Linear::new(w.take(&format!("{name}.fc1.weight"), DType::BF16)?.to_device(device)?, None),
                fc2: Linear::new(w.take(&format!("{name}.fc2.weight"), DType::BF16)?.to_device(device)?, None),
            })
        }
    }

    fn to_device(&self, d: &Device) -> Result<Self> {
        Ok(Self { fc1: self.fc1.to_device(d)?, fc2: self.fc2.to_device(d)? })
    }

    fn size(&self) -> usize {
        self.fc1.size() + self.fc2.size()
    }

    /// The first half of `fc1`'s output is the gate for the second half, which is the value.
    /// Rows go through in chunks: for a long clip the whole wide layer would be several GB.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        in_chunks(x, |part| {
            let both = self.fc1.forward(part)?;
            let halves = both.chunk(2, D::Minus1)?;
            self.fc2.forward(&(halves[0].silu()? * &halves[1])?)
        })
    }
}

/// Multiply each row segment by `1 + scale[row]` and add `shift[row]`, in f32.
fn modulate(x: &Tensor, scale: &Tensor, shift: &Tensor, segments: &[(usize, usize, usize)]) -> Result<Tensor> {
    let dt = x.dtype();
    let mut parts = Vec::with_capacity(segments.len());
    for &(a, b, row) in segments {
        let s = (scale.narrow(0, row, 1)? + 1.0)?;
        let sh = shift.narrow(0, row, 1)?;
        parts.push(in_chunks(&x.narrow(1, a, b - a)?, |part| {
            let y = part.to_dtype(DType::F32)?.broadcast_mul(&s)?.broadcast_add(&sh)?;
            y.to_dtype(dt)
        })?);
    }
    Tensor::cat(&parts, 1)
}

/// `x + gate[row] * other` for each row segment.
fn gated_add(x: &Tensor, other: &Tensor, gate: &Tensor, segments: &[(usize, usize, usize)]) -> Result<Tensor> {
    let dt = x.dtype();
    let mut parts = Vec::with_capacity(segments.len());
    for &(a, b, row) in segments {
        let g = gate.narrow(0, row, 1)?.to_dtype(dt)?;
        let (xs, os) = (x.narrow(1, a, b - a)?, other.narrow(1, a, b - a)?);
        let n = b - a;
        let step = chunk_rows(xs.dims()).min(n.max(1));
        let mut start = 0;
        while start < n {
            let len = step.min(n - start);
            let o = os.narrow(1, start, len)?.broadcast_mul(&g)?;
            parts.push((xs.narrow(1, start, len)? + o)?);
            start += len;
        }
    }
    Tensor::cat(&parts, 1)
}

#[derive(Clone)]
pub struct Block {
    norm1: Rms,
    norm2: Rms,
    attn: Attention,
    mlp: Mlp,
    adaln: Adaln,
}

impl Block {
    fn load(w: &mut Weights, i: usize, device: &Device) -> Result<Self> {
        let name = format!("blocks.{i}");
        Ok(Self {
            norm1: Rms::load(w, &format!("{name}.norm1"), device)?,
            norm2: Rms::load(w, &format!("{name}.norm2"), device)?,
            attn: Attention::load(w, &name, device, true)?,
            mlp: Mlp::load(w, &format!("{name}.mlp"), device, true)?,
            adaln: Adaln::load(w, &format!("{name}.adaln_proj.linear"), 6, MODALITIES, device)?,
        })
    }

    /// `x`: `[1, S, HIDDEN]`. `time`: `[times, 8]`. `segments` are `(start, stop, row)`.
    fn forward(&self, x: &Tensor, time: &Tensor, segments: &[(usize, usize, usize)], rope: &Rope) -> Result<Tensor> {
        let m = self.adaln.forward(time)?;
        let (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) = (&m[0], &m[1], &m[2], &m[3], &m[4], &m[5]);
        let h = modulate(&self.norm1.apply(x)?, scale_msa, shift_msa, segments)?;
        let a = self.attn.forward(&h, Some(rope))?;
        let x = gated_add(x, &a, gate_msa, segments)?;
        let h = modulate(&self.norm2.apply(&x)?, scale_mlp, shift_mlp, segments)?;
        let f = self.mlp.forward(&h)?;
        gated_add(&x, &f, gate_mlp, segments)
    }
}

impl stack::Block for Block {
    fn to_device(&self, d: &Device) -> Result<Self> {
        Ok(Self {
            norm1: Rms { scale: self.norm1.scale.to_device(d)? },
            norm2: Rms { scale: self.norm2.scale.to_device(d)? },
            attn: self.attn.to_device(d)?,
            mlp: self.mlp.to_device(d)?,
            adaln: self.adaln.to_device(d)?,
        })
    }

    fn size(&self) -> usize {
        self.attn.size() + self.mlp.size() + HIDDEN * 2 * 2 + self.adaln.size()
    }
}

impl Block {
    /// The layer called `part` inside a block, and the dtype it works in.
    fn part_mut(&mut self, part: &str) -> Option<(&mut Linear, DType)> {
        Some(match part {
            "attn.qkv_proj" => (&mut self.attn.qkv, DType::BF16),
            "attn.out_proj" => (&mut self.attn.out, DType::BF16),
            "mlp.fc1" => (&mut self.mlp.fc1, DType::BF16),
            "mlp.fc2" => (&mut self.mlp.fc2, DType::BF16),
            "adaln_proj.linear" => (&mut self.adaln.linear, DType::F32),
            _ => return None,
        })
    }
}

#[derive(Clone)]
struct RefinerBlock {
    norm1: Rms,
    norm2: Rms,
    attn: Attention,
    mlp: Mlp,
}

impl RefinerBlock {
    fn load(w: &mut Weights, i: usize, device: &Device) -> Result<Self> {
        let name = format!("token_refiner.blocks.{i}");
        Ok(Self {
            norm1: Rms::load(w, &format!("{name}.norm1"), device)?,
            norm2: Rms::load(w, &format!("{name}.norm2"), device)?,
            attn: Attention::load(w, &name, device, false)?,
            mlp: Mlp::load(w, &format!("{name}.mlp"), device, false)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = (x + self.attn.forward(&self.norm1.apply(x)?, None)?)?;
        &x + self.mlp.forward(&self.norm2.apply(&x)?)?
    }
}

impl RefinerBlock {
    /// The layer called `part` inside a refiner block, and the dtype it works in.
    fn part_mut(&mut self, part: &str) -> Option<(&mut Linear, DType)> {
        Some(match part {
            "attn.qkv_proj" => (&mut self.attn.qkv, DType::BF16),
            "attn.out_proj" => (&mut self.attn.out, DType::BF16),
            "mlp.fc1" => (&mut self.mlp.fc1, DType::BF16),
            "mlp.fc2" => (&mut self.mlp.fc2, DType::BF16),
            _ => return None,
        })
    }
}

struct Ends {
    video_patch: Linear,
    audio_patch: Linear,
    condition: Linear,
    refiner: Vec<RefinerBlock>,
    refiner_norm: Rms,
    final_norm: Rms,
    final_adaln: Adaln,
    video_out: Linear,
    audio_out: Linear,
    inv_freq: Vec<f32>,
    curve: TimeCurve,
}

impl Ends {
    fn load(w: &mut Weights, device: &Device) -> Result<Self> {
        let linear_f32 = |w: &mut Weights, weight: &str, bias: &str| -> Result<Linear> {
            Ok(Linear::new(
                w.take(weight, DType::F32)?.to_device(device)?,
                Some(w.take(bias, DType::F32)?.to_device(device)?),
            ))
        };
        let mut refiner = Vec::with_capacity(REFINER_LAYERS);
        let video_patch = linear_f32(w, "video_patch_proj.weight", "video_patch_proj.bias")?;
        let audio_patch = linear_f32(w, "audio_patch_proj.weight", "audio_patch_proj.bias")?;
        let condition = Linear::new(
            w.take("condition_proj.weight", DType::BF16)?.to_device(device)?,
            Some(w.take("condition_proj.bias", DType::BF16)?.to_device(device)?),
        );
        for i in 0..REFINER_LAYERS {
            refiner.push(RefinerBlock::load(w, i, device)?);
        }
        Ok(Self {
            video_patch,
            audio_patch,
            condition,
            refiner,
            refiner_norm: Rms::load(w, "token_refiner.final_norm", device)?,
            final_norm: Rms::load(w, "final_layer.norm", device)?,
            final_adaln: Adaln::load(w, "final_layer.adaln_proj.linear", 2, 1, device)?,
            video_out: linear_f32(w, "final_layer.video_out.weight", "final_layer.video_out.bias")?,
            audio_out: linear_f32(w, "final_layer.audio_out.weight", "final_layer.audio_out.bias")?,
            inv_freq: w.take("rope.inv_freq", DType::F32)?.to_vec1::<f32>()?,
            curve: TimeCurve::load(w)?,
        })
    }
}

pub struct Dit {
    device: Device,
    ends: Ends,
    blocks: Stack<Block>,
}

impl Dit {
    /// Reads the pruned INT8 ConvRot checkpoint. Blocks stay in main memory; `resident` of
    /// them live on the GPU at once.
    pub fn load(files: &[impl AsRef<Path>], resident: usize, device: &Device, mut tell: impl FnMut(f32)) -> Result<Self> {
        let mut w = Weights::open(files)?;
        let ends = Ends::load(&mut w, device)?;
        let mut blocks = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            tell(i as f32 / LAYERS as f32);
            blocks.push(Block::load(&mut w, i, device)?);
            if i == 0 {
                w.nothing_new(&["blocks."])?;
            }
        }
        if let Some(name) = w.unused().next() {
            candle_core::bail!("the model file has parts this app does not know, such as {name}")
        }
        note(format!(
            "MiniMax-H3: {LAYERS} blocks loaded, reading {:.1} s, converting {:.1} s",
            w.time.reading.as_secs_f32(),
            w.time.converting.as_secs_f32()
        ));
        Ok(Self { device: device.clone(), ends, blocks: Stack::new(blocks, resident, device) })
    }

    pub fn blocks(&mut self) -> &mut Stack<Block> {
        &mut self.blocks
    }

    pub fn wake(&mut self) -> Result<()> {
        self.blocks.wake()
    }

    pub fn sleep(&mut self) -> Result<()> {
        self.blocks.sleep();
        self.device.synchronize()
    }

    /// The layer a LoRA names, where it lives, and the dtype it works in. Blocks stay in main
    /// memory; the ends are on the card.
    fn layer_mut(&mut self, name: &str) -> Option<(&mut Linear, Device, DType)> {
        let (first, rest) = name.split_once('.').unwrap_or((name, ""));
        match first {
            "blocks" => {
                let (index, part) = rest.split_once('.')?;
                let block = self.blocks.all_mut().get_mut(index.parse::<usize>().ok()?)?;
                let (layer, dtype) = block.part_mut(part)?;
                Some((layer, Device::Cpu, dtype))
            }
            "token_refiner" => {
                let (blocks, rest) = rest.split_once('.')?;
                if blocks != "blocks" {
                    return None;
                }
                let (index, part) = rest.split_once('.')?;
                let block = self.ends.refiner.get_mut(index.parse::<usize>().ok()?)?;
                let (layer, dtype) = block.part_mut(part)?;
                Some((layer, self.device.clone(), dtype))
            }
            "video_patch_proj" => Some((&mut self.ends.video_patch, self.device.clone(), DType::F32)),
            "audio_patch_proj" => Some((&mut self.ends.audio_patch, self.device.clone(), DType::F32)),
            "condition_proj" => Some((&mut self.ends.condition, self.device.clone(), DType::BF16)),
            "final_layer" => match rest {
                "video_out" => Some((&mut self.ends.video_out, self.device.clone(), DType::F32)),
                "audio_out" => Some((&mut self.ends.audio_out, self.device.clone(), DType::F32)),
                "adaln_proj.linear" => Some((&mut self.ends.final_adaln.linear, self.device.clone(), DType::F32)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Takes every LoRA off again, as the picture models do.
    pub fn clear_loras(&mut self) {
        for block in self.blocks.all_mut() {
            for layer in [&mut block.attn.qkv, &mut block.attn.out, &mut block.mlp.fc1, &mut block.mlp.fc2, &mut block.adaln.linear] {
                layer.clear_loras();
            }
        }
        for block in &mut self.ends.refiner {
            for layer in [&mut block.attn.qkv, &mut block.attn.out, &mut block.mlp.fc1, &mut block.mlp.fc2] {
                layer.clear_loras();
            }
        }
        let ends = &mut self.ends;
        for layer in [&mut ends.video_patch, &mut ends.audio_patch, &mut ends.condition, &mut ends.video_out, &mut ends.audio_out, &mut ends.final_adaln.linear] {
            layer.clear_loras();
        }
    }

    /// Adds one LoRA beside the weights, as the picture models do.
    pub fn add_lora(&mut self, layers: &[lora::Layer], strength: f64) -> Result<()> {
        for l in layers {
            let Some((layer, device, dtype)) = self.layer_mut(l.name) else { candle_core::bail!("this model has no {}", l.name) };
            let change = l.change.to(&device, dtype)?;
            layer.add_lora(&change, strength)?;
        }
        Ok(())
    }

    /// `[1, L, 5120]` text states -> `[1, L, HIDDEN]` refined text rows.
    fn refine_text(&self, text: &Tensor) -> Result<Tensor> {
        let mut x = self.ends.condition.forward(&text.to_dtype(DType::BF16)?)?;
        for block in &self.ends.refiner {
            x = block.forward(&x)?;
        }
        self.ends.refiner_norm.apply(&x)
    }
}

/// The packed sequence's fixed structure: text rows, keyframe rows, reference-picture rows,
/// audio rows (channel-major), then video rows, with their rotary positions and modulation
/// segments.
struct Layout {
    positions: Vec<[f64; 3]>,
    segments: Vec<(usize, usize, usize)>,
    audio_span: (usize, usize),
    video_span: (usize, usize),
}

/// Where the target streams' timeline starts: after the text, plus one time slot for each
/// reference picture.
fn target_origin(text_len: usize, references: &[Reference]) -> f64 {
    text_len as f64 + references.len() as f64
}

/// The time coordinate of a keyframe row: the target timeline's origin plus the frame's place
/// in the clip.
fn keyframe_origin(origin: f64, frame_index: usize) -> f64 {
    origin + FRAME_RESCALE * frame_index as f64
}

/// Two-axis sample grid of one latent frame, in the coordinates the rotary embedding uses.
fn frame_grid(latent_h: usize, latent_w: usize) -> (Vec<[f64; 2]>, Vec<f64>) {
    let area = ((latent_h * latent_w) as f64).sqrt();
    let axis = |dim: usize| -> Vec<f64> {
        let ratio = dim as f64 / area;
        let n = dim / PATCH;
        (0..n).map(|i| (i as f64 * (ratio / n as f64) + (1.0 - ratio) / 2.0) * 32.0).collect()
    };
    let (hh, ww) = (axis(latent_h), axis(latent_w));
    let mut frame = Vec::with_capacity(hh.len() * ww.len());
    for &y in &hh {
        for &x in &ww {
            frame.push([y, x]);
        }
    }
    (frame, ww)
}

fn video_times(n: usize, origin: f64) -> Vec<f64> {
    let mut t = origin;
    (0..n)
        .map(|k| {
            let now = t;
            t += FRAME_RESCALE * FRAME_PER_TOKEN[k % 5];
            now
        })
        .collect()
}

impl Layout {
    /// `rows` holds the modulation row bases (`time_index * MODALITIES`) of the video stream,
    /// of keyframe and reference rows, and of the audio stream.
    #[allow(clippy::too_many_arguments)]
    fn new(
        text_tags: Option<&[u8]>,
        text_len: usize,
        audio_t: usize,
        latent_t: usize,
        latent_h: usize,
        latent_w: usize,
        keyframes: &[Keyframe],
        references: &[Reference],
        frame_count: Option<usize>,
        rows: (usize, usize, usize, usize),
        held: (usize, usize),
    ) -> Result<Self> {
        let (video_row, cond_row, audio_row, audio_cond_row) = rows;
        let (held_video, held_audio) = held;
        let (frame, ww) = frame_grid(latent_h, latent_w);
        let mut positions: Vec<[f64; 3]> = (0..text_len).map(|i| [i as f64, 0.0, 0.0]).collect();
        let mut segments = Vec::new();

        let mut start = 0;
        match text_tags {
            Some(tags) => {
                for i in 1..=text_len {
                    if i == text_len || tags[i] != tags[start] {
                        segments.push((start, i, video_row + tags[start] as usize));
                        start = i;
                    }
                }
            }
            None => segments.push((0, text_len, video_row + TAG_WORD)),
        }

        // Reference pictures occupy one time slot each ahead of the target streams, so the
        // keyframes and the clip itself begin after them.
        let cursor = target_origin(text_len, references);
        let mut row = text_len;

        // Keyframe rows: each picture is decoded into rows on the target latent grid, placed
        // at its frame's time with the same grid origin as the target video.
        for kf in keyframes {
            let (c, vt, h, w) = kf.latent.dims4()?;
            if c != LATENTS || h != latent_h || w != latent_w {
                candle_core::bail!("a keyframe latent is ({c}, {vt}, {h}, {w}), expected ({LATENTS}, _, {latent_h}, {latent_w})")
            }
            let index = frame_count.map_or(kf.frame_index, |n| kf.frame_index.min(n.saturating_sub(1)));
            let origin = keyframe_origin(cursor, index);
            let n = vt * frame.len();
            segments.push((row, row + n, cond_row));
            for g in video_times(vt, 0.0) {
                for p in &frame {
                    positions.push([origin + g, p[0], p[1]]);
                }
            }
            row += n;
        }

        // Reference-picture rows: one latent frame each on their own spatial grid, one after
        // another from the end of the text, at the conditioning timestep and video modality.
        let mut ref_cursor = text_len as f64;
        for rf in references {
            let (c, vt, h, w) = rf.latent.dims4()?;
            if c != LATENTS || vt != 1 {
                candle_core::bail!("a reference picture latent is ({c}, {vt}, {h}, {w}), expected ({LATENTS}, 1, h, w)")
            }
            let (r_frame, _) = frame_grid(h, w);
            let n = r_frame.len();
            segments.push((row, row + n, cond_row));
            for p in &r_frame {
                positions.push([ref_cursor, p[0], p[1]]);
            }
            row += n;
            ref_cursor += 1.0;
        }

        let audio_start = row;
        let audio_end = audio_start + 2 * audio_t;
        let (w_low, w_high) = (ww[0], *ww.last().expect("grid has columns"));
        for w in [w_low, w_high] {
            for i in 0..audio_t {
                positions.push([cursor + i as f64, 0.0, w]);
            }
        }
        if held_audio > 0 && held_audio < audio_t {
            // Channel-major: both channels hold the same leading steps, then generate the rest.
            segments.push((audio_start, audio_start + held_audio, audio_cond_row + TAG_AUDIO));
            segments.push((audio_start + held_audio, audio_start + audio_t, audio_row + TAG_AUDIO));
            segments.push((audio_start + audio_t, audio_start + audio_t + held_audio, audio_cond_row + TAG_AUDIO));
            segments.push((audio_start + audio_t + held_audio, audio_end, audio_row + TAG_AUDIO));
        } else {
            segments.push((audio_start, audio_end, audio_row + TAG_AUDIO));
        }

        let video_end = audio_end + latent_t * frame.len();
        for t in video_times(latent_t, cursor) {
            for p in &frame {
                positions.push([t, p[0], p[1]]);
            }
        }
        let head = held_video * frame.len();
        if held_video > 0 && held_video < latent_t {
            // The held head is shown to the model at the conditioning timestep, as a keyframe
            // is, while the frames after it are denoised at the step's own timestep.
            segments.push((audio_end, audio_end + head, cond_row));
            segments.push((audio_end + head, video_end, video_row));
        } else {
            segments.push((audio_end, video_end, video_row));
        }

        Ok(Self {
            positions,
            segments,
            audio_span: (audio_start, audio_end),
            video_span: (audio_end, video_end),
        })
    }
}

pub struct ForwardInput<'a> {
    /// `[1, 24, T, H, W]` video latent being denoised, `H` and `W` even.
    pub video: &'a Tensor,
    /// `[1, 32, 2, A]` audio latent being denoised.
    pub audio: &'a Tensor,
    /// `[1, L, 5120]` text states.
    pub text: &'a Tensor,
    /// Per text token: 1 for a word, 0 for a vision row. `None` means all words.
    pub text_tags: Option<&'a [u8]>,
    /// The video sigma of this step.
    pub sigma_video: f32,
    /// The audio sigma of this step.
    pub sigma_audio: f32,
    /// Encoded keyframe pictures, usually the first frame and maybe the last.
    pub keyframes: &'a [Keyframe<'a>],
    /// Reference pictures for Ref2VA (identity references), each one latent frame on its own
    /// spatial grid, packed before the target streams and shown at the conditioning timestep.
    pub references: &'a [Reference<'a>],
    /// Pixel frames of the clip, for where the last keyframe sits in time.
    pub frame_count: Option<usize>,
    /// Seed of the small noise mixed into keyframe and reference latents.
    pub seed: u64,
    /// How much of a keyframe or reference latent is kept and how much is replaced by noise
    /// (0.999 keeps almost all of it).
    pub visual_cond_noise_aug: f32,
    /// LongTake: this many latent frames at the head of the video latent are the previous
    /// clip's tail, held clean. H3 shows mask-0 rows at the conditioning timestep (not the
    /// noisy one), and so does this: without it the clean head is labelled as noise and the
    /// clip does not carry on from it.
    pub held_video: usize,
    /// LongTake: this many audio latent steps at the head of each audio channel are held clean,
    /// shown at the audio conditioning timestep.
    pub held_audio: usize,
}

pub struct ForwardOutput {
    /// Velocity `dx/dt` of the video latent, same shape as `ForwardInput::video`.
    pub video: Tensor,
    /// Velocity `dx/dt` of the audio latent, same shape as `ForwardInput::audio`.
    pub audio: Tensor,
}

/// `[C, T, H, W]` latent -> rows of `T * (H/2) * (W/2)`, each `C * 2 * 2` values.
fn patchify(latent: &Tensor) -> Result<Tensor> {
    let (c, t, h, w) = latent.dims4()?;
    latent
        .reshape((c, t, h / PATCH, PATCH, w / PATCH, PATCH))?
        .permute((1, 2, 4, 0, 3, 5))?
        .contiguous()?
        .reshape((t * (h / PATCH) * (w / PATCH), c * PATCH * PATCH))
}

/// Rows from [`patchify`] back to `[1, C, T, H, W]`.
fn unpatchify(rows: &Tensor, t: usize, h: usize, w: usize) -> Result<Tensor> {
    rows.reshape((t, h / PATCH, w / PATCH, LATENTS, PATCH, PATCH))?
        .permute((3, 0, 1, 4, 2, 5))?
        .contiguous()?
        .reshape((1, LATENTS, t, h, w))
}

/// Deterministic standard-normal noise on the CPU for the keyframe condition mix: SplitMix64
/// bits turned into pairs of normals by Box-Muller. The same seed gives the same tensor.
fn cpu_noise(shape: &[usize], seed: u64) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next = move || -> f64 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = next().max(1e-12);
        let u2 = next();
        let r = (-2.0 * u1.ln()).sqrt();
        let a = 2.0 * std::f64::consts::PI * u2;
        out.push((r * a.cos()) as f32);
        out.push((r * a.sin()) as f32);
    }
    out.truncate(n);
    Tensor::from_vec(out, shape, &Device::Cpu)
}

impl Dit {
    /// One denoising step: the velocity of both latents at the given sigmas.
    pub fn forward(&mut self, input: &ForwardInput) -> Result<ForwardOutput> {
        self.forward_until(input, || false)?.ok_or_else(|| candle_core::Error::msg("stopped"))
    }

    /// `forward`, asking `stopped` before each block; `None` when it says yes, so that a long
    /// step can be given up part way through instead of running to its end. Also lets go of the
    /// blocks kept on the card as soon as another app is respected, even in the middle of a step.
    pub fn forward_until(&mut self, input: &ForwardInput, mut stopped: impl FnMut() -> bool) -> Result<Option<ForwardOutput>> {
        if stopped() {
            return Ok(None);
        }
        let (_, _, latent_t, latent_h, latent_w) = input.video.dims5()?;
        let audio_t = input.audio.dim(3)?;
        let text_len = input.text.dim(1)?;
        if latent_h % PATCH != 0 || latent_w % PATCH != 0 {
            candle_core::bail!("the latent sides must be even, not {latent_h} x {latent_w}")
        }
        if let Some(tags) = input.text_tags {
            if tags.len() != text_len {
                candle_core::bail!("{} text tags for {text_len} text states", tags.len())
            }
        }
        // Distinct timesteps: video (also used by text and keyframes when they match), audio,
        // and the keyframe stream's own near-clean timestep when there are keyframes.
        let t_v = 1.0 - input.sigma_video;
        let t_a = 1.0 - input.sigma_audio;
        let cond_t = t_v.max(VISUAL_COND_TIMESTEP);
        // The LongTake anchor holds the head of both latents; at least one step must stay free
        // for the clip itself.
        let held_v = input.held_video.min(latent_t.saturating_sub(1));
        let held_a = input.held_audio.min(audio_t.saturating_sub(1));
        let audio_cond_t = t_a.max(AUDIO_COND_TIMESTEP);
        // Keyframes, reference pictures and the held head all sit at the conditioning timestep.
        let pinned = !input.keyframes.is_empty() || !input.references.is_empty() || held_v > 0;
        let mut times = vec![t_v, t_a];
        if pinned && !times.iter().any(|&t| t == cond_t) {
            times.push(cond_t);
        }
        if held_a > 0 && !times.iter().any(|&t| t == audio_cond_t) {
            times.push(audio_cond_t);
        }
        let index_of = |t: f32| times.iter().position(|&x| x == t).expect("present");
        let cond_index = if pinned { index_of(cond_t) } else { index_of(t_v) };
        let audio_cond_row = if held_a > 0 { index_of(audio_cond_t) * MODALITIES } else { 0 };
        let rows = (index_of(t_v) * MODALITIES, cond_index * MODALITIES, index_of(t_a) * MODALITIES, audio_cond_row);
        let layout = Layout::new(input.text_tags, text_len, audio_t, latent_t, latent_h, latent_w, input.keyframes, input.references, input.frame_count, rows, (held_v, held_a))?;
        let time = self.ends.curve.at(&times, &self.device)?;

        let text = self.refine_text(input.text)?;
        let mut pieces: Vec<Tensor> = vec![text];
        // Keyframe rows, with a little noise mixed in so the model does not copy them exactly.
        let aug = input.visual_cond_noise_aug;
        for kf in input.keyframes {
            let z = kf.latent.to_dtype(DType::F32)?.to_device(&self.device)?;
            let mut r = patchify(&z)?;
            if aug < 1.0 {
                let noise = cpu_noise(r.dims(), input.seed)?.to_device(&self.device)?.to_dtype(DType::F32)?;
                r = ((&r * aug as f64)? + (noise * (1.0 - aug) as f64)?)?;
            }
            let e = self.ends.video_patch.forward(&r.unsqueeze(0)?)?.to_dtype(DType::BF16)?;
            pieces.push(e);
        }
        // Reference-picture rows, mixed with the same small noise as keyframes.
        for rf in input.references {
            let z = rf.latent.to_dtype(DType::F32)?.to_device(&self.device)?;
            let mut r = patchify(&z)?;
            if aug < 1.0 {
                let noise = cpu_noise(r.dims(), input.seed)?.to_device(&self.device)?.to_dtype(DType::F32)?;
                r = ((&r * aug as f64)? + (noise * (1.0 - aug) as f64)?)?;
            }
            let e = self.ends.video_patch.forward(&r.unsqueeze(0)?)?.to_dtype(DType::BF16)?;
            pieces.push(e);
        }
        let audio_rows = input
            .audio
            .to_dtype(DType::F32)?
            .squeeze(0)?
            .permute((1, 2, 0))?
            .reshape((2 * audio_t, AUDIO_LATENTS))?;
        let audio = self.ends.audio_patch.forward(&audio_rows.unsqueeze(0)?)?.to_dtype(DType::BF16)?;
        pieces.push(audio);
        let video_rows = patchify(&input.video.squeeze(0)?.to_dtype(DType::F32)?)?;
        let video = self.ends.video_patch.forward(&video_rows.unsqueeze(0)?)?.to_dtype(DType::BF16)?;
        pieces.push(video);
        let refs: Vec<&Tensor> = pieces.iter().collect();
        let h = Tensor::cat(&refs, 1)?;

        let rope = Rope::new(&layout.positions, &self.ends.inv_freq, &self.device)?;
        let Some(x) = self.blocks.run_until_respecting(h, None, |block, x| block.forward(x, &time, &layout.segments, &rope), &mut stopped)? else {
            return Ok(None);
        };

        let m = self.ends.final_adaln.forward(&time)?;
        let (shift, scale) = (&m[0], &m[1]);
        let head = |span: (usize, usize), time_index: usize, proj: &Linear| -> Result<Tensor> {
            let rows = self.ends.final_norm.apply(&x.narrow(1, span.0, span.1 - span.0)?)?.to_dtype(DType::F32)?;
            let s = (scale.narrow(0, time_index, 1)? + 1.0)?;
            let y = rows.broadcast_mul(&s)?.broadcast_add(&shift.narrow(0, time_index, 1)?)?;
            proj.forward(&y)
        };

        let video_out = head(layout.video_span, TIME_VIDEO, &self.ends.video_out)?.squeeze(0)?;
        let video = unpatchify(&video_out, latent_t, latent_h, latent_w)?;

        let audio_out = head(layout.audio_span, TIME_AUDIO, &self.ends.audio_out)?.squeeze(0)?;
        let audio = audio_out.reshape((2, audio_t, AUDIO_LATENTS))?.permute((2, 0, 1))?.unsqueeze(0)?;

        Ok(Some(ForwardOutput { video, audio }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_longtake_rows_use_the_conditioning_timestep() -> Result<()> {
        // Time rows: 0 video, 3 keyframe/held video, 6 audio, 9 held audio.
        let rows = (0, 3, 6, 9);
        let held = Layout::new(None, 2, 10, 4, 2, 2, &[], &[], None, rows, (2, 4))?;
        // Text; the two channels of audio each hold 4 steps then generate 6; the held video
        // head of 2 latent frames is followed by the 2 generated ones.
        assert_eq!(
            held.segments,
            vec![(0, 2, 1), (2, 6, 11), (6, 12, 8), (12, 16, 11), (16, 22, 8), (22, 24, 3), (24, 26, 0)]
        );
        assert_eq!(held.audio_span, (2, 22));
        assert_eq!(held.video_span, (22, 26));
        assert_eq!(held.positions.len(), 26);
        // Without a hold everything is denoised at the step's own timestep.
        let plain = Layout::new(None, 2, 10, 4, 2, 2, &[], &[], None, (0, 0, 6, 0), (0, 0))?;
        assert_eq!(plain.segments, vec![(0, 2, 1), (2, 22, 8), (22, 26, 0)]);
        Ok(())
    }

    #[test]
    fn the_time_curve_takes_the_checkpoints_own_size() -> Result<()> {
        // Checkpoints come with 1025 x 8 or 4097 x 16 tables (PinkCherry's rank-16 AdaLN);
        // the curve reads any grid and width, linearly in between and clamped at the ends.
        let curve = TimeCurve { table: vec![0.0, 10.0, 1.0, 20.0, 2.0, 30.0], grid: 3, dim: 2 };
        let features = curve.at(&[0.0, 0.25, 0.5, 1.0, 2.0], &Device::Cpu)?;
        assert_eq!(features.dims(), &[5, 2]);
        let values = features.to_vec2::<f32>()?;
        assert_eq!(values[0], vec![0.0, 10.0]);
        assert_eq!(values[1], vec![0.5, 15.0]);
        assert_eq!(values[2], vec![1.0, 20.0]);
        assert_eq!(values[3], vec![2.0, 30.0]);
        assert_eq!(values[4], vec![2.0, 30.0]);
        Ok(())
    }

    #[test]
    fn reference_pictures_pack_after_text_and_ahead_of_the_target() -> Result<()> {
        // One reference picture of 2 x 2 latent (one row on its grid), and one keyframe at frame 0.
        let r0 = Tensor::zeros((LATENTS, 1, 2, 2), DType::F32, &Device::Cpu)?;
        let kf = Keyframe { frame_index: 0, latent: &r0 };
        let refs = [Reference { latent: &r0 }];
        let layout = Layout::new(None, 2, 10, 4, 2, 2, &[kf], &refs, Some(13), (0, 3, 6, 9), (0, 0))?;
        // Text; keyframe; the reference picture; target audio; target video.
        assert_eq!(
            layout.segments,
            vec![(0, 2, 1), (2, 3, 3), (3, 4, 3), (4, 24, 8), (24, 28, 0)]
        );
        assert_eq!(layout.positions.len(), 28);
        // Rows come text, keyframe, reference: the keyframe counts from the target timeline's
        // origin after one slot per reference (t = 3); the reference sits one slot after the
        // text (t = 2).
        assert_eq!(layout.positions[2], [3.0, 0.0, 0.0]);
        assert_eq!(layout.positions[3], [2.0, 0.0, 0.0]);
        assert!((layout.positions[24][0] - 3.0).abs() < 1e-12);
        assert_eq!(layout.audio_span, (4, 24));
        assert_eq!(layout.video_span, (24, 28));
        Ok(())
    }
}
