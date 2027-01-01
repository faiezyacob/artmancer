//! The text-to-video, image-to-video, audio and LongTake path from a prompt to frames and sound.
//! The DiT stays in main memory between clips, so later clips only copy their blocks, not the
//! whole 21 GB again.

use std::path::{Path, PathBuf};

use candle_core::{Device, Tensor};

use crate::audio_vae::AudioVae;
use crate::dit::{Dit, ForwardInput, Keyframe, Reference};
use crate::longtake;
use crate::sampling::{audio_sigma, euler_step, schedule};
use crate::text::{Condition, H3Picture, Text};
use crate::vae_video::{VideoVaeDecoder, VideoVaeEncoder};

pub const TEXT_ENCODER: &str = "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
pub const DIT: &str = "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors";
/// The Ref2VA DiT: takes reference pictures (the identity references) beside keyframes.
pub const DIT_REF: &str = "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors";
pub const VAE: &str = "vae/minimax_h3_video_vae_fp16.safetensors";
pub const AUDIO_VAE: &str = "vae/minimax_h3_audio_vae_fp32.safetensors";

/// The sampler's default for both streams.
pub const STEPS: usize = 20;

/// Frames per second of the written clip.
pub const FPS: f32 = 24.0;

/// How much of a keyframe latent is kept and how much is replaced by noise when it is shown
/// to the DiT as a condition.
pub const CONDITION_KEEP: f32 = 0.999;

/// DiT blocks that stay on the card while the app makes room for another app, such as a game.
/// None: a clip's own working memory is large, so every block is streamed from main memory
/// while another app is open, leaving it as much of the card as the clip can.
const RESPECT_BLOCKS: usize = 0;

/// A reference picture for MiniMax H3's reference-to-video (the identity references): the
/// picture resized to its reference canvas, sides multiples of 32. These are `<Picture 1>`,
/// `<Picture 2>`... in the prompt, in this order, and every clip of a LongTake gets them.
pub struct RefPicture<'a> {
    pub width: usize,
    pub height: usize,
    /// RGB bytes, `width * height * 3`.
    pub rgb: &'a [u8],
}

/// What the prompt says about the reference pictures, before the user's own words. The first
/// picture is the person, the second a face close-up, the third a character sheet; the model
/// keeps what the pictures show and invents what only words describe.
fn identity_prefix(references: &[RefPicture]) -> String {
    let notes = [
        "the same person shown in <Picture 1>",
        "the face of the same person shown in <Picture 2>",
        "the same person seen from several angles in <Picture 3>",
    ];
    let n = references.len().min(notes.len());
    if n == 0 {
        String::new()
    } else {
        format!("The subject is {}. ", notes[..n].join(" and "))
    }
}

pub struct Request<'a> {
    pub prompt: &'a str,
    pub width: usize,
    pub height: usize,
    /// Pixel frames asked for; the clip has the nearest 17k + 5 at or above it.
    pub frames: usize,
    pub steps: usize,
    pub seed: u64,
    /// RGB bytes of the first frame the clip starts from, `width * height * 3`, for image-to-video.
    pub first: Option<&'a [u8]>,
    /// RGB bytes of the frame the clip ends on, if one was given besides the first.
    pub last: Option<&'a [u8]>,
    /// Identity references, given to the clip as `<Picture 1..>` (needs the ref2va model).
    pub references: &'a [RefPicture<'a>],
}

/// Which text conditioning each LongTake clip needs, as a job per distinct conditioning: the
/// prompt block, whether the first frame picture is shown to the text encoder, and whether the
/// last frame picture is. Clips with the same block and the same pictures share one job, so a
/// simple prompt is encoded once for every clip. With reference pictures the text encoder sees
/// only those, the same in every clip.
fn text_jobs(
    clips: &[longtake::ClipPlan],
    blocks: &[String],
    has_first: bool,
    has_last: bool,
    has_refs: bool,
) -> (Vec<(String, bool, bool)>, Vec<usize>) {
    let no_refs = !has_refs;
    let mut jobs: Vec<(String, bool, bool)> = Vec::new();
    let mut keys: Vec<(usize, bool, bool)> = Vec::new();
    let mut of_clip = Vec::with_capacity(clips.len());
    for c in clips {
        let first_clip = c.index == 0;
        let last_clip = c.index + 1 == clips.len();
        let key = (c.index.min(blocks.len() - 1), no_refs && first_clip && has_first, no_refs && last_clip && has_last);
        let at = match keys.iter().position(|k| *k == key) {
            Some(at) => at,
            None => {
                jobs.push((blocks[key.0].clone(), key.1, key.2));
                keys.push(key);
                jobs.len() - 1
            }
        };
        of_clip.push(at);
    }
    (jobs, of_clip)
}

/// A long video made in clips with ComfyUI-H3-LongTake's clip chain.
pub struct LongRequest<'a> {
    /// Prompt blocks separated by a line of `---` or `***`; the last block repeats.
    pub prompt: &'a str,
    pub width: usize,
    pub height: usize,
    /// Total length of the finished video, in seconds.
    pub seconds: u32,
    pub steps: usize,
    pub seed: u64,
    /// RGB bytes of the first frame of the first clip, if the video starts from a picture.
    pub first: Option<&'a [u8]>,
    /// RGB bytes of the last frame of the last clip, if the video ends on one.
    pub last: Option<&'a [u8]>,
    /// Identity references, given to every clip as `<Picture 1..>` (needs the ref2va model).
    pub references: &'a [RefPicture<'a>],
}

/// The frames of one clip, RGB, `width * height * 3` bytes each, and its sound.
pub struct Clip {
    pub width: usize,
    pub height: usize,
    pub frames: Vec<Vec<u8>>,
    /// Interleaved stereo 16-bit samples at 32 kHz, when the audio VAE was there.
    pub audio: Option<Vec<i16>>,
}

pub enum Phase {
    /// Reading something from the disk: its name, and how much of it is there.
    Loading(&'static str, f32),
    Step { done: usize, of: usize },
    /// LongTake: the clip being made, from 1, and how many clips the video has.
    Clip { index: usize, of: usize },
}

/// The frames a request really makes: 17k + 5, and at least 5.
pub fn clip_frames(asked: usize) -> usize {
    let mut frames = asked.max(5);
    while frames % 17 != 5 {
        frames += 1;
    }
    frames
}

/// The latent frames for `frames` pixel frames.
fn latent_frames(frames: usize) -> usize {
    if frames <= 5 { 2 } else { ((frames - 5) / 17) * 5 + 2 }
}

/// The previous clip's tail, held as clean context at the head of the next clip.
struct Anchor<'a> {
    video: &'a Tensor,
    audio: &'a Tensor,
    audio_frames: usize,
}

struct Generated {
    clip: Clip,
    video: Tensor,
    audio: Tensor,
}

fn replace_video_head(x: Tensor, tail: &Tensor) -> candle_core::Result<Tensor> {
    let (vf, total) = (tail.dim(2)?, x.dim(2)?);
    let (_, _, _, h, w) = tail.dims5()?;
    let (_, _, _, xh, xw) = x.dims5()?;
    if vf >= total || h != xh || w != xw || tail.dim(1)? != x.dim(1)? || tail.dim(0)? != x.dim(0)? {
        candle_core::bail!("the LongTake anchor does not fit the next clip's video latent")
    }
    let rest = x.narrow(2, vf, total - vf)?.contiguous()?;
    let dtype = x.dtype();
    Tensor::cat(&[tail.to_dtype(dtype)?.contiguous()?, rest], 2)
}

fn replace_audio_head(x: Tensor, tail: &Tensor) -> candle_core::Result<Tensor> {
    let (af, total) = (tail.dim(3)?, x.dim(3)?);
    if af == 0 || af >= total || tail.dim(0)? != x.dim(0)? || tail.dim(1)? != x.dim(1)? || tail.dim(2)? != x.dim(2)? {
        candle_core::bail!("the LongTake anchor does not fit the next clip's audio latent")
    }
    let rest = x.narrow(3, af, total - af)?.contiguous()?;
    let dtype = x.dtype();
    Tensor::cat(&[tail.to_dtype(dtype)?.contiguous()?, rest], 3)
}

pub struct Engine {
    device: Device,
    text_encoder: PathBuf,
    dit: PathBuf,
    vae: PathBuf,
    audio_vae: Option<PathBuf>,
    dit_model: Option<Dit>,
    resident: usize,
    /// The LoRAs to use, each with its strength, and whether they are on the DiT now.
    loras: Vec<(PathBuf, f64)>,
    loras_applied: bool,
}

impl Engine {
    /// The weight files, wherever they are. `audio_vae` may be `None`, and then clips are silent.
    /// Nothing is read yet.
    pub fn new(text_encoder: &Path, dit: &Path, vae: &Path, audio_vae: Option<&Path>, device: &Device, resident: usize) -> Self {
        Self {
            device: device.clone(),
            text_encoder: text_encoder.to_path_buf(),
            dit: dit.to_path_buf(),
            vae: vae.to_path_buf(),
            audio_vae: audio_vae.map(Path::to_path_buf),
            dit_model: None,
            resident,
            loras: Vec::new(),
            loras_applied: true,
        }
    }

    /// The LoRAs to use from now on, each with its strength, as the picture models take them.
    /// A file that cannot be used is reported here, before a clip starts.
    pub fn set_loras(&mut self, loras: &[(PathBuf, f64)]) -> candle_core::Result<()> {
        if self.loras_applied && self.loras == loras {
            return Ok(());
        }
        self.loras = loras.to_vec();
        self.loras_applied = false;
        if self.dit_model.is_some() {
            self.apply_loras()?;
        }
        Ok(())
    }

    /// Puts the LoRAs on the DiT, in main memory, when they are not on it yet.
    fn apply_loras(&mut self) -> candle_core::Result<()> {
        let Some(dit) = self.dit_model.as_mut() else { return Ok(()) };
        dit.clear_loras();
        for (path, strength) in &self.loras {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let added = krea2::lora::open(path).and_then(|layers| dit.add_lora(&layers, *strength));
            added.map_err(|e| candle_core::Error::msg(format!("{name}: {e}")))?;
        }
        self.loras_applied = true;
        Ok(())
    }

    /// The files under a folder laid out as they are downloaded (`text_encoders`, `diffusion_models`, `vae`).
    pub fn from_root(root: &Path, device: &Device, resident: usize) -> Self {
        let audio = root.join(AUDIO_VAE);
        Self::new(&root.join(TEXT_ENCODER), &root.join(DIT), &root.join(VAE), audio.exists().then_some(audio.as_path()), device, resident)
    }

    /// The reference pictures as Ref2VA latents, one latent frame each, encoded once and
    /// reused for every clip of a LongTake.
    fn encode_references(
        &self,
        references: &[RefPicture],
        tell: &mut impl FnMut(Phase),
        stopped: &mut impl FnMut() -> bool,
    ) -> candle_core::Result<Option<Vec<Tensor>>> {
        if references.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if stopped() {
            return Ok(None);
        }
        tell(Phase::Loading("the reference pictures", 0.0));
        let encoder = VideoVaeEncoder::load(&self.vae, &self.device)?;
        if stopped() {
            return Ok(None);
        }
        let mut latents = Vec::with_capacity(references.len());
        for r in references {
            if stopped() {
                return Ok(None);
            }
            if r.width % 32 != 0 || r.height % 32 != 0 {
                candle_core::bail!("a reference picture must have both sides a multiple of 32, not {} x {}", r.width, r.height)
            }
            if r.rgb.len() != r.width * r.height * 3 {
                candle_core::bail!("a reference picture of {} x {} has {} bytes, expected {}", r.width, r.height, r.rgb.len(), r.width * r.height * 3)
            }
            // [1, 24, 1, H/16, W/16] -> [24, 1, H/16, W/16], as the DiT's reference rows take it.
            latents.push(encoder.encode_frame(r.rgb, r.width, r.height)?.squeeze(0)?.contiguous()?);
        }
        drop(encoder);
        self.device.synchronize()?;
        if stopped() {
            return Ok(None);
        }
        Ok(Some(latents))
    }

    /// Encodes the text conditioning for each job, loading the 27 GB text encoder once. A job is
    /// a prompt, and whether the first and last frame pictures are shown to the text encoder
    /// (they are not when there are reference pictures). With reference pictures the text encoder
    /// sees those as `<Picture 1..>` and the keyframes only act as latent conditions, as H3's own
    /// Ref2VA tokenizer does; without them it sees the keyframe pictures.
    #[allow(clippy::too_many_arguments)]
    fn encode_texts(
        &self,
        jobs: &[(String, bool, bool)],
        references: &[RefPicture],
        first: Option<&[u8]>,
        last: Option<&[u8]>,
        width: usize,
        height: usize,
        tell: &mut impl FnMut(Phase),
        stopped: &mut impl FnMut() -> bool,
    ) -> candle_core::Result<Option<Vec<Condition>>> {
        if stopped() {
            return Ok(None);
        }
        tell(Phase::Loading("the text encoder", 0.0));
        let Some(text) = Text::load_with_stop(&self.text_encoder, crate::TOKENIZER_JSON, &self.device, &mut *stopped)? else { return Ok(None) };
        let prefix = identity_prefix(references);
        let mut out = Vec::with_capacity(jobs.len());
        for (prompt, has_first, has_last) in jobs {
            if stopped() {
                return Ok(None);
            }
            let mut pictures: Vec<H3Picture> = Vec::new();
            if references.is_empty() {
                for (shown, rgb) in [(has_first, first), (has_last, last)] {
                    if *shown {
                        let rgb = rgb.ok_or_else(|| candle_core::Error::msg("a keyframe picture is missing"))?;
                        if rgb.len() != width * height * 3 {
                            candle_core::bail!("a keyframe picture has {} bytes, expected {}", rgb.len(), width * height * 3)
                        }
                        pictures.push(H3Picture { width, height, rgb });
                    }
                }
            } else {
                for r in references {
                    pictures.push(H3Picture { width: r.width, height: r.height, rgb: r.rgb });
                }
            }
            let Some(condition) = text.encode_with_stop(&format!("{prefix}{prompt}"), &pictures, &mut *stopped)? else { return Ok(None) };
            out.push(condition);
        }
        drop(text);
        self.device.synchronize()?;
        if stopped() {
            return Ok(None);
        }
        Ok(Some(out))
    }

    /// Makes one clip. `stopped` is asked between steps; when it says yes, the clip is dropped and
    /// `None` is returned. On the first call the text encoder, the DiT and the VAE are read from disk.
    pub fn generate(
        &mut self,
        req: &Request,
        mut tell: impl FnMut(Phase),
        mut stopped: impl FnMut() -> bool,
    ) -> candle_core::Result<Option<Clip>> {
        let frames = clip_frames(req.frames);
        let mut keyframes: Vec<(usize, &[u8])> = Vec::new();
        if let Some(rgb) = req.first {
            keyframes.push((0, rgb));
        }
        if let Some(rgb) = req.last {
            keyframes.push((frames.saturating_sub(1), rgb));
        }
        if stopped() {
            return Ok(None);
        }
        let Some(reference_latents) = self.encode_references(req.references, &mut tell, &mut stopped)? else { return Ok(None) };
        let jobs = [(req.prompt.to_string(), req.first.is_some(), req.last.is_some())];
        let Some(conditions) = self.encode_texts(&jobs, req.references, req.first, req.last, req.width, req.height, &mut tell, &mut stopped)? else { return Ok(None) };
        if stopped() {
            return Ok(None);
        }
        let Some(made) = self.generate_clip(&conditions[0], req.width, req.height, req.frames, req.steps, req.seed, &keyframes, &reference_latents, None, &mut tell, &mut stopped)? else {
            return Ok(None);
        };
        if stopped() {
            return Ok(None);
        }
        Ok(Some(made.clip))
    }

    /// Makes a long video in clips joined by motion, after mark9009's ComfyUI-H3-LongTake.
    /// Every clip is 5 seconds (124 frames), with the last 5 frames of the previous clip copied
    /// into its head and protected while it is made. The prompt may have one block per clip,
    /// separated by a line of `---` or `***`; the last block repeats.
    pub fn generate_long(
        &mut self,
        req: &LongRequest,
        mut tell: impl FnMut(Phase),
        mut stopped: impl FnMut() -> bool,
    ) -> candle_core::Result<Option<Clip>> {
        if !req.width.is_multiple_of(32) || !req.height.is_multiple_of(32) {
            candle_core::bail!("the sides must be multiples of 32, not {} x {}", req.width, req.height)
        }
        let total_frames = req.seconds as usize * longtake::FPS as usize;
        let clips = longtake::plan(total_frames, longtake::CLIP_FRAMES, longtake::CONTEXT_FRAMES)?;
        let mut blocks = longtake::split_prompt_blocks(req.prompt);
        if blocks.is_empty() {
            blocks.push(String::new());
        }
        let video_steps = longtake::latent_steps_for_frames(longtake::CONTEXT_FRAMES)
            .ok_or_else(|| candle_core::Error::msg("the LongTake context is not a whole number of latent steps"))?;
        let audio_steps = longtake::audio_latent_frames(longtake::CONTEXT_FRAMES);
        // The identity references are encoded once and given to every clip.
        if stopped() {
            return Ok(None);
        }
        let Some(reference_latents) = self.encode_references(req.references, &mut tell, &mut stopped)? else { return Ok(None) };

        // Each clip's keyframe pictures: the first frame on clip 0, the last frame on the last clip.
        let mut clip_keyframes: Vec<Vec<(usize, &[u8])>> = Vec::with_capacity(clips.len());
        for c in &clips {
            let mut keyframes: Vec<(usize, &[u8])> = Vec::new();
            if c.index == 0 {
                if let Some(rgb) = req.first {
                    keyframes.push((0, rgb));
                }
            }
            if c.index + 1 == clips.len() {
                if let Some(rgb) = req.last {
                    keyframes.push((c.frames.saturating_sub(1), rgb));
                }
            }
            clip_keyframes.push(keyframes);
        }
        // The text conditioning is read once for every clip that needs the same one.
        let (jobs, job_of_clip) = text_jobs(&clips, &blocks, req.first.is_some(), req.last.is_some(), !req.references.is_empty());
        let Some(conditions) = self.encode_texts(&jobs, req.references, req.first, req.last, req.width, req.height, &mut tell, &mut stopped)? else { return Ok(None) };

        let mut all_frames: Vec<Vec<u8>> = Vec::with_capacity(total_frames);
        let mut all_audio: Option<Vec<i16>> = self.audio_vae.as_ref().map(|_| Vec::new());
        let mut prev_video: Option<Tensor> = None;
        let mut prev_audio: Option<Tensor> = None;
        let mut prev_pixels: Option<Vec<Vec<u8>>> = None;

        for c in &clips {
            if stopped() {
                return Ok(None);
            }
            tell(Phase::Clip { index: c.index + 1, of: clips.len() });
            let anchor = match (prev_video.as_ref(), prev_audio.as_ref()) {
                (Some(video), Some(audio)) => Some(Anchor { video, audio, audio_frames: audio.dim(3)? }),
                _ => None,
            };
            let Some(made) = self.generate_clip(
                &conditions[job_of_clip[c.index]],
                req.width,
                req.height,
                c.frames,
                req.steps,
                req.seed.wrapping_add(c.index as u64),
                &clip_keyframes[c.index],
                &reference_latents,
                anchor,
                &mut tell,
                &mut stopped,
            )? else {
                return Ok(None);
            };
            let Generated { clip, video, audio } = made;
            if stopped() {
                return Ok(None);
            }

            // Keep only the tail latent of this clip for the next one.
            let vt = video.dim(2)?;
            if vt <= video_steps {
                candle_core::bail!("clip {} is too short for the LongTake anchor", c.index)
            }
            let vtail = video.narrow(2, vt - video_steps, video_steps)?.to_device(&Device::Cpu)?.contiguous()?;
            let at = audio.dim(3)?;
            let af = audio_steps.min(at);
            if af == 0 || af >= at {
                candle_core::bail!("clip {} is too short for the LongTake sound anchor", c.index)
            }
            let atail = audio.narrow(3, at - af, af)?.to_device(&Device::Cpu)?.contiguous()?;
            drop(video);
            drop(audio);

            if clip.frames.len() < c.context + c.new_frames {
                candle_core::bail!("clip {} came out with {} frames, expected at least {}", c.index, clip.frames.len(), c.context + c.new_frames)
            }
            let mut fresh: Vec<Vec<u8>> = clip.frames.into_iter().skip(c.context).take(c.new_frames).collect();
            if c.index > 0 {
                if let Some(previous) = &prev_pixels {
                    longtake::seam_match_color(&mut fresh, previous);
                }
            }
            let tail_start = fresh.len().saturating_sub(longtake::SAMPLE_TAIL_FRAMES);
            prev_pixels = Some(fresh[tail_start..].to_vec());
            all_frames.extend(fresh);
            if let (Some(all), Some(sound)) = (all_audio.as_mut(), clip.audio.as_ref()) {
                all.extend(longtake::trim_audio(sound, c.context, c.new_frames));
            }
            prev_video = Some(vtail);
            prev_audio = Some(atail);
        }
        if stopped() {
            return Ok(None);
        }
        if all_frames.len() != total_frames {
            candle_core::bail!("LongTake made {} frames, expected {total_frames}", all_frames.len())
        }
        Ok(Some(Clip { width: req.width, height: req.height, frames: all_frames, audio: all_audio }))
    }

    /// One clip: its text conditioning, keyframe pictures and optional clean head anchor from
    /// the previous clip. The conditioning is made once by the caller for all clips alike.
    #[allow(clippy::too_many_arguments)]
    fn generate_clip(
        &mut self,
        cond: &Condition,
        width: usize,
        height: usize,
        frames_asked: usize,
        steps: usize,
        seed: u64,
        keyframe_pictures: &[(usize, &[u8])],
        reference_latents: &[Tensor],
        anchor: Option<Anchor<'_>>,
        tell: &mut impl FnMut(Phase),
        stopped: &mut impl FnMut() -> bool,
    ) -> candle_core::Result<Option<Generated>> {
        if !width.is_multiple_of(32) || !height.is_multiple_of(32) {
            candle_core::bail!("the sides must be multiples of 32, not {width} x {height}")
        }
        if stopped() {
            return Ok(None);
        }
        let frames = clip_frames(frames_asked);
        let (latent_t, audio_t) = (latent_frames(frames), (frames as f64 / FPS as f64 * 40.0).round() as usize);
        let (lat_h, lat_w) = (height / 16, width / 16);

        // 1. keyframe pictures become latent conditions through the video VAE encoder
        let mut keyframes: Vec<Tensor> = Vec::new();
        let keyframe_roles: Vec<usize> = keyframe_pictures.iter().map(|&(frame_index, _)| frame_index).collect();
        if !keyframe_roles.is_empty() {
            if stopped() {
                return Ok(None);
            }
            tell(Phase::Loading("the keyframe encoder", 0.0));
            let encoder = VideoVaeEncoder::load(&self.vae, &self.device)?;
            for &(_, rgb) in keyframe_pictures {
                if stopped() {
                    return Ok(None);
                }
                if rgb.len() != width * height * 3 {
                    candle_core::bail!("a keyframe picture has {} bytes, expected {}", rgb.len(), width * height * 3)
                }
                // [1, 24, 1, H/16, W/16] -> [24, 1, H/16, W/16], as the DiT's keyframe rows take it.
                keyframes.push(encoder.encode_frame(rgb, width, height)?.squeeze(0)?);
            }
            drop(encoder);
            self.device.synchronize()?;
            if stopped() {
                return Ok(None);
            }
        }

        // 3. the DiT, loaded once and then kept in main memory
        if self.dit_model.is_none() {
            if stopped() {
                return Ok(None);
            }
            tell(Phase::Loading("the model", 0.0));
            self.dit_model = Some(Dit::load(&[&self.dit], self.resident, &self.device, |p| {
                tell(Phase::Loading("the model", p))
            })?);
            self.loras_applied = false;
        }
        if !self.loras_applied {
            if stopped() {
                return Ok(None);
            }
            if !self.loras.is_empty() {
                tell(Phase::Loading("the LoRA", 0.0));
            }
            self.apply_loras()?;
        }
        if stopped() {
            return Ok(None);
        }
        let device = self.device.clone();
        let dit = self.dit_model.as_mut().expect("loaded above");
        // Another app may need the card: then fewer blocks stay on it, and `adapt` keeps more free.
        let respect_limit = || if krea2::stack::respecting() { RESPECT_BLOCKS } else { usize::MAX };
        dit.blocks().set_limit(respect_limit());
        dit.blocks().set_resident(self.resident);

        // 4. one PyTorch-compatible noise stream over video, then audio
        let v_shape = (1usize, 24usize, latent_t, lat_h, lat_w);
        let v_count = 24 * latent_t * lat_h * lat_w;
        let a_count = 32 * 2 * audio_t;
        let all = krea2::noise::torch_randn(seed, v_count + a_count);
        let mut x_v = Tensor::from_vec(all[..v_count].to_vec(), v_shape, &self.device)?;
        let mut x_a = Tensor::from_vec(all[v_count..].to_vec(), (1usize, 32usize, 2usize, audio_t), &self.device)?;

        // LongTake inpaint anchor: the previous clip's clean tail stays at the head of both latents
        // through every step, so the new clip continues from it instead of redrawing it.
        let anchor_video = match anchor.as_ref() {
            Some(a) => {
                let t = a.video.to_device(&self.device)?;
                let (_, _, vf, h, w) = t.dims5()?;
                if h != lat_h || w != lat_w || vf >= latent_t {
                    candle_core::bail!("the LongTake video anchor does not match this clip")
                }
                Some(t)
            }
            None => None,
        };
        let anchor_audio = match anchor.as_ref() {
            Some(a) if a.audio_frames > 0 => {
                let t = a.audio.to_device(&self.device)?;
                if t.dim(3)? != a.audio_frames || a.audio_frames >= audio_t {
                    candle_core::bail!("the LongTake audio anchor does not match this clip")
                }
                Some(t)
            }
            _ => None,
        };
        if let Some(t) = &anchor_video {
            x_v = replace_video_head(x_v, t)?;
        }
        if let Some(t) = &anchor_audio {
            x_a = replace_audio_head(x_a, t)?;
        }

        // 5. sample on one base schedule: video shifted by 12, audio by 3
        // Tell the window that the first step has begun, so loading the model or LoRA does not
        // stay on screen while the first (long) step runs.
        tell(Phase::Step { done: 0, of: steps });
        let mut stopped_early = false;
        let sigmas = schedule(steps);
        for k in 0..steps {
            if stopped() {
                stopped_early = true;
                break;
            }
            let (sigma, sigma_next) = (sigmas[k], sigmas[k + 1]);
            let (sigma_a, sigma_a_next) = (audio_sigma(sigma), audio_sigma(sigma_next));
            let conditions: Vec<Keyframe> =
                keyframe_roles.iter().zip(&keyframes).map(|(&frame_index, latent)| Keyframe { frame_index, latent }).collect();
            let ref_rows: Vec<Reference> = reference_latents.iter().map(|latent| Reference { latent }).collect();
            let input = ForwardInput {
                video: &x_v,
                audio: &x_a,
                text: &cond.states,
                text_tags: Some(&cond.tags),
                sigma_video: sigma,
                sigma_audio: sigma_a,
                keyframes: &conditions,
                references: &ref_rows,
                frame_count: Some(frames),
                seed,
                visual_cond_noise_aug: CONDITION_KEEP,
                // The LongTake anchor's head is held clean; the DiT shows those rows at the
                // conditioning timestep, as H3's masked hold does.
                held_video: anchor_video.as_ref().and_then(|t| t.dim(2).ok()).unwrap_or(0),
                held_audio: anchor_audio.as_ref().and_then(|t| t.dim(3).ok()).unwrap_or(0),
            };
            // `wake` brings the blocks that `adapt` added. If the card is full, half the blocks
            // stay on it and the step is tried again, as the picture models do.
            let out = loop {
                match dit.wake().and_then(|()| dit.forward_until(&input, &mut *stopped)) {
                    Ok(Some(out)) => break Some(out),
                    Ok(None) => break None,
                    Err(e) if krea2::pipeline::is_full(&e) && dit.blocks().resident() > 0 => {
                        let half = dit.blocks().resident() / 2;
                        krea2::laps::note(format!("the GPU was full with {} blocks: again with half", dit.blocks().resident()));
                        dit.blocks().set_resident(half);
                        device.synchronize()?;
                    }
                    Err(e) => return Err(e),
                }
            };
            // Stop was pressed while this step was running: its blocks are left as they are.
            let Some(out) = out else {
                stopped_early = true;
                break;
            };
            x_v = euler_step(&x_v, &out.video, sigma, sigma_next)?;
            x_a = euler_step(&x_a, &out.audio, sigma_a, sigma_a_next)?;
            if let Some(t) = &anchor_video {
                x_v = replace_video_head(x_v, t)?;
            }
            if let Some(t) = &anchor_audio {
                x_a = replace_audio_head(x_a, t)?;
            }
            tell(Phase::Step { done: k + 1, of: steps });
            if k + 1 < steps {
                // Another app may have opened or closed meanwhile, as `tell` has seen.
                dit.blocks().set_limit(respect_limit());
                dit.blocks().adapt(false)?;
            }
        }
        dit.sleep()?;
        if stopped_early || stopped() {
            return Ok(None);
        }

        // 6. the video VAE turns the latent into frames
        tell(Phase::Loading("the frames", 0.0));
        let vae = VideoVaeDecoder::load(&self.vae, &self.device)?;
        let decoded = vae.decode(&x_v)?;
        drop(vae);
        self.device.synchronize()?;
        if stopped() {
            return Ok(None);
        }

        // 7. the audio VAE turns the audio latent into stereo samples
        let audio = match &self.audio_vae {
            Some(file) => {
                if stopped() {
                    return Ok(None);
                }
                tell(Phase::Loading("the sound", 0.0));
                let vae = AudioVae::load(file, &self.device)?;
                let samples = vae.decode(&x_a)?;
                drop(vae);
                self.device.synchronize()?;
                if stopped() {
                    return Ok(None);
                }
                Some(samples)
            }
            None => None,
        };
        Ok(Some(Generated { clip: Clip { width: decoded.width, height: decoded.height, frames: decoded.frames, audio }, video: x_v, audio: x_a }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;

    #[test]
    fn longtake_anchor_replaces_only_the_head() -> candle_core::Result<()> {
        let dev = Device::Cpu;
        let x = Tensor::zeros((1, 24, 4, 2, 2), DType::F32, &dev)?;
        let tail = Tensor::ones((1, 24, 2, 2, 2), DType::F32, &dev)?;
        let y = replace_video_head(x, &tail)?;
        assert_eq!(y.dims(), &[1, 24, 4, 2, 2]);
        assert!(y.narrow(2, 0, 2)?.flatten_all()?.to_vec1::<f32>()?.iter().all(|&v| v == 1.0));
        assert!(y.narrow(2, 2, 2)?.flatten_all()?.to_vec1::<f32>()?.iter().all(|&v| v == 0.0));

        let a = Tensor::zeros((1, 32, 2, 10), DType::F32, &dev)?;
        let atail = Tensor::ones((1, 32, 2, 4), DType::F32, &dev)?;
        let b = replace_audio_head(a, &atail)?;
        assert_eq!(b.dims(), &[1, 32, 2, 10]);
        assert!(b.narrow(3, 0, 4)?.flatten_all()?.to_vec1::<f32>()?.iter().all(|&v| v == 1.0));
        assert!(b.narrow(3, 4, 6)?.flatten_all()?.to_vec1::<f32>()?.iter().all(|&v| v == 0.0));

        let wrong = Tensor::zeros((1, 24, 2, 3, 2), DType::F32, &dev)?;
        assert!(replace_video_head(Tensor::zeros((1, 24, 4, 2, 2), DType::F32, &dev)?, &wrong).is_err());
        Ok(())
    }

    #[test]
    fn clips_with_the_same_prompt_share_one_text_conditioning() {
        let clips = longtake::plan(20 * 24, longtake::CLIP_FRAMES, longtake::CONTEXT_FRAMES).unwrap();
        assert_eq!(clips.len(), 4);
        let simple = vec!["a woman walks on the beach".to_string()];
        // A simple prompt, no keyframes, no references: one job for all clips.
        let (jobs, of_clip) = text_jobs(&clips, &simple, false, false, false);
        assert_eq!(jobs.len(), 1);
        assert_eq!(of_clip, vec![0, 0, 0, 0]);
        // One block per clip: one job per distinct block, the last block repeating.
        let blocks: Vec<String> = (0..2).map(|i| format!("block {i}")).collect();
        let (jobs, of_clip) = text_jobs(&clips, &blocks, false, false, false);
        assert_eq!(jobs.len(), 2);
        assert_eq!(of_clip, vec![0, 1, 1, 1]);
        // First and last frame pictures make clip 0 and the last clip their own jobs.
        let (jobs, of_clip) = text_jobs(&clips, &simple, true, true, false);
        assert_eq!(of_clip, vec![0, 1, 1, 2]);
        assert_eq!(jobs.len(), 3);
        assert_eq!((jobs[0].1, jobs[0].2), (true, false));
        assert_eq!((jobs[1].1, jobs[1].2), (false, false));
        assert_eq!((jobs[2].1, jobs[2].2), (false, true));
        // With reference pictures the text encoder sees only those: one job again.
        let (jobs, of_clip) = text_jobs(&clips, &simple, true, true, true);
        assert_eq!(jobs.len(), 1);
        assert_eq!(of_clip, vec![0, 0, 0, 0]);
        assert_eq!((jobs[0].1, jobs[0].2), (false, false));
    }
}
