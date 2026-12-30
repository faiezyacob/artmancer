//! Long MiniMax H3 videos clip by clip, after mark9009's ComfyUI-H3-LongTake (MIT).
//!
//! The graph is the "Image to Video" one: clip 0 starts from the chosen first frame (or from
//! text alone). Every later clip takes the last few latent frames of the previous clip, video and
//! sound, copied into its own head and protected there. After each clip the overlapping head is
//! trimmed from the picture and the sound, and the clips join as one video.
//!
//! This module has the pure pieces: the slicing plan, prompt blocks, the trimmed audio and the
//! colour match at the seams. `pipeline.rs` runs the clips.

use candle_core::{bail, Result};

pub const CLIP_FRAMES: usize = 124;
pub const CONTEXT_FRAMES: usize = 5;
pub const FPS: f64 = 24.0;
pub const AUDIO_HZ: f64 = 40.0;
pub const SAMPLE_RATE: usize = 32_000;
pub const SAMPLE_TAIL_FRAMES: usize = 4;
pub const SEAM_FADE_FRAMES: usize = 24;
pub const SEAM_MAX_EV: f64 = 0.25;
pub const SEAM_MAX_CHROMA: f64 = 0.08;
const FRAME_PER_TOKEN: [usize; 5] = [1, 4, 4, 4, 4];

/// Long durations offered in the Length menu, in seconds.
pub const LONG_SECONDS: [u32; 7] = [20, 25, 30, 35, 40, 45, 50];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipPlan {
    pub index: usize,
    /// Frames generated for this clip, on the 17k + 5 lattice.
    pub frames: usize,
    /// Frames at the start that repeat the previous clip's tail.
    pub context: usize,
    /// Frames kept from this clip after trimming the context.
    pub new_frames: usize,
}

/// Frames on the model's 17k + 5 lattice, at least `n`.
pub fn align_up(n: usize) -> usize {
    let mut n = n.max(5);
    while n % 17 != 5 {
        n += 1;
    }
    n
}

/// How many latent tokens cover exactly `frames` pixel frames (the 1/4/4/4/4 cycle).
pub fn latent_steps_for_frames(frames: usize) -> Option<usize> {
    let mut steps = 0;
    let mut covered = 0;
    while covered < frames {
        covered += FRAME_PER_TOKEN[steps % FRAME_PER_TOKEN.len()];
        steps += 1;
    }
    (covered == frames).then_some(steps)
}

/// Audio latent frames for `frames` pixel frames at 24 fps and 40 latent frames a second.
pub fn audio_latent_frames(frames: usize) -> usize {
    (frames as f64 / FPS * AUDIO_HZ).round() as usize
}

/// Splits `duration_seconds` into clips like ComfyUI-H3-LongTake's `build_plan`.
///
/// Clip 0 keeps all its frames. Every later clip repeats the last `context_frames` frames of the
/// one before, then keeps the rest. The last clip is stretched to the next 17k + 5 length and
/// trimmed, so the sum of `new_frames` is exactly `total_frames`.
pub fn plan(total_frames: usize, clip_frames: usize, context_frames: usize) -> Result<Vec<ClipPlan>> {
    let clip = align_up(clip_frames);
    let context = context_frames;
    if context >= clip {
        bail!("the context must be shorter than a clip, not {context} of {clip} frames")
    }
    if total_frames < 5 {
        bail!("a video needs at least 5 frames")
    }
    let mut clips = Vec::new();
    let mut start = 0usize;
    let mut index = 0usize;
    loop {
        let ctx = if index > 0 { context } else { 0 };
        if start + ctx >= total_frames {
            break;
        }
        let needed = total_frames - start;
        let frames = if needed >= clip { clip } else { align_up(needed) };
        if frames <= context {
            bail!("a clip of {frames} frames has no room after its {context}-frame context")
        }
        let new_frames = (frames - ctx).min(total_frames - start - ctx);
        clips.push(ClipPlan { index, frames, context: ctx, new_frames });
        start += frames - context;
        index += 1;
        if clips.len() > 4096 {
            bail!("too many clips")
        }
    }
    Ok(clips)
}

/// How many clips a long video of `seconds` seconds makes with the app's defaults.
pub fn clip_count(seconds: u32) -> usize {
    plan(seconds as usize * FPS as usize, CLIP_FRAMES, CONTEXT_FRAMES).map_or(0, |clips| clips.len())
}

/// Prompt blocks separated by a line of `---` or `***`. The last block repeats after the last one.
pub fn split_prompt_blocks(text: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut current = Vec::new();
    for line in text.lines() {
        if matches!(line.trim(), "---" | "***") {
            blocks.push(current.join("\n").trim().to_string());
            current.clear();
        } else {
            current.push(line);
        }
    }
    blocks.push(current.join("\n").trim().to_string());
    blocks.into_iter().filter(|b| !b.is_empty()).collect()
}

/// Keeps the new part of a clip's decoded stereo 16-bit sound: trims the context frames at the
/// start and stops after `new_frames`. Same rounding as ComfyUI-H3-LongTake's `_decode_clip_audio`.
pub fn trim_audio(samples: &[i16], context_frames: usize, new_frames: usize) -> Vec<i16> {
    let start = ((context_frames as f64 / FPS * SAMPLE_RATE as f64).round() as usize) * 2;
    let end = (((context_frames + new_frames) as f64 / FPS * SAMPLE_RATE as f64).round() as usize) * 2;
    let (start, end) = (start.min(samples.len()), end.min(samples.len()));
    if start >= end {
        Vec::new()
    } else {
        samples[start..end].to_vec()
    }
}

fn frame_luma(buf: &[u8]) -> f64 {
    buf.chunks_exact(3)
        .map(|px| (0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64) / 255.0)
        .sum::<f64>()
        / (buf.len() as f64 / 3.0).max(1.0)
}

fn frame_rgb(buf: &[u8]) -> [f64; 3] {
    let mut sum = [0.0; 3];
    let mut count = 0usize;
    for px in buf.chunks_exact(3) {
        for c in 0..3 {
            sum[c] += px[c] as f64 / 255.0;
        }
        count += 1;
    }
    let n = count.max(1) as f64;
    [sum[0] / n, sum[1] / n, sum[2] / n]
}

/// Colour/exposure match at a seam, after ComfyUI-H3-LongTake's `seam_match_fn` in `color` mode.
///
/// `frames` are the new frames of a clip after the context was trimmed; `previous_tail` holds the
/// last frames of the clip before. The first frames are brought towards the previous tail's
/// luminance (at most a quarter stop) and hue, fading out as a cosine over 24 frames.
pub fn seam_match_color(frames: &mut [Vec<u8>], previous_tail: &[Vec<u8>]) {
    if frames.is_empty() || previous_tail.is_empty() {
        return;
    }
    let n = SEAM_FADE_FRAMES.min(frames.len());
    let analysis = SAMPLE_TAIL_FRAMES.min(n);
    let ref_luma = previous_tail.iter().map(|f| frame_luma(f)).sum::<f64>() / previous_tail.len() as f64;
    let head_luma = frames[..analysis].iter().map(|f| frame_luma(f)).sum::<f64>() / analysis as f64;
    if ref_luma < 1e-4 || head_luma < 1e-4 {
        return;
    }
    let ev = (ref_luma / head_luma).log2().clamp(-SEAM_MAX_EV, SEAM_MAX_EV);
    let weights: Vec<f64> = (0..n)
        .map(|i| 0.5 * (1.0 + (std::f64::consts::PI * i as f64 / (n - 1).max(1) as f64).cos()))
        .collect();

    // Means of the previous tail and of the gain-corrected head, as the reference does.
    let ref_rgb = previous_tail
        .iter()
        .map(|f| frame_rgb(f))
        .fold([0.0; 3], |mut a, b| {
            for c in 0..3 {
                a[c] += b[c];
            }
            a
        })
        .map(|v| v / previous_tail.len() as f64);
    let mut head_rgb = [0.0; 3];
    for (i, frame) in frames[..analysis].iter().enumerate() {
        let gain = 2f64.powf(ev * weights[i]);
        let rgb = frame_rgb(frame);
        for c in 0..3 {
            head_rgb[c] += rgb[c] * gain;
        }
    }
    for v in &mut head_rgb {
        *v /= analysis as f64;
    }
    let ref_mean = (ref_rgb[0] + ref_rgb[1] + ref_rgb[2]) / 3.0;
    let head_mean = (head_rgb[0] + head_rgb[1] + head_rgb[2]) / 3.0;
    let mut delta = [
        ((ref_rgb[0] - ref_mean) - (head_rgb[0] - head_mean)).clamp(-SEAM_MAX_CHROMA, SEAM_MAX_CHROMA),
        ((ref_rgb[1] - ref_mean) - (head_rgb[1] - head_mean)).clamp(-SEAM_MAX_CHROMA, SEAM_MAX_CHROMA),
        ((ref_rgb[2] - ref_mean) - (head_rgb[2] - head_mean)).clamp(-SEAM_MAX_CHROMA, SEAM_MAX_CHROMA),
    ];
    let delta_luma = 0.2126 * delta[0] + 0.7152 * delta[1] + 0.0722 * delta[2];
    for d in &mut delta {
        *d -= delta_luma;
    }

    for (i, frame) in frames[..n].iter_mut().enumerate() {
        let w = weights[i];
        let gain = 2f64.powf(ev * w);
        for px in frame.chunks_exact_mut(3) {
            for c in 0..3 {
                let v = px[c] as f64 / 255.0 * gain + delta[c] * w;
                px[c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_matches_longtake() {
        let items = plan(15 * 24, 124, 5).unwrap();
        assert_eq!(items.len(), 3);
        assert_eq!(items.iter().map(|c| c.new_frames).collect::<Vec<_>>(), vec![124, 119, 117]);
        assert_eq!(items[0].context, 0);
        assert_eq!(items[1].context, 5);
        assert_eq!(items.iter().map(|c| c.frames).sum::<usize>(), 372);
    }

    #[test]
    fn long_durations_cover_exactly_their_frames() {
        for seconds in LONG_SECONDS {
            let clips = plan(seconds as usize * 24, CLIP_FRAMES, CONTEXT_FRAMES).unwrap();
            assert_eq!(clips.iter().map(|c| c.new_frames).sum::<usize>(), seconds as usize * 24, "{seconds} s");
            for c in &clips {
                assert_eq!(c.frames % 17, 5, "{c:?}");
                assert!(c.context < c.frames);
                assert!(c.new_frames > 0);
            }
            println!("{seconds} s: {} clips, {:?}", clips.len(), clips.iter().map(|c| (c.frames, c.new_frames)).collect::<Vec<_>>());
        }
        for seconds in [20, 25, 30, 35, 40, 45, 50] {
            assert_eq!(clip_count(seconds), plan(seconds as usize * 24, CLIP_FRAMES, CONTEXT_FRAMES).unwrap().len());
        }
    }

    #[test]
    fn context_frames_are_whole_latent_steps() {
        assert_eq!(latent_steps_for_frames(CONTEXT_FRAMES), Some(2));
        assert_eq!(latent_steps_for_frames(22), Some(7));
        assert_eq!(latent_steps_for_frames(4), None);
        assert_eq!(audio_latent_frames(CONTEXT_FRAMES), 8);
    }

    #[test]
    fn prompt_blocks_split_on_dashes_and_last_repeats_by_index() {
        let blocks = split_prompt_blocks("first part\n---\nsecond part\n***\nthird\n---\n");
        assert_eq!(blocks, vec!["first part", "second part", "third"]);
        assert_eq!(split_prompt_blocks("one prompt"), vec!["one prompt"]);
    }

    #[test]
    fn audio_trim_follows_the_context_and_new_frames() {
        // 124 frames of stereo sound: keep all of clip 0, then 119 frames after a 5-frame context.
        let samples: Vec<i16> = (0..2 * 165_600).map(|i| i as i16).collect();
        let first = trim_audio(&samples, 0, 124);
        assert_eq!(first.len(), 2 * 165_333);
        let second = trim_audio(&samples, 5, 119);
        assert_eq!(second.len(), 2 * (165_333 - 6_667));
        assert_eq!(second[0], samples[2 * 6_667]);
    }

    #[test]
    fn seam_match_brings_a_dim_head_towards_the_previous_tail_and_fades() {
        let size = 4 * 4;
        let prev = vec![vec![200u8; size * 3]; 4];
        let mut frames = vec![vec![100u8; size * 3]; 30];
        let before = frames.clone();
        seam_match_color(&mut frames, &prev);
        // First frame gets brighter; frame 24 is already back to what it was.
        assert!(frames[0][0] > before[0][0]);
        assert!(frames[0][0] <= 150);
        assert_eq!(frames[24], before[24]);
        assert_eq!(frames[29], before[29]);
    }

    #[test]
    fn seam_match_leaves_flat_grey_and_empty_inputs_alone() {
        let mut frames = vec![vec![128u8; 3 * 16]; 10];
        let before = frames.clone();
        let flat = vec![vec![128u8; 3 * 16]; 4];
        seam_match_color(&mut frames, &flat);
        assert_eq!(frames, before);
        let mut none: Vec<Vec<u8>> = Vec::new();
        seam_match_color(&mut none, &[]);
    }
}
