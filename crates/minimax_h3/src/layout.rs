//! Packed multimodal token coordinates and AdaLN timestep/modality row assignments.
//!
//! MiniMax H3 concatenates text, optional reference conditioning latents, and target latents into
//! one 1D sequence (`[Text | Conditions... | Audio | Video]` for `FL2VA`/`Ref2VA`, or
//! `[Text | RefImage* | TargetImage]` for `H3-Image`) with 3D RoPE coordinates `[t, y, x]`:
//! - **Spatial coordinates**: `2x2`-patchified latent grids (`h / 2` by `w / 2`) center aspect
//!   ratios inside `[0, 32]`. Stereo audio tokens reuse the leftmost and rightmost `x` coordinates
//!   of the spatial grid at `y = 0` and increment `t` by `1.0` per 40 Hz latent frame.
//! - **Alternating video temporal spans**: Video latent frames advance `t` by `5.0 / 3.0` when
//!   `frame_idx % 5 == 0` and `20.0 / 3.0` otherwise, matching the 3D VideoVAE's causal `1 + 4*4`
//!   (17-frame) temporal compression group.
//! - **AdaLN modulation deduplication**: Each unique timestep (`t = 1 - sigma`) or two-time pair
//!   `(t_cur, r_end)` expands to 3 modality rows (`row * 3 + tag`, with `tag = 0` for visual or
//!   vision-span tokens, `1` for text tokens, and `2` for audio tokens). Visual conditions clamp
//!   `t >= 0.999` and audio conditions clamp `t >= 1.0`.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

/// Modality category of a contiguous token [`Segment`] in the packed DiT sequence.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Refined Qwen3-VL prompt tokens (further split by per-token text vs vision `tags`).
    Text,
    /// Target visual latent patch tokens being denoised (`2x2` spatial patches).
    Video,
    /// Target stereo audio latent tokens being denoised (`2 * audio_frames` tokens).
    Audio,
    /// Clean or noise-augmented reference visual patch tokens (`FirstFrame`, `LastFrame`, `Image`, or `Video`).
    VisualCondition,
    /// Clean reference stereo audio tokens (`Audio` clip or `Video` soundtrack).
    AudioCondition,
}

/// Half-open token index range `[start, end)` sharing a single modality [`Kind`].
#[derive(Clone, Debug)]
pub struct Segment {
    /// Inclusive start token index in [`Layout::positions`].
    pub start: usize,
    /// Exclusive end token index in [`Layout::positions`].
    pub end: usize,
    /// Modality kind assigned to `[start, end)`.
    pub kind: Kind,
}

/// Latent-space conditioning descriptor used to place reference segments into [`Layout::new`].
///
/// Spatial `height` and `width` values are pre-patchification VAE latent dimensions (`pixels / 16`),
/// which must be positive and even so `2x2` DiT patchification divides cleanly.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Condition {
    /// `FL2VA` first-frame keyframe anchored at `t = text_len` with the target video's spatial grid.
    FirstFrame,
    /// `FL2VA` last-frame keyframe anchored at the final target latent frame's timestamp.
    LastFrame,
    /// `Ref2VA` reference image occupying 1 temporal step on the conditioning cursor.
    Image {
        /// Even VAE latent height (`pixel_height / 16`).
        height: usize,
        /// Even VAE latent width (`pixel_width / 16`).
        width: usize,
    },
    /// `Ref2VA` stereo reference audio clip occupying `frames` 40 Hz latent steps (`2 * frames` tokens).
    Audio {
        /// Number of 40 Hz AudioVAE latent frames.
        frames: usize,
    },
    /// `Ref2VA` reference video clip and optional co-registered stereo soundtrack.
    Video {
        /// Number of temporal VideoVAE latent frames.
        frames: usize,
        /// Even VAE latent height (`pixel_height / 16`).
        height: usize,
        /// Even VAE latent width (`pixel_width / 16`).
        width: usize,
        /// Number of 40 Hz AudioVAE latent frames (`0` when silent/omitted).
        audio_frames: usize,
    },
}

/// Coalesced token slice `[start, end)` mapped to a single row in the DiT AdaLN modulation table.
#[derive(Clone, Debug)]
pub struct SegmentRow {
    /// Inclusive start token index in the packed sequence.
    pub start: usize,
    /// Exclusive end token index in the packed sequence.
    pub end: usize,
    /// Row index (`timestep_idx * 3 + modality_tag`) in the modulation tensor.
    pub row: usize,
}

/// Packed 1D sequence layout, 3D RoPE positions, and target slice offsets for a DiT run.
#[derive(Debug)]
pub struct Layout {
    /// Ordered modality segments partitioning `0..positions.len()`.
    pub segments: Vec<Segment>,
    /// Per-token 3D RoPE coordinates `[t, y, x]` of length `total_tokens`.
    pub positions: Vec<[f64; 3]>,
    /// Start token index of the target [`Kind::Video`] segment.
    pub video_start: usize,
    /// Start token index of the target [`Kind::Audio`] segment (equals `video_start` in image mode).
    pub audio_start: usize,
    /// Target visual latent dimensions `[t, h, w]` prior to `2x2` spatial patchification.
    pub video_shape: [usize; 3],
    /// Number of target 40 Hz stereo audio latent frames (`0` for `H3-Image`).
    pub audio_frames: usize,
}

fn axis(n: usize, other: usize) -> Vec<f64> {
    let ratio = n as f64 / ((n * other) as f64).sqrt();
    (0..n / 2)
        .map(|i| ((1.0 - ratio) / 2.0 + i as f64 * ratio / (n / 2) as f64) * 32.0)
        .collect()
}

fn spatial(h: usize, w: usize) -> Vec<[f64; 2]> {
    let ys = axis(h, w);
    let xs = axis(w, h);
    ys.iter()
        .flat_map(|&y| xs.iter().map(move |&x| [y, x]))
        .collect()
}

fn time_spans(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| if i % 5 == 0 { 5.0 / 3.0 } else { 20.0 / 3.0 })
        .collect()
}

impl Layout {
    /// Builds the packed audio-video token [`Layout`] (`[Text | Conditions... | Audio | Video]`)
    /// for `FL2VA` and `Ref2VA` generation.
    ///
    /// `t`, `h`, and `w` are target VideoVAE latent dimensions (`h` and `w` must be positive and
    /// even), and `audio` is the number of 40 Hz stereo AudioVAE latent frames.
    ///
    /// # Errors
    ///
    /// Returns an error if `text`, `t`, `h`, `w`, or `audio` is zero, if `h` or `w` is odd, or if
    /// any [`Condition`] has zero or odd spatial latent dimensions.
    ///
    /// # Examples
    ///
    /// ```
    /// use minimax_h3::layout::{Condition, Layout};
    ///
    /// let layout = Layout::new(16, 2, 12, 20, 4, &[Condition::FirstFrame]).unwrap();
    /// // 16 text + (6*10) first-frame patches + (2*4) stereo audio + (2*6*10) target video patches
    /// assert_eq!(layout.positions.len(), 16 + 60 + 8 + 120);
    /// assert_eq!(layout.audio_start, 76);
    /// assert_eq!(layout.video_start, 84);
    /// ```
    pub fn new(
        text: usize,
        t: usize,
        h: usize,
        w: usize,
        audio: usize,
        conditions: &[Condition],
    ) -> Result<Self> {
        ensure!(
            text > 0
                && t > 0
                && h > 0
                && w > 0
                && h.is_multiple_of(2)
                && w.is_multiple_of(2)
                && audio > 0,
            "nonzero dimensions and even latent spatial dimensions required"
        );
        let mut out = Self {
            segments: vec![],
            positions: vec![],
            video_start: 0,
            audio_start: 0,
            video_shape: [t, h, w],
            audio_frames: audio,
        };
        out.push(
            Kind::Text,
            (0..text).map(|i| [i as f64, 0.0, 0.0]).collect(),
        );
        let mut cursor = text as f64;
        let grid = spatial(h, w);
        let xs = axis(w, h);
        let stereo = [xs[0], *xs.last().unwrap()];
        for c in conditions {
            match *c {
                Condition::FirstFrame | Condition::LastFrame => {
                    let time = if matches!(c, Condition::FirstFrame) {
                        text as f64
                    } else {
                        text as f64 + time_spans(t).iter().sum::<f64>() - 5.0 / 3.0
                    };
                    out.push(
                        Kind::VisualCondition,
                        grid.iter().map(|p| [time, p[0], p[1]]).collect(),
                    );
                }
                Condition::Image { height, width } => {
                    ensure!(
                        height > 0 && width > 0 && height.is_multiple_of(2) && width.is_multiple_of(2),
                        "reference spatial dimensions must be positive and even"
                    );
                    out.video(Kind::VisualCondition, 1, height, width, cursor);
                    cursor += 1.0;
                }
                Condition::Audio { frames } => {
                    ensure!(frames > 0, "empty reference audio");
                    out.audio(Kind::AudioCondition, frames, cursor, stereo);
                    cursor += frames as f64;
                }
                Condition::Video {
                    frames,
                    height,
                    width,
                    audio_frames,
                } => {
                    ensure!(
                        frames > 0
                            && height > 0
                            && width > 0
                            && height.is_multiple_of(2)
                            && width.is_multiple_of(2),
                        "invalid reference video dimensions"
                    );
                    let wx = axis(width, height);
                    if audio_frames > 0 {
                        out.audio(
                            Kind::AudioCondition,
                            audio_frames,
                            cursor,
                            [wx[0], *wx.last().unwrap()],
                        );
                    }
                    out.video(Kind::VisualCondition, frames, height, width, cursor);
                    cursor += (audio_frames as f64).max(time_spans(frames).iter().sum());
                }
            }
        }
        out.audio_start = out.positions.len();
        out.audio(Kind::Audio, audio, cursor, stereo);
        out.video_start = out.positions.len();
        out.video(Kind::Video, t, h, w, cursor);
        Ok(out)
    }

    /// Builds the single-stream packed [`Layout`] (`[Text | RefImage* | TargetImage]`) for
    /// `MiniMax-H3-Image`.
    ///
    /// `h` and `w` are target ImageVAE latent dimensions (`pixels / 16`), and each entry in `refs`
    /// is `[ref_h, ref_w]` in latent units.
    ///
    /// # Errors
    ///
    /// Returns an error if `text`, `h`, or `w` is zero, if `h` or `w` is odd, or if any reference
    /// latent shape is zero or odd.
    pub fn new_image(text: usize, h: usize, w: usize, refs: &[[usize; 2]]) -> Result<Self> {
        ensure!(
            text > 0 && h > 0 && w > 0 && h.is_multiple_of(2) && w.is_multiple_of(2),
            "nonzero text and positive even latent spatial dimensions required"
        );
        let mut out = Self {
            segments: vec![],
            positions: vec![],
            video_start: 0,
            audio_start: 0,
            video_shape: [1, h, w],
            audio_frames: 0,
        };
        out.push(
            Kind::Text,
            (0..text).map(|i| [i as f64, 0.0, 0.0]).collect(),
        );
        let mut cursor = text as f64;
        for &[rh, rw] in refs {
            ensure!(
                rh > 0 && rw > 0 && rh.is_multiple_of(2) && rw.is_multiple_of(2),
                "reference image latent spatial dimensions must be positive and even"
            );
            out.video(Kind::VisualCondition, 1, rh, rw, cursor);
            cursor += 1.0;
        }
        out.audio_start = out.positions.len();
        out.video_start = out.positions.len();
        out.video(Kind::Video, 1, h, w, cursor);
        Ok(out)
    }

    fn push(&mut self, kind: Kind, p: Vec<[f64; 3]>) {
        let start = self.positions.len();
        self.positions.extend(p);
        self.segments.push(Segment {
            start,
            end: self.positions.len(),
            kind,
        });
    }

    fn audio(&mut self, kind: Kind, t: usize, origin: f64, stereo: [f64; 2]) {
        self.push(
            kind,
            stereo
                .into_iter()
                .flat_map(|w| (0..t).map(move |i| [origin + i as f64, 0.0, w]))
                .collect(),
        );
    }

    fn video(&mut self, kind: Kind, t: usize, h: usize, w: usize, origin: f64) {
        let grid = spatial(h, w);
        let mut cursor = origin;
        let mut p = vec![];
        for span in time_spans(t) {
            p.extend(grid.iter().map(|g| [cursor, g[0], g[1]]));
            cursor += span;
        }
        self.push(kind, p);
    }

    /// Computes deduplicated single-time AdaLN timesteps and [`SegmentRow`] assignments for
    /// standard 1-time `FL2VA`/`Ref2VA` checkpoints.
    ///
    /// Returns `(unique_timesteps, segment_rows, video_timestep_idx, audio_timestep_idx)`.
    ///
    /// # Errors
    ///
    /// Returns an error if `text_tags` is provided and its length does not match the [`Kind::Text`]
    /// segment length or any tag exceeds `2`.
    pub fn timesteps(
        &self,
        sigma_v: f32,
        sigma_a: f32,
        text_tags: Option<&[usize]>,
    ) -> Result<(Vec<f32>, Vec<SegmentRow>, usize, usize)> {
        let (pairs, segs, vr, ar) =
            self.timesteps_two_time(sigma_v, sigma_a, sigma_v, sigma_a, text_tags)?;
        Ok((pairs.into_iter().map(|[t, _]| t).collect(), segs, vr, ar))
    }

    /// Computes deduplicated two-time `[t_cur, r_end]` pairs and [`SegmentRow`] assignments for
    /// `HyperFlow-H3-Flash` (`r = t` recovers 1-time behavior).
    ///
    /// Deduplicates `(t, r)` pairs lexicographically so Step 0 (`t_v == t_a == 0.0` with
    /// `r_v != r_a`) preserves distinct video and audio AdaLN modulation rows. Returns
    /// `(unique_pairs, segment_rows, video_pair_idx, audio_pair_idx)`.
    ///
    /// # Errors
    ///
    /// Returns an error if `text_tags` is provided and its length does not match the [`Kind::Text`]
    /// segment length or any tag exceeds `2`.
    pub fn timesteps_two_time(
        &self,
        sigma_v: f32,
        sigma_a: f32,
        sigma_v_next: f32,
        sigma_a_next: f32,
        text_tags: Option<&[usize]>,
    ) -> Result<(Vec<[f32; 2]>, Vec<SegmentRow>, usize, usize)> {
        let tv = 1.0 - sigma_v;
        let rv = 1.0 - sigma_v_next;
        let ta = 1.0 - sigma_a;
        let ra = 1.0 - sigma_a_next;
        let pair = |k| match k {
            Kind::Audio => [ta, ra],
            Kind::AudioCondition => {
                let act = ta.max(1.0);
                [act, act]
            }
            Kind::VisualCondition => {
                let ct = tv.max(0.999);
                [ct, ct]
            }
            _ => [tv, rv],
        };
        let mut pairs = self
            .segments
            .iter()
            .map(|s| pair(s.kind))
            .collect::<Vec<_>>();
        pairs.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
        pairs.dedup();
        let row = |p: [f32; 2]| pairs.iter().position(|x| *x == p).unwrap();
        let mut segs = vec![];
        for s in &self.segments {
            let r = row(pair(s.kind)) * 3;
            if s.kind == Kind::Text
                && let Some(tags) = text_tags
            {
                ensure!(
                    tags.len() == s.end - s.start && tags.iter().all(|&x| x <= 2),
                    "invalid text token tags"
                );
                let mut start = 0;
                while start < tags.len() {
                    let mut end = start + 1;
                    while end < tags.len() && tags[end] == tags[start] {
                        end += 1;
                    }
                    segs.push(SegmentRow {
                        start: s.start + start,
                        end: s.start + end,
                        row: r + tags[start],
                    });
                    start = end;
                }
            } else {
                let tag = match s.kind {
                    Kind::Text => 1,
                    Kind::Audio | Kind::AudioCondition => 2,
                    _ => 0,
                };
                segs.push(SegmentRow {
                    start: s.start,
                    end: s.end,
                    row: r + tag,
                });
            }
        }
        let vr = row([tv, rv]);
        let ar = row([ta, ra]);
        Ok((pairs, segs, vr, ar))
    }

    /// Computes deduplicated single-stream AdaLN timesteps and [`SegmentRow`] assignments for
    /// `MiniMax-H3-Image`.
    ///
    /// Returns `(unique_timesteps, segment_rows, target_image_timestep_idx)`.
    ///
    /// # Errors
    ///
    /// Returns an error if the layout contains audio segments or frames, or if `text_tags` has an
    /// invalid length or tag value (`> 2`).
    pub fn timesteps_image(
        &self,
        sigma: f32,
        text_tags: Option<&[usize]>,
    ) -> Result<(Vec<f32>, Vec<SegmentRow>, usize)> {
        ensure!(
            self.audio_frames == 0
                && !self
                    .segments
                    .iter()
                    .any(|s| matches!(s.kind, Kind::Audio | Kind::AudioCondition)),
            "timesteps_image cannot be used with audio segments"
        );
        let tv = 1.0 - sigma;
        let time = |k| match k {
            Kind::VisualCondition => tv.max(0.999),
            _ => tv,
        };
        let mut ts = self
            .segments
            .iter()
            .map(|s| time(s.kind))
            .collect::<Vec<_>>();
        ts.sort_by(f32::total_cmp);
        ts.dedup();
        let row = |t: f32| ts.iter().position(|x| *x == t).unwrap();
        let mut segs = vec![];
        for s in &self.segments {
            let r = row(time(s.kind)) * 3;
            if s.kind == Kind::Text
                && let Some(tags) = text_tags
            {
                ensure!(
                    tags.len() == s.end - s.start && tags.iter().all(|&x| x <= 2),
                    "invalid text token tags"
                );
                let mut start = 0;
                while start < tags.len() {
                    let mut end = start + 1;
                    while end < tags.len() && tags[end] == tags[start] {
                        end += 1;
                    }
                    segs.push(SegmentRow {
                        start: s.start + start,
                        end: s.start + end,
                        row: r + tags[start],
                    });
                    start = end;
                }
            } else {
                let tag = match s.kind {
                    Kind::Text => 1,
                    _ => 0,
                };
                segs.push(SegmentRow {
                    start: s.start,
                    end: s.end,
                    row: r + tag,
                });
            }
        }
        let vr = row(tv);
        Ok((ts, segs, vr))
    }
}
