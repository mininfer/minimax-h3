//! Tensor-level initialization, prompt refinement and Euler sampling shared by H3 hosts.
use crate::conditioning::{ImagePrepared, Prepared};
use crate::dit::{DitHeadPrestage, DitRunner, pdd_sample_sigmas};
use crate::layout::Layout;
use crate::{DType, Device, Tensor, TensorData, sync_and_cleanup, sync_only};
use anyhow::{Result, ensure};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use std::{path::Path, time::Instant};

/// Rounds `frames` up to the smallest valid 3D VideoVAE frame count `17k + 5` (`frames >= 5`).
///
/// An aligned clip of `17k + 5` frames at 24 fps encodes to `5k + 2` temporal video latent frames.
///
/// # Examples
///
/// ```
/// use minimax_h3::pipeline::align_frames;
///
/// assert_eq!(align_frames(1), 5);
/// assert_eq!(align_frames(39), 39);
/// assert_eq!(align_frames(49), 56);
/// assert_eq!(align_frames(107), 107);
/// ```
pub fn align_frames(frames: usize) -> usize {
    let n = frames.max(5);
    5 + (n - 5).div_ceil(17) * 17
}

/// Generates `points` time-shifted flow-matching noise levels descending from `1.0` to `0.0`.
///
/// Applies the Möbius shift `shift * s / (1 + (shift - 1) * s)` to a symmetric uniform grid `s` on
/// `[1.0, 0.0]`. Passing `points` produces `points - 1` Euler denoising evaluations.
///
/// # Errors
///
/// Returns an error if `points < 2` or `shift <= 0.0`.
///
/// # Examples
///
/// ```
/// use minimax_h3::pipeline::sigmas;
///
/// let grid = sigmas(5, 3.0).unwrap();
/// assert_eq!(grid.len(), 5);
/// assert!((grid[0] - 1.0).abs() < 1e-6);
/// assert_eq!(grid[4], 0.0);
/// ```
pub fn sigmas(points: usize, shift: f32) -> Result<Vec<f32>> {
    ensure!(
        points >= 2 && shift > 0.0,
        "Euler needs >= 2 grid points and a positive shift"
    );
    Ok((0..points)
        .map(|i| {
            let step = -1.0f32 / (points - 1) as f32;
            let s = if i < points / 2 {
                step.mul_add(i as f32, 1.0)
            } else {
                -step * (points - 1 - i) as f32
            };
            shift * s / (1.0 + (shift - 1.0) * s)
        })
        .collect())
}

fn sample_noise<const D: usize>(shape: [usize; D], rng: &mut StdRng, device: &Device) -> Tensor<D> {
    let v = (0..shape.iter().product())
        .map(|_| StandardNormal.sample(rng))
        .collect::<Vec<f32>>();
    Tensor::from_data(TensorData::new(v, shape), device)
}

/// Performs one flow-matching Euler step from noise level `sigma` to `next` given predicted `velocity`.
///
/// Reconstructs `recovered_sigma = 1.0 - (1.0 - sigma)` in `f32` to match PyTorch's timestep
/// round-trip rounding before interpolating between `denoised` and `sample` by `next / sigma`.
pub fn euler_step<const D: usize>(
    sample: Tensor<D>,
    velocity: Tensor<D>,
    sigma: f32,
    next: f32,
) -> Tensor<D> {
    let timestep = 1.0 - sigma;
    let recovered_sigma = 1.0 - timestep;
    let denoised = sample.clone() + velocity * recovered_sigma;
    let ratio = next / sigma;
    sample * ratio + denoised * (1.0 - ratio)
}

/// Create or validate both initial latents. A supplied latent consumes no RNG samples.
pub fn initial_av(
    width: usize,
    height: usize,
    frames: usize,
    seed: u64,
    video: Option<Tensor<5>>,
    audio: Option<Tensor<4>>,
    device: &Device,
) -> Result<(Tensor<5>, Tensor<4>)> {
    ensure!(
        width > 0 && height > 0 && width.is_multiple_of(32) && height.is_multiple_of(32),
        "canvas ({width}x{height}) must be positive multiples of 32"
    );
    ensure!(frames > 0, "frame count must be positive");
    let frames = align_frames(frames);
    let vt = (frames - 5) / 17 * 5 + 2;
    let at = (frames as f64 / 24.0 * 40.0).round() as usize;
    let video_shape = [1, 24, vt, height / 16, width / 16];
    let audio_shape = [1, 32, 2, at];
    let mut rng = StdRng::seed_from_u64(seed);
    let video = video.unwrap_or_else(|| sample_noise(video_shape, &mut rng, device));
    ensure!(
        video.dims() == video_shape,
        "video latent shape {:?} != {video_shape:?}",
        video.dims()
    );
    let audio = audio.unwrap_or_else(|| sample_noise(audio_shape, &mut rng, device));
    ensure!(
        audio.dims() == audio_shape,
        "audio latent shape {:?} != {audio_shape:?}",
        audio.dims()
    );
    Ok((video, audio))
}

/// Create or validate the initial H3-Image latent for the resolved output canvas.
pub fn initial_image(
    width: usize,
    height: usize,
    seed: u64,
    image: Option<Tensor<5>>,
    device: &Device,
) -> Result<Tensor<5>> {
    ensure!(
        width > 0 && height > 0 && width.is_multiple_of(32) && height.is_multiple_of(32),
        "canvas ({width}x{height}) must be positive multiples of 32"
    );
    let shape = [1, 24, 1, height / 16, width / 16];
    let image =
        image.unwrap_or_else(|| sample_noise(shape, &mut StdRng::seed_from_u64(seed), device));
    ensure!(
        image.dims() == shape,
        "image latent shape {:?} != {shape:?}",
        image.dims()
    );
    Ok(image)
}

/// Checkpoint, execution precision and number of sigma grid points for either sampler.
pub struct SamplingOptions<'a> {
    pub dit: &'a Path,
    pub dtype: DType,
    pub stream_weights: bool,
    pub steps: usize,
}

/// Callbacks run on the caller's thread. Returning an error stops sampling immediately.
pub enum SamplingProgress<'a> {
    Refiner {
        steps: usize,
    },
    Denoise,
    Step {
        completed: usize,
        total: usize,
        seconds: f64,
        visual: &'a Tensor<5>,
        audio: Option<&'a Tensor<4>>,
    },
}

/// Final video/audio latents and the actual schedule selected by the checkpoint.
pub struct AvSample {
    pub video: Tensor<5>,
    pub audio: Tensor<4>,
    pub video_sigmas: Vec<f32>,
    pub audio_sigmas: Vec<f32>,
    pub two_time: bool,
    pub weight_load_seconds: f64,
    pub refiner_seconds: f64,
}

/// Final image latent, the checkpoint's PDD grid and the sampled sigma schedule.
pub struct ImageSample {
    pub image: Tensor<5>,
    pub pdd_steps: usize,
    pub pdd_grid: Vec<f32>,
    pub sigmas: Vec<f32>,
    pub weight_load_seconds: f64,
    pub refiner_seconds: f64,
}

/// Refine the prompt once and advance both AV latents using the checkpoint's schedules.
pub fn sample_av(
    options: SamplingOptions<'_>,
    prepared: Prepared,
    mut video: Tensor<5>,
    mut audio: Tensor<4>,
    prestage: Option<DitHeadPrestage>,
    device: &Device,
    mut progress: impl FnMut(SamplingProgress<'_>) -> Result<()>,
) -> Result<AvSample> {
    let [_, _, vt, h, w] = video.dims();
    let layout = Layout::new(
        prepared.text.dims()[0],
        vt,
        h,
        w,
        audio.dims()[3],
        &prepared.conditions,
    )?;
    let (mut dit, text, weight_load_seconds, refiner_seconds, (points, vs, audio_sigmas)) =
        DitRunner::load_for_sampling(
            options.dit,
            options.dtype,
            options.stream_weights,
            prepared.text,
            device,
            prestage,
            |config| {
                let schedule = config.av_schedules(options.steps)?;
                progress(SamplingProgress::Refiner {
                    steps: schedule.0 - 1,
                })?;
                Ok(schedule)
            },
        )?;
    let total = points - 1;
    let two_time = dit.config.two_time;
    progress(SamplingProgress::Denoise)?;
    for i in 0..total {
        let start = Instant::now();
        let (v, a) = dit.forward_step(
            video.clone(),
            audio.clone(),
            text.clone(),
            &layout,
            [vs[i], audio_sigmas[i]],
            [vs[i + 1], audio_sigmas[i + 1]],
            prepared.visual.clone(),
            prepared.audio.clone(),
            Some(&prepared.tags),
        )?;
        video = euler_step(video, v, vs[i], vs[i + 1]);
        audio = euler_step(audio, a, audio_sigmas[i], audio_sigmas[i + 1]);
        if i == 0 || options.stream_weights {
            sync_and_cleanup(device)?;
        }
        // The readback completes the step before timing, tracing or cancellation.
        check_sample(&video, i)?;
        progress(SamplingProgress::Step {
            completed: i + 1,
            total,
            seconds: start.elapsed().as_secs_f64(),
            visual: &video,
            audio: Some(&audio),
        })?;
    }
    Ok(AvSample {
        video,
        audio,
        video_sigmas: vs,
        audio_sigmas,
        two_time,
        weight_load_seconds,
        refiner_seconds,
    })
}

/// Refine the prompt once and sample an H3-Image latent on the PDD grid.
pub fn sample_image(
    options: SamplingOptions<'_>,
    prepared: ImagePrepared,
    mut image: Tensor<5>,
    device: &Device,
    mut progress: impl FnMut(SamplingProgress<'_>) -> Result<()>,
) -> Result<ImageSample> {
    let [_, _, _, h, w] = image.dims();
    let layout = Layout::new_image(prepared.text.dims()[0], h, w, &prepared.ref_latents)?;
    let (mut dit, text, weight_load_seconds, refiner_seconds, (pdd_steps, pdd_grid, sigmas)) =
        DitRunner::load_for_sampling(
            options.dit,
            options.dtype,
            options.stream_weights,
            prepared.text,
            device,
            None,
            |config| {
                let (pdd_steps, pdd_grid) = config.pdd_schedule();
                let points = if options.steps == 0 {
                    pdd_steps + 1
                } else {
                    options.steps
                };
                let sigmas = pdd_sample_sigmas(points, &pdd_grid)?;
                progress(SamplingProgress::Refiner { steps: points - 1 })?;
                Ok((pdd_steps, pdd_grid, sigmas))
            },
        )?;
    let total = sigmas.len() - 1;
    progress(SamplingProgress::Denoise)?;
    for i in 0..total {
        let start = Instant::now();
        let v = dit.forward_image(
            image.clone(),
            text.clone(),
            &layout,
            sigmas[i],
            sigmas[i + 1],
            &pdd_grid,
            prepared.visual.clone(),
            Some(&prepared.tags),
        )?;
        image = euler_step(image, v, sigmas[i], sigmas[i + 1]);
        if i == 0 || options.stream_weights {
            sync_and_cleanup(device)?;
        } else {
            sync_only(device)?;
        }
        check_sample(&image, i)?;
        progress(SamplingProgress::Step {
            completed: i + 1,
            total,
            seconds: start.elapsed().as_secs_f64(),
            visual: &image,
            audio: None,
        })?;
    }
    Ok(ImageSample {
        image,
        pdd_steps,
        pdd_grid,
        sigmas,
        weight_load_seconds,
        refiner_seconds,
    })
}

fn check_sample(latent: &Tensor<5>, step: usize) -> Result<()> {
    let data = latent
        .clone()
        .slice([0..1, 0..1, 0..1, 0..1, 0..1])
        .try_into_data()?;
    let first = data
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?[0];
    ensure!(
        first.is_finite(),
        "non-finite denoiser output at step {}",
        step + 1
    );
    Ok(())
}
