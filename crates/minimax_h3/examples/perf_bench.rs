//! Isolated component (`dit`, `video-vae`) and Layer-0 operator (`operators`) benchmark
//! harness for `minimax_h3`. Leaves production `main.rs` and `pipeline::Generate` untouched.
use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use cubecl::logging::{Execution, ExecutionKind, ExecutionObservation, ExecutionObserver, Measurement, TimingMethod, TimingRequest};
use minimax_h3::{
    DType, Tensor, TensorData, device,
    dit::{Dit, DitRunner, LinearProj, pdd_sample_sigmas},
    io,
    layout::{Condition, Layout},
    norm::GroupNorm,
    ops,
    pipeline::{Generate, euler_step},
    sync_and_cleanup, sync_only,
    visual_vae::VideoVae,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Instant,
};

#[derive(Parser, Debug)]
#[command(about = "Isolated DiT, VideoVAE, and Layer-0 operator benchmark runner")]
struct Args {
    /// Existing completed E2E case directory containing `request.json` and exported `.safetensors`
    #[arg(long)]
    run: PathBuf,
    /// Output directory for `run.json` and isolated output tensors
    #[arg(long)]
    out: PathBuf,
    /// Benchmark target: `dit`, `video-vae`, or `operators`
    #[arg(long)]
    kind: String,
    /// Optional DiT checkpoint override (`.safetensors`, `.gguf`, or sharded directory)
    #[arg(long)]
    dit: Option<PathBuf>,
    /// Number of timed warm repetitions (`video-vae` default 3, `operators` default 7)
    #[arg(long, default_value_t = 3)]
    repeats: usize,
    /// Extra untimed warmups after the recorded Cold 1st call
    #[arg(long, default_value_t = 0)]
    warmup: usize,
    /// Optional Euler grid points override for `--kind dit` (`steps=2` = 1 evaluation, `0` = model default)
    #[arg(long)]
    steps: Option<usize>,
    /// Optional compute dtype override (`bf16` or `f32`)
    #[arg(long)]
    dtype: Option<String>,
    /// Optional `stream_weights` override (`true` or `false`)
    #[arg(long)]
    stream: Option<bool>,
    /// Save per-step latents under `steps/` in `--kind dit`
    #[arg(long)]
    trace_steps: bool,
    /// Replay individual AV steps backwards using the supplied reference's saved inputs.
    #[arg(long, requires = "run")]
    reference_steps: Option<PathBuf>,
    /// Run the AV denoiser trajectory with the supplied post-refiner context.
    #[arg(long, conflicts_with = "reference_steps")]
    refined_text: Option<PathBuf>,
    /// Export deterministic FF1-activation and gated FF2 outputs for numerical A/B outside timing.
    #[arg(long)]
    save_operator_outputs: bool,
    /// Profile a separate warmed first DiT step or VideoVAE decode, outside the benchmark timer.
    #[arg(long, alias = "audit-vae", conflicts_with = "reference_steps")]
    audit_dispatch: bool,
}

fn parse_dtype(s: &str) -> Result<DType> {
    match s {
        "bf16" => Ok(DType::BF16),
        "f32" => Ok(DType::F32),
        _ => bail!("dtype must be 'bf16' or 'f32', got '{s}'"),
    }
}

fn median(vals: &[f64]) -> f64 {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = s.len() / 2;
    if s.len() % 2 == 1 {
        s[mid]
    } else {
        0.5 * (s[mid - 1] + s[mid])
    }
}

fn percentile(vals: &[f64], p: f64) -> f64 {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let idx = ((s.len() - 1) as f64 * p).round() as usize;
    s[idx.min(s.len() - 1)]
}

/// Deterministic bit-exact synthetic tensor in `[-1.0, 1.0]` matching the Python worker's generator.
fn deterministic_fixture<const D: usize>(
    shape: [usize; D],
    seed: u32,
    dtype: DType,
    dev: &minimax_h3::Device,
) -> Tensor<D> {
    let n: usize = shape.iter().product();
    let values: Vec<f32> = (0..n)
        .map(|i| {
            let mut w = (i as u32)
                .wrapping_mul(747_796_405)
                .wrapping_add(seed.wrapping_mul(2_891_336_453));
            w = (w ^ (w >> 16)).wrapping_mul(2_246_822_519);
            w ^= w >> 13;
            f32::from_bits(0x3f80_0000 | (w >> 9)) * 2.0 - 3.0
        })
        .collect();
    Tensor::<D>::from_data(TensorData::new(values, shape), dev).cast(dtype)
}

fn run_dit(args: &Args, req: &Generate) -> Result<()> {
    let dev = device();
    let dtype_str = args.dtype.as_deref().unwrap_or(&req.dtype);
    let dtype = parse_dtype(dtype_str)?;
    let stream_weights = args.stream.unwrap_or(req.stream_weights);
    let req_steps = args.steps.unwrap_or(req.steps);
    ensure!(req_steps == 0 || req_steps >= 2, "steps must be 0 or >= 2");
    let dit_path = args.dit.clone().unwrap_or_else(|| req.dit.clone());

    std::fs::create_dir_all(&args.out)?;
    let mut resolved_req = req.clone();
    resolved_req.dit = dit_path.clone();
    resolved_req.steps = req_steps;
    resolved_req.dtype = dtype_str.to_string();
    resolved_req.stream_weights = stream_weights;
    std::fs::write(
        args.out.join("request.json"),
        serde_json::to_vec_pretty(&resolved_req)?,
    )?;

    let text = io::load::<2>(&args.run.join("text.safetensors"), "output", &dev)?;
    let cond_json: Value =
        serde_json::from_slice(&std::fs::read(args.run.join("conditioning.json"))?)?;
    let tags: Vec<usize> = serde_json::from_value(cond_json["tags"].clone())?;
    let v_cond_path = args.run.join("visual-condition.safetensors");
    let a_cond_path = args.run.join("audio-condition.safetensors");
    let visual_cond = v_cond_path
        .is_file()
        .then(|| io::load::<2>(&v_cond_path, "input", &dev))
        .transpose()?;
    let audio_cond = a_cond_path
        .is_file()
        .then(|| io::load::<2>(&a_cond_path, "input", &dev))
        .transpose()?;

    if req.family == "image" {
        let mut image = io::load::<5>(&args.run.join("noise/image.safetensors"), "input", &dev)?;
        let [_, _, _, h_lat, w_lat] = image.dims();
        let ref_latents: Vec<[usize; 2]> =
            serde_json::from_value(cond_json["ref_latents"].clone()).unwrap_or_default();
        let layout = Layout::new_image(text.dims()[0], h_lat, w_lat, &ref_latents)?;

        let noise_out = args.out.join("noise");
        std::fs::create_dir_all(&noise_out)?;
        io::save(&noise_out.join("image.safetensors"), "input", &image)?;

        sync_and_cleanup(&dev)?;
        let started = Instant::now();
        eprintln!("H3_STAGE weight_load");
        let (mut dit, text_ref, upload_seconds, refiner_seconds) =
            DitRunner::load_with_prompt(&dit_path, dtype, stream_weights, text, &dev)?;

        let (pdd_steps, pdd_grid) = dit.config.pdd_schedule();
        let steps = if req_steps == 0 {
            pdd_steps + 1
        } else {
            req_steps
        };
        let schedule = pdd_sample_sigmas(steps, &pdd_grid)?;

        let mut step = |image: Tensor<5>, i: usize| -> Result<Tensor<5>> {
            let v = dit.forward_image(
                image.clone(),
                text_ref.clone(),
                &layout,
                schedule[i],
                schedule[i + 1],
                &pdd_grid,
                visual_cond.clone(),
                Some(&tags),
            )?;
            Ok(euler_step(image, v, schedule[i], schedule[i + 1]))
        };
        eprintln!("H3_STAGE denoise");
        let mut timings = Vec::with_capacity(steps - 1);
        for i in 0..steps - 1 {
            let t0 = Instant::now();
            image = step(image, i)?;
            if i == 0 || stream_weights {
                sync_and_cleanup(&dev)?;
            } else {
                sync_only(&dev)?;
            }
            timings.push(t0.elapsed().as_secs_f64());
            eprintln!("denoise {}/{}: {:.3}s", i + 1, steps - 1, timings[i]);
            if args.trace_steps {
                let trace = args.out.join("steps");
                std::fs::create_dir_all(&trace)?;
                io::save(
                    &trace.join(format!("{i}-image.safetensors")),
                    "output",
                    &image,
                )?;
            }
        }
        let total_seconds = started.elapsed().as_secs_f64();
        io::save(&args.out.join("image-latent.safetensors"), "input", &image)?;
        let dispatch = if args.audit_dispatch {
            let x = io::load(&noise_out.join("image.safetensors"), "input", &dev)?;
            Some(audit_dispatch(&dev, || step(x, 0))?)
        } else {
            None
        };

        let report = json!({
            "backend": minimax_h3::backend_name(&dev),
            "kind": "dit",
            "family": "image",
            "canvas": [w_lat * 16, h_lat * 16],
            "frames": 1,
            "requested_frames": 1,
            "stream_weights": stream_weights,
            "grid_points": steps,
            "model_evaluations": steps - 1,
            "weight_load_seconds": upload_seconds,
            "refiner_seconds": refiner_seconds,
            "denoise_seconds": timings,
            "dispatch_audit": dispatch,
            "total_seconds": total_seconds,
            "precision": { "dit": dtype_str, "adaln_input_output": "f32" },
        });
        std::fs::write(
            args.out.join("run.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    let mut video = io::load::<5>(&args.run.join("noise/video.safetensors"), "input", &dev)?;
    let mut audio = io::load::<4>(&args.run.join("noise/audio.safetensors"), "input", &dev)?;
    let [_, _, vt, h_lat, w_lat] = video.dims();
    let at = audio.dims()[3];
    let conditions: Vec<Condition> = serde_json::from_value(cond_json["conditions"].clone())?;
    let layout = Layout::new(text.dims()[0], vt, h_lat, w_lat, at, &conditions)?;

    let noise_out = args.out.join("noise");
    std::fs::create_dir_all(&noise_out)?;
    io::save(&noise_out.join("video.safetensors"), "input", &video)?;
    io::save(&noise_out.join("audio.safetensors"), "input", &audio)?;

    sync_and_cleanup(&dev)?;
    let started = Instant::now();
    eprintln!("H3_STAGE weight_load");
    let (mut dit, text_ref, upload_seconds, refiner_seconds) =
        DitRunner::load_with_prompt(&dit_path, dtype, stream_weights, text, &dev)?;
    let two_time = dit.config.two_time;
    let (steps, vs, as_) = dit.config.av_schedules(req_steps)?;

    let text_ref = if let Some(path) = &args.refined_text {
        let reference = io::load::<2>(path, "output", &dev)?;
        ensure!(
            reference.dims() == text_ref.dims(),
            "refined text shape differs"
        );
        reference
    } else {
        text_ref
    };
    if let Some(trace) = &args.reference_steps {
        let reference_text =
            io::load::<2>(&trace.join("refined-text.safetensors"), "output", &dev)?;
        let refiner = io::compare(&text_ref, &reference_text)?;
        std::fs::write(
            args.out.join("refiner-comparison.json"),
            serde_json::to_vec_pretty(&refiner)?,
        )?;
        let reference_condition = |name: &str| {
            let path = trace.join(format!("{name}-condition.safetensors"));
            path.is_file()
                .then(|| io::load::<2>(&path, "input", &dev))
                .transpose()
        };
        let reference_visual = reference_condition("visual")?;
        let reference_audio = reference_condition("audio")?;
        ensure!(
            reference_visual.is_some() == visual_cond.is_some()
                && reference_audio.is_some() == audio_cond.is_some(),
            "reference must provide every active conditioning tensor"
        );
        let imp: Value = serde_json::from_slice(&std::fs::read(trace.join("conditioning.json"))?)?;
        ensure!(
            imp["tags"] == cond_json["tags"],
            "reference token tags differ"
        );
        let schedule: [Vec<f32>; 2] =
            serde_json::from_slice(&std::fs::read(trace.join("sigmas.json"))?)?;
        ensure!(
            schedule.iter().all(|sigmas| sigmas.len() == steps),
            "reference schedule length differs"
        );
        let mut observations = Vec::new();
        for i in (0..steps - 1).rev() {
            let (x, a) = if i == 0 {
                (video.clone(), audio.clone())
            } else {
                (
                    io::load::<5>(
                        &trace.join(format!("{}-video.safetensors", i - 1)),
                        "output",
                        &dev,
                    )?,
                    io::load::<4>(
                        &trace.join(format!("{}-audio.safetensors", i - 1)),
                        "output",
                        &dev,
                    )?,
                )
            };
            let sigmas = [schedule[0][i], schedule[1][i]];
            let next = [schedule[0][i + 1], schedule[1][i + 1]];
            let (vpred, apred) = dit.forward_step(
                x.clone(),
                a.clone(),
                reference_text.clone(),
                &layout,
                sigmas,
                next,
                reference_visual.clone(),
                reference_audio.clone(),
                Some(&tags),
            )?;
            // Comfy subtracts its predicted velocity; H3 adds its signed velocity.
            let vvel = io::compare(
                &vpred.clone().neg(),
                &io::load::<5>(
                    &trace.join(format!("{i}-video-velocity.safetensors")),
                    "output",
                    &dev,
                )?,
            )?;
            let avel = io::compare(
                &apred.clone().neg(),
                &io::load::<4>(
                    &trace.join(format!("{i}-audio-velocity.safetensors")),
                    "output",
                    &dev,
                )?,
            )?;
            let vo = euler_step(x, vpred, sigmas[0], next[0]);
            let ao = euler_step(a, apred, sigmas[1], next[1]);
            let vm = io::compare(
                &vo,
                &io::load::<5>(
                    &trace.join(format!("{i}-video.safetensors")),
                    "output",
                    &dev,
                )?,
            )?;
            let am = io::compare(
                &ao,
                &io::load::<4>(
                    &trace.join(format!("{i}-audio.safetensors")),
                    "output",
                    &dev,
                )?,
            )?;
            let pass = [&vm, &am]
                .iter()
                .all(|m| m.relative_l2 <= 0.05 && m.cosine >= 0.999);
            eprintln!(
                "reference step {}: audio L2={} video L2={} pass={pass}",
                i + 1,
                am.relative_l2,
                vm.relative_l2
            );
            observations.push(json!({"step":i+1,"sigmas":sigmas,"next_sigmas":next,"video":vm,"audio":am,"video_velocity":vvel,"audio_velocity":avel,"pass":pass}));
            std::fs::write(
                args.out.join("step-comparison.json"),
                serde_json::to_vec_pretty(&observations)?,
            )?;
            if !pass {
                break;
            }
        }
        return Ok(());
    }

    let mut step = |video: Tensor<5>, audio: Tensor<4>, i: usize| -> Result<_> {
        let (v, a) = dit.forward_step(
            video.clone(),
            audio.clone(),
            text_ref.clone(),
            &layout,
            [vs[i], as_[i]],
            [vs[i + 1], as_[i + 1]],
            visual_cond.clone(),
            audio_cond.clone(),
            Some(&tags),
        )?;
        Ok((
            euler_step(video, v, vs[i], vs[i + 1]),
            euler_step(audio, a, as_[i], as_[i + 1]),
        ))
    };
    eprintln!("H3_STAGE denoise");
    let mut timings = Vec::with_capacity(steps - 1);
    for i in 0..steps - 1 {
        let t0 = Instant::now();
        (video, audio) = step(video, audio, i)?;
        if i == 0 || stream_weights {
            sync_and_cleanup(&dev)?;
        } else {
            sync_only(&dev)?;
        }
        timings.push(t0.elapsed().as_secs_f64());
        eprintln!("denoise {}/{}: {:.3}s", i + 1, steps - 1, timings[i]);
        if args.trace_steps {
            let trace = args.out.join("steps");
            std::fs::create_dir_all(&trace)?;
            io::save(
                &trace.join(format!("{i}-video.safetensors")),
                "output",
                &video,
            )?;
            io::save(
                &trace.join(format!("{i}-audio.safetensors")),
                "output",
                &audio,
            )?;
        }
    }
    let total_seconds = started.elapsed().as_secs_f64();

    io::save(&args.out.join("video-latent.safetensors"), "input", &video)?;
    io::save(&args.out.join("audio-latent.safetensors"), "input", &audio)?;
    let dispatch = if args.audit_dispatch {
        let v = io::load(&noise_out.join("video.safetensors"), "input", &dev)?;
        let a = io::load(&noise_out.join("audio.safetensors"), "input", &dev)?;
        Some(audit_dispatch(&dev, || step(v, a, 0))?)
    } else {
        None
    };

    let report = json!({
        "backend": minimax_h3::backend_name(&dev),
        "kind": "dit",
        "family": req.family,
        "canvas": [req.width, req.height],
        "frames": req.frames,
        "requested_frames": req.frames,
        "stream_weights": stream_weights,
        "sampler": if two_time {
            "HyperFlow two-time dual-schedule Euler"
        } else {
            "official dual-schedule Euler"
        },
        "two_time": two_time,
        "shared_refined_text": args.refined_text,
        "grid_points": steps,
        "model_evaluations": steps - 1,
        "weight_load_seconds": upload_seconds,
        "refiner_seconds": refiner_seconds,
        "denoise_seconds": timings,
        "dispatch_audit": dispatch,
        "total_seconds": total_seconds,
        "precision": { "dit": dtype_str, "adaln_input_output": "f32" },
    });
    std::fs::write(
        args.out.join("run.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn run_video_vae(args: &Args, req: &Generate) -> Result<()> {
    ensure!(args.repeats > 0, "repeats must be >= 1");
    let dev = device();
    std::fs::create_dir_all(&args.out)?;
    std::fs::write(
        args.out.join("request.json"),
        serde_json::to_vec_pretty(req)?,
    )?;

    let z_path = args.run.join("video-latent.safetensors");
    ensure!(z_path.is_file(), "missing {}", z_path.display());
    let z = io::load::<5>(&z_path, "input", &dev)?;
    sync_and_cleanup(&dev)?;

    let started = Instant::now();
    eprintln!("H3_STAGE weight_load");
    let t_load = Instant::now();
    let vae = VideoVae::load_decoder(&req.video_vae, &dev)?;
    sync_and_cleanup(&dev)?;
    let load_seconds = t_load.elapsed().as_secs_f64();

    eprintln!("H3_STAGE video_decode");
    let t_first = Instant::now();
    let first_out = vae.decode(z.clone())?;
    sync_and_cleanup(&dev)?;
    let first_seconds = t_first.elapsed().as_secs_f64();
    eprintln!(
        "denoise 1/{}: {:.3}s (cold)",
        1 + args.repeats,
        first_seconds
    );
    drop(first_out);
    sync_and_cleanup(&dev)?;

    for _ in 0..args.warmup {
        let tmp = vae.decode(z.clone())?;
        sync_and_cleanup(&dev)?;
        drop(tmp);
    }

    let mut warm_seconds = Vec::with_capacity(args.repeats);
    let mut last_pixels = None;
    for r in 0..args.repeats {
        let tw = Instant::now();
        let y = vae.decode(z.clone())?;
        sync_and_cleanup(&dev)?;
        let elapsed = tw.elapsed().as_secs_f64();
        warm_seconds.push(elapsed);
        eprintln!(
            "denoise {}/{}: {:.3}s (warm)",
            r + 2,
            1 + args.repeats,
            elapsed
        );
        last_pixels = Some(y);
    }
    let total_seconds = started.elapsed().as_secs_f64();

    let pixels = last_pixels.context("missing decoded pixels")?;
    let frames = pixels.dims()[2];
    io::save(&args.out.join("pixels.safetensors"), "output", &pixels)?;

    drop(pixels);
    let dispatch = if args.audit_dispatch {
        eprintln!("H3_STAGE video_decode_dispatch_audit");
        Some(audit_dispatch(&dev, || vae.decode(z.clone()))?)
    } else {
        None
    };

    let mut all_calls = Vec::with_capacity(1 + warm_seconds.len());
    all_calls.push(first_seconds);
    all_calls.extend_from_slice(&warm_seconds);
    let warm_med = median(&warm_seconds);

    let report = json!({
        "backend": minimax_h3::backend_name(&dev),
        "kind": "video-vae",
        "family": req.family,
        "canvas": [req.width, req.height],
        "frames": frames,
        "requested_frames": frames,
        "stream_weights": false,
        "grid_points": 2 + args.repeats,
        "model_evaluations": 1 + args.repeats,
        "weight_load_seconds": load_seconds,
        "dispatch_audit": dispatch,
        "vae_first_seconds": first_seconds,
        "vae_warm_seconds": warm_seconds,
        "video_decode_seconds": warm_med,
        "denoise_seconds": all_calls,
        "total_seconds": total_seconds,
        "precision": { "dit": req.dtype, "vae": "f32" },
    });
    std::fs::write(
        args.out.join("run.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[derive(Default, serde::Serialize)]
struct KernelSample {
    launches: usize,
    measurements: usize,
    device_ms: Option<f64>,
    system_ms: Option<f64>,
}

#[derive(Default)]
struct KernelAudit(Mutex<BTreeMap<&'static str, KernelSample>>);

impl ExecutionObserver for KernelAudit {
    fn observe(&self, execution: &Execution) {
        if let ExecutionKind::Kernel { name, .. } = execution.kind {
            self.0.lock().unwrap().entry(name).or_default().launches += 1;
        }
    }

    fn timing(&self) -> TimingRequest {
        TimingRequest::Resolved
    }

    fn observe_measurement(&self, execution: &Execution, measurement: Measurement) {
        let (
            ExecutionKind::Kernel { name: kernel, .. },
            Measurement::Read { duration, method, .. },
        ) = (&execution.kind, measurement)
        else {
            return;
        };
        let mut samples = self.0.lock().unwrap();
        let sample = samples.entry(kernel).or_default();
        sample.measurements += 1;
        let ms = match method {
            TimingMethod::Device => &mut sample.device_ms,
            TimingMethod::System => &mut sample.system_ms,
        };
        *ms.get_or_insert(0.) += duration.as_secs_f64() * 1e3;
    }
}

/// Keep compiler-generated crate/module prefixes and the precision/epilogue families
/// explicitly named by the linear backend. Unknown entry points retain their own name.
fn kernel_family(name: &str) -> &str {
    if name.starts_with("mpp_f16w_f32_") && name.ends_with("_ls_res") {
        return "mpp_f16w_f32_layerscale_residual";
    }
    for family in [
        "mpp_f32_ozaki3",
        "mpp_f16w_swiglu_f32",
        "mpp_f16w_f32",
        "mpp_bf16w_f32",
    ] {
        if name.starts_with(family) {
            return family;
        }
    }
    let path = name.split('<').next().unwrap_or(name);
    path.split("::")
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(name)
}

fn audit_dispatch<T>(dev: &minimax_h3::Device, f: impl FnOnce() -> Result<T>) -> Result<Value> {
    sync_only(dev)?;
    let counts = Arc::new(KernelAudit::default());
    let watch = ExecutionObservation::new(counts.clone());
    let start = Instant::now();
    let value = f()?;
    let host_return_ms = start.elapsed().as_secs_f64() * 1000.;
    let wait = Instant::now();
    sync_only(dev)?;
    let flush_wait_ms = wait.elapsed().as_secs_f64() * 1000.;
    drop(watch);
    drop(value);
    let launches = counts.0.lock().unwrap();
    let mut families = BTreeMap::<&str, KernelSample>::new();
    for (name, row) in launches.iter() {
        let family = families.entry(kernel_family(name)).or_default();
        family.launches += row.launches;
        family.measurements += row.measurements;
        if let Some(ms) = row.device_ms {
            *family.device_ms.get_or_insert(0.) += ms;
        }
        if let Some(ms) = row.system_ms {
            *family.system_ms.get_or_insert(0.) += ms;
        }
    }
    Ok(json!({
        "kernels": &*launches, "families": families,
        "timing_policy": "separate warmed call with per-launch timing; serialized measurements",
        "host_call_ms": host_return_ms,
        "flush_and_wait_ms": flush_wait_ms
    }))
}

fn bench_op<F, T>(
    dev: &minimax_h3::Device,
    name: &str,
    warmup: usize,
    repeats: usize,
    mut f: F,
) -> Result<Value>
where
    F: FnMut() -> T,
{
    sync_and_cleanup(dev)?;
    let t0 = Instant::now();
    let first = f();
    sync_and_cleanup(dev)?;
    let first_ms = t0.elapsed().as_secs_f64() * 1000.0;
    drop(first);

    for _ in 0..warmup {
        let y = f();
        sync_and_cleanup(dev)?;
        drop(y);
    }

    let mut warm_ms = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let tw = Instant::now();
        let y = f();
        sync_and_cleanup(dev)?;
        warm_ms.push(tw.elapsed().as_secs_f64() * 1000.0);
        drop(y);
    }
    let dispatch = audit_dispatch(dev, || Ok(f()))?;
    let med = median(&warm_ms);
    let p10 = percentile(&warm_ms, 0.10);
    let p90 = percentile(&warm_ms, 0.90);
    eprintln!("  {name:<16} first={first_ms:7.2}ms | warm_med={med:7.2}ms [{p10:.2}, {p90:.2}]");
    Ok(json!({
        "first_ms": first_ms,
        "warm_ms": warm_ms,
        "median_ms": med,
        "p10_ms": p10,
        "p90_ms": p90,
        "dispatch_audit": dispatch,
    }))
}

fn run_operators(args: &Args, req: &Generate) -> Result<()> {
    let dev = device();
    let dtype_str = args.dtype.as_deref().unwrap_or(&req.dtype);
    let dtype = parse_dtype(dtype_str)?;
    let repeats = args.repeats.max(5);
    let warmup = args.warmup.max(1);
    let dit_path = args.dit.clone().unwrap_or_else(|| req.dit.clone());

    std::fs::create_dir_all(&args.out)?;
    let mut resolved_req = req.clone();
    resolved_req.dit = dit_path.clone();
    std::fs::write(
        args.out.join("request.json"),
        serde_json::to_vec_pretty(&resolved_req)?,
    )?;

    let text = io::load::<2>(&args.run.join("text.safetensors"), "output", &dev)?;
    let cond: Value = serde_json::from_slice(&std::fs::read(args.run.join("conditioning.json"))?)?;
    let tags: Vec<usize> = serde_json::from_value(cond["tags"].clone())?;
    let layout = if req.family == "image" {
        let image = io::load::<5>(&args.run.join("noise/image.safetensors"), "input", &dev)?;
        let [_, _, _, hl, wl] = image.dims();
        let refs: Vec<[usize; 2]> =
            serde_json::from_value(cond["ref_latents"].clone()).unwrap_or_default();
        Layout::new_image(text.dims()[0], hl, wl, &refs)?
    } else {
        let video = io::load::<5>(&args.run.join("noise/video.safetensors"), "input", &dev)?;
        let audio = io::load::<4>(&args.run.join("noise/audio.safetensors"), "input", &dev)?;
        let [_, _, vt, hl, wl] = video.dims();
        let conds: Vec<Condition> = serde_json::from_value(cond["conditions"].clone())?;
        Layout::new(text.dims()[0], vt, hl, wl, audio.dims()[3], &conds)?
    };
    let s = layout.positions.len();
    let [vt, h_lat, w_lat] = layout.video_shape;
    drop(text);

    eprintln!("H3_STAGE weight_load (blocks.0 only, seq={s}, dtype={dtype_str})");
    let t_load = Instant::now();
    let (cfg, blk) = Dit::load_single_block(&dit_path, 0, dtype, &dev)?;
    sync_and_cleanup(&dev)?;
    let load_seconds = t_load.elapsed().as_secs_f64();

    // Use the second evaluation when available: its video/audio timesteps may differ.
    let (ts_count, segments) = if req.family == "image" {
        let (pdd_steps, pdd_grid) = cfg.pdd_schedule();
        let n = if req.steps == 0 {
            pdd_steps + 1
        } else {
            req.steps
        };
        let sigmas = pdd_sample_sigmas(n, &pdd_grid)?;
        let (values, segments, _) = layout.timesteps_image(sigmas[1.min(n - 2)], Some(&tags))?;
        (values.len(), segments)
    } else {
        let (n, vs, as_) = cfg.av_schedules(req.steps)?;
        let i = 1.min(n - 2);
        let next = if cfg.two_time { i + 1 } else { i };
        let (pairs, segments, _, _) =
            layout.timesteps_two_time(vs[i], as_[i], vs[next], as_[next], Some(&tags))?;
        (pairs.len(), segments)
    };
    let mut triples: Vec<(usize, usize, usize)> = Vec::new();
    for segment in &segments {
        if let Some(last) = triples.last_mut()
            && last.1 == segment.start
            && last.2 == segment.row
        {
            last.1 = segment.end;
        } else {
            triples.push((segment.start, segment.end, segment.row));
        }
    }
    let m = deterministic_fixture([ts_count * 3, 6, cfg.hidden_size], 11, dtype, &dev);
    let emb = deterministic_fixture(
        [ts_count, blk.adaln_proj.linear.in_features()],
        12,
        DType::F32,
        &dev,
    );
    let heads = cfg.attn_dim / cfg.head_dim;
    let rot_half = cfg.rope_dim * 3;
    let x_hidden = deterministic_fixture([s, cfg.hidden_size], 1, dtype, &dev);
    let x_attn_out = deterministic_fixture([s, cfg.attn_dim], 2, dtype, &dev);
    let x_ffn_mid = deterministic_fixture([s, cfg.ffn_dim], 3, dtype, &dev);
    let x_swiglu = deterministic_fixture([s, cfg.ffn_dim * 2], 4, dtype, &dev);
    let q_in = deterministic_fixture([s, heads, cfg.head_dim], 5, dtype, &dev);
    let k_in = deterministic_fixture([s, heads, cfg.head_dim], 6, dtype, &dev);
    let v_in = deterministic_fixture([s, heads, cfg.head_dim], 7, dtype, &dev);
    let rope_cos = deterministic_fixture([s, rot_half], 8, dtype, &dev);
    let rope_sin = deterministic_fixture([s, rot_half], 9, dtype, &dev);
    let x_qkv_2d = deterministic_fixture([s, cfg.attn_dim * 3], 10, dtype, &dev);
    let x_gn_5d = deterministic_fixture([1, 256, vt, h_lat * 2, w_lat * 2], 11, DType::F32, &dev);
    let gn_3d = GroupNorm::new(32, 256, 1e-6, &dev);
    let rope_pair = (rope_cos.clone(), rope_sin.clone());
    sync_and_cleanup(&dev)?;

    eprintln!("H3_STAGE operators");
    let started = Instant::now();
    let mut ops_map = BTreeMap::new();
    ops_map.insert(
        "qkv_gemm",
        bench_op(&dev, "qkv_gemm", warmup, repeats, || {
            blk.attn.qkv_proj.forward_qkv(x_hidden.clone())
        })?,
    );
    ops_map.insert(
        "out_gemm",
        bench_op(&dev, "out_gemm", warmup, repeats, || {
            blk.attn.out_proj.forward(x_attn_out.clone())
        })?,
    );
    ops_map.insert(
        "ffn_up_gemm",
        bench_op(&dev, "ffn_up_gemm", warmup, repeats, || {
            blk.mlp.fc1.forward(x_hidden.clone())
        })?,
    );
    ops_map.insert(
        "ffn_down_gemm",
        bench_op(&dev, "ffn_down_gemm", warmup, repeats, || {
            blk.mlp.fc2.forward(x_ffn_mid.clone())
        })?,
    );
    ops_map.insert(
        "ff1_activation",
        bench_op(&dev, "ff1_activation", warmup, repeats, || {
            blk.mlp.forward_act(x_hidden.clone())
        })?,
    );
    if args.save_operator_outputs {
        io::save(
            &args.out.join("ff1-activation.safetensors"),
            "output",
            &blk.mlp.forward_act(x_hidden.clone()),
        )?;
    }
    if let LinearProj::Dense(layer) = &blk.mlp.fc2
        && triples.len() <= 16
    {
        let gated = || {
            custom_linear::apply_linear_residual_gated(
                layer,
                x_ffn_mid.clone(),
                x_hidden.clone(),
                &m,
                &triples,
                5,
            )
        };
        ops_map.insert(
            "ff2_gated",
            bench_op(&dev, "ff2_gated", warmup, repeats, gated)?,
        );
        if args.save_operator_outputs {
            io::save(&args.out.join("ff2-gated.safetensors"), "output", &gated())?;
        }
    }
    ops_map.insert(
        "dit_block_with_plan",
        bench_op(&dev, "dit_block_with_plan", warmup, repeats, || {
            blk.forward(x_hidden.clone(), &emb, ts_count, &segments, &rope_pair)
        })?,
    );
    ops_map.insert(
        "attention_seq",
        bench_op(&dev, "attention_seq", warmup, repeats, || {
            ops::attention_seq(q_in.clone(), k_in.clone(), v_in.clone(), false)
        })?,
    );
    ops_map.insert(
        "qk_rms_rope",
        bench_op(&dev, "qk_rms_rope", warmup, repeats, || {
            let q = ops::rope(
                blk.attn.q_norm.forward(q_in.clone()),
                rope_cos.clone(),
                rope_sin.clone(),
            );
            let k = ops::rope(
                blk.attn.k_norm.forward(k_in.clone()),
                rope_cos.clone(),
                rope_sin.clone(),
            );
            (q, k)
        })?,
    );
    ops_map.insert(
        "qk_rms_rope_sliced",
        bench_op(&dev, "qk_rms_rope_slice", warmup, repeats, || {
            let inner = cfg.attn_dim;
            let split = |i: usize| {
                x_qkv_2d
                    .clone()
                    .slice([0..s, i * inner..(i + 1) * inner])
                    .reshape([s, heads, cfg.head_dim])
            };
            let q = ops::rope(
                blk.attn.q_norm.forward(split(0)),
                rope_cos.clone(),
                rope_sin.clone(),
            );
            let k = ops::rope(
                blk.attn.k_norm.forward(split(1)),
                rope_cos.clone(),
                rope_sin.clone(),
            );
            (q, k)
        })?,
    );
    ops_map.insert(
        "dit_attn_block",
        bench_op(&dev, "dit_attn_block", warmup, repeats, || {
            blk.attn.forward(x_hidden.clone(), Some(&rope_pair))
        })?,
    );
    ops_map.insert(
        "group_norm_causal_3d",
        bench_op(&dev, "gn_causal_3d", warmup, repeats, || {
            burn::tensor::activation::silu(gn_3d.forward_causal_3d(x_gn_5d.clone()))
        })?,
    );
    ops_map.insert(
        "rms_hidden",
        bench_op(&dev, "rms_hidden", warmup, repeats, || {
            blk.norm1.forward(x_hidden.clone())
        })?,
    );
    ops_map.insert(
        "swiglu",
        bench_op(&dev, "swiglu", warmup, repeats, || {
            ops::swiglu(x_swiglu.clone())
        })?,
    );
    let total_seconds = started.elapsed().as_secs_f64();

    let report = json!({
        "backend": minimax_h3::backend_name(&dev),
        "kind": "operators",
        "family": req.family,
        "canvas": [req.width, req.height],
        "frames": req.frames,
        "sequence_len": s,
        "shapes":{"hidden":cfg.hidden_size,"attn_dim":cfg.attn_dim,"ffn_dim":cfg.ffn_dim},
        "segment_rows":triples,
        "linear_options":{
            "force_fused_swiglu":std::env::var_os("MINIMAX_FORCE_FUSED_SWIGLU").is_some(),
            "128x64":std::env::var_os("MINIMAX_LINEAR_128X64").is_some(),
            "64x64":std::env::var_os("MINIMAX_LINEAR_64X64").is_some()
        },
        "weight_load_seconds": load_seconds,
        "neptune": minimax_h3::neptune_stats(),
        "operators": ops_map,
        "total_seconds": total_seconds,
        "precision": { "dit": dtype_str },
    });
    std::fs::write(
        args.out.join("run.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let req_path = args.run.join("request.json");
    ensure!(req_path.is_file(), "missing {}", req_path.display());
    let req = Generate::read_json(&req_path)?;

    ensure!(
        (args.reference_steps.is_none() && args.refined_text.is_none())
            || (args.kind == "dit" && req.family != "image"),
        "reference step inputs require the AV DiT benchmark"
    );
    match args.kind.as_str() {
        "dit" => run_dit(&args, &req),
        "video-vae" => run_video_vae(&args, &req),
        "operators" => run_operators(&args, &req),
        other => bail!("unsupported `--kind {other}` (expected: dit, video-vae, or operators)"),
    }
}
