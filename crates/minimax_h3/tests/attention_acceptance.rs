//! Isolated Burn or Metal SDPA on Q/K/V captured from a real H3 denoising block.
#![cfg(feature = "neptune")]

use anyhow::{Context, Result, ensure};
use burn::tensor::{DType, module::attention};
use cubecl::logging::{
    Execution, ExecutionKind, ExecutionObservation, ExecutionObserver, Measurement, TimingMethod,
    TimingRequest,
};
use minimax_h3::{device, io};
use std::{
    collections::BTreeMap,
    env, fs,
    hint::black_box,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Instant,
};

#[derive(Default, serde::Serialize)]
struct KernelTiming {
    launches: u64,
    device_ms: f64,
    system_ms: f64,
}

#[derive(Default)]
struct KernelAudit(Mutex<BTreeMap<&'static str, KernelTiming>>);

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
        if let (
            ExecutionKind::Kernel { name, .. },
            Measurement::Read {
                duration, method, ..
            },
        ) = (&execution.kind, measurement)
        {
            let mut rows = self.0.lock().unwrap();
            let row = rows.entry(name).or_default();
            let total = match method {
                TimingMethod::Device => &mut row.device_ms,
                TimingMethod::System => &mut row.system_ms,
            };
            *total += duration.as_secs_f64() * 1000.;
        }
    }
}

#[test]
#[ignore = "requires captured BF16-representable Q/K/V and their ComfyUI FP32 output"]
fn same_qkv_against_comfy_fp32() -> Result<()> {
    let metal = match env::var("MINIMAX_ATTENTION_IMPL").as_deref() {
        Ok("metal") => true,
        Ok("burn") | Err(_) => false,
        Ok(value) => anyhow::bail!("unknown attention implementation {value}"),
    };
    let dir = PathBuf::from(
        env::var_os("MINIMAX_ATTENTION_FIXTURE").context("missing fixture directory")?,
    );
    let dest =
        PathBuf::from(env::var_os("MINIMAX_ATTENTION_REPORT").context("missing report path")?);
    let dev = device();
    let load = |name: &str| io::load::<4>(&dir.join(format!("{name}.safetensors")), "output", &dev);
    let q = load("q")?.cast(DType::BF16);
    let k = load("k")?.cast(DType::BF16);
    let v = load("v")?.cast(DType::BF16);
    let fp32 = load("fp32")?;
    let shape = q.dims();
    ensure!(shape == k.dims() && shape == v.dims() && shape == fp32.dims() && shape[3] == 128);
    let run = || {
        if metal {
            return minimax_h3::kernels::prepared_attention(
                q.clone(),
                k.clone(),
                v.clone(),
                DType::BF16,
                1.,
            )
            .swap_dims(1, 2);
        }
        attention(
            q.clone(),
            k.clone(),
            v.clone(),
            None,
            None,
            None,
            Default::default(),
        )
    };
    dev.sync()?;
    let metal_before = minimax_h3::kernels::metal_sdpa_launches();
    let before = mini_neptune::stats();
    let start = Instant::now();
    let first = run();
    dev.sync()?;
    let cold_ms = start.elapsed().as_secs_f64() * 1000.;
    ensure!(first.dtype() == DType::BF16 && first.dims() == shape);
    let accuracy = io::compare(&first.cast(DType::F32), &fp32)?;
    let rounding_floor = io::compare(&fp32.clone().cast(DType::BF16).cast(DType::F32), &fp32)?;

    for _ in 0..2 {
        let y = run();
        dev.sync()?;
        black_box(y);
    }
    let mut times = [0.0; 7];
    for ms in &mut times {
        let start = Instant::now();
        let y = run();
        dev.sync()?;
        *ms = start.elapsed().as_secs_f64() * 1000.;
        black_box(y);
    }
    let mut sorted = times;
    sorted.sort_by(f64::total_cmp);
    let after = mini_neptune::stats();
    let regions = after.fused_regions - before.fused_regions;
    let loops = after.loop_dispatches - before.loop_dispatches;
    let matmuls = after.matmul_calls - before.matmul_calls;
    let reductions = after.reduce_calls - before.reduce_calls;
    let replays = after.fallback - before.fallback;
    let installed = minimax_h3::ensure_neptune_installed();
    let pass = accuracy.relative_l2 <= 0.005 && accuracy.cosine >= 0.9999;
    let metal_calls = minimax_h3::kernels::metal_sdpa_launches() - metal_before;
    let audit = if env::var_os("MINIMAX_ATTENTION_AUDIT").is_some() {
        let audit = Arc::new(KernelAudit::default());
        let watch = ExecutionObservation::new(audit.clone());
        let output = run();
        dev.sync()?;
        drop(watch);
        black_box(output);
        serde_json::to_value(&*audit.0.lock().unwrap())?
    } else {
        serde_json::Value::Null
    };
    let report = serde_json::json!({
        "metal_sdpa_launches":metal_calls,
        "separate_profile":audit,
        "shape":shape, "installed":installed, "fused_regions":regions,"loop_dispatches":loops,"matmul_calls":matmuls,"reduce_calls":reductions,
        "fallback":replays, "cold_ms":cold_ms, "warm_ms":times, "median_ms":sorted[3],
        "accuracy":accuracy, "rounded_reference_error":rounding_floor, "pass":pass,
        "limits":{"max_relative_l2":0.005,"min_cosine":0.9999}
    });
    fs::write(dest, serde_json::to_vec_pretty(&report)?)?;
    ensure!(
        (if metal {
            metal_calls == 10 && replays == 0
        } else if installed {
            regions == 10 && loops + matmuls + reductions > 0 && replays == 0
        } else {
            regions == 0 && replays == 0
        }),
        "attention route: {report}"
    );
    ensure!(pass, "ComfyUI FP32 operator comparison: {report}");
    Ok(())
}
