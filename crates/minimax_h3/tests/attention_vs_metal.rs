//! Case 01 DiT attention on captured BF16 Q/K/V, in BHSD order.
#![cfg(all(feature = "neptune", target_os = "macos", target_arch = "aarch64"))]

use anyhow::{Context, Result, ensure};
use burn::tensor::{DType, Tensor, module::attention};
use minimax_h3::{device, ensure_neptune_installed, io, kernels};
use std::{env, hint::black_box, path::PathBuf, time::Instant};

#[derive(Debug, Clone, Copy)]
enum Route {
    Metal,
    Neptune,
}

#[test]
#[ignore = "TODO(perf): Neptune SDPA must beat native Metal on captured H3 case 01 Q/K/V"]
fn case01_neptune_attention_faster_than_metal() -> Result<()> {
    let dir = PathBuf::from(
        env::var_os("MINIMAX_ATTENTION_FIXTURE")
            .context("set MINIMAX_ATTENTION_FIXTURE to the case 01 attention capture directory")?,
    );
    let dev = device();
    ensure!(
        ensure_neptune_installed(),
        "this comparison requires mini-neptune to be enabled"
    );
    let load = |name: &str| io::load::<4>(&dir.join(format!("{name}.safetensors")), "output", &dev);
    let q = load("q")?.cast(DType::BF16);
    let k = load("k")?.cast(DType::BF16);
    let v = load("v")?.cast(DType::BF16);
    let reference = load("fp32")?;
    let shape = [1, 56, 3440, 128];
    ensure!(
        [&q, &k, &v, &reference].iter().all(|t| t.dims() == shape)
            && reference.dtype() == DType::F32,
        "expected case 01 BHSD {shape:?} and an FP32 reference"
    );

    let run = |route: Route, log_route: bool| -> Result<(Tensor<4>, f64)> {
        dev.sync()?;
        let before = mini_neptune::stats();
        let metal_before = kernels::metal_sdpa_launches();
        let start = Instant::now();
        let y = match route {
            Route::Metal => {
                kernels::prepared_attention(q.clone(), k.clone(), v.clone(), DType::BF16, 1.0)
                    .swap_dims(1, 2)
            }
            Route::Neptune => attention(
                q.clone(),
                k.clone(),
                v.clone(),
                None,
                None,
                None,
                Default::default(),
            ),
        };
        dev.sync()?;
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        let after = mini_neptune::stats();
        let metal_calls = kernels::metal_sdpa_launches() - metal_before;
        let regions = after.fused_regions - before.fused_regions;
        let loops = after.loop_dispatches - before.loop_dispatches;
        let matmuls = after.matmul_calls - before.matmul_calls;
        let reductions = after.reduce_calls - before.reduce_calls;
        if log_route {
            eprintln!(
                "{route:?}: Metal SDPA={metal_calls}, Neptune regions={regions}, loops={loops}, matmuls={matmuls}, reductions={reductions}, replays={}",
                after.fallback - before.fallback
            );
        }
        let matched = match route {
            Route::Metal => metal_calls == 1 && regions == 0,
            Route::Neptune => metal_calls == 0 && regions == 1 && loops + matmuls + reductions > 0,
        };
        ensure!(
            matched && after.fallback == before.fallback,
            "{route:?} route mismatch: metal_calls={metal_calls}, before={before:?}, after={after:?}"
        );
        ensure!(
            y.dims() == shape && y.dtype() == DType::BF16,
            "{route:?} output contract"
        );
        Ok((y, ms))
    };

    // Check the direct comparison and both routes against the independent FP32 reference.
    {
        let metal = run(Route::Metal, true)?.0.cast(DType::F32);
        let neptune = run(Route::Neptune, true)?.0.cast(DType::F32);
        for (label, actual, expected) in [
            ("Neptune vs Metal", &neptune, &metal),
            ("Neptune vs ComfyUI FP32", &neptune, &reference),
            ("Metal vs ComfyUI FP32", &metal, &reference),
        ] {
            let metrics = io::compare(actual, expected)?;
            eprintln!("{label}: {metrics:?}");
            ensure!(
                metrics.relative_l2 <= 0.005 && metrics.cosine >= 0.9999,
                "{label} exceeds the H3 attention tolerance: {metrics:?}"
            );
        }
    }

    // In each pair both routes use the resident inputs. Alternate which goes first.
    const WARMUP_PAIRS: usize = 2;
    const TIMED_PAIRS: usize = 10;
    let mut metal_ms = Vec::new();
    let mut neptune_ms = Vec::new();
    for pair in 0..WARMUP_PAIRS + TIMED_PAIRS {
        let order = if pair % 2 == 0 {
            [Route::Metal, Route::Neptune]
        } else {
            [Route::Neptune, Route::Metal]
        };
        for route in order {
            let (y, ms) = run(route, false)?;
            black_box(y);
            if pair >= WARMUP_PAIRS {
                match route {
                    Route::Metal => metal_ms.push(ms),
                    Route::Neptune => neptune_ms.push(ms),
                }
            }
        }
    }
    let median = |samples: &mut [f64]| {
        samples.sort_by(f64::total_cmp);
        (samples[(samples.len() - 1) / 2] + samples[samples.len() / 2]) / 2.0
    };
    eprintln!("case01 {shape:?} BF16 on {dev:?}, {TIMED_PAIRS} paired samples in ms");
    eprintln!("Metal: {metal_ms:?}\nNeptune: {neptune_ms:?}");
    let metal = median(&mut metal_ms);
    let neptune = median(&mut neptune_ms);
    eprintln!("warm median: Metal {metal:.3} ms, Neptune {neptune:.3} ms");
    assert!(
        neptune < metal,
        "TODO(perf): Neptune median {neptune:.3} ms must be < Metal median {metal:.3} ms (Neptune/Metal {:.2}x)",
        neptune / metal
    );
    Ok(())
}
