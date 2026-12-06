#![cfg(feature = "neptune")]

use burn::tensor::activation::silu;
use minimax_h3::{Tensor, TensorData, device, norm::GroupNorm};

#[test]
fn causal_group_norm_silu_fuses_across_layout_changes() {
    let dev = device();
    let (channels, groups, frames, side) = (32, 8, 3, 8);
    let spatial = side * side;
    let width = channels / groups * spatial;
    let eps = 1e-6;
    let layer = GroupNorm::new(groups, channels, eps, &dev);
    let mut input = Vec::new();
    let mut expected = Vec::new();
    for c in 0..channels {
        for t in 0..frames {
            for pixel in 0..spatial {
                let i = (c % (channels / groups) * spatial + pixel) as f64;
                let scale = (t + 1) as f64;
                input.push((i * scale + (c / (channels / groups) + 7 * t) as f64) as f32);
                // Each frame/group contains an arithmetic progression of length width.
                let n = width as f64;
                let z = scale * (i - (n - 1.0) / 2.0)
                    / (scale * scale * (n * n - 1.0) / 12.0 + eps).sqrt();
                expected.push((z / (1.0 + (-z).exp())) as f32);
            }
        }
    }
    let x = Tensor::from_data(
        TensorData::new(input, [1, channels, frames, side, side]),
        &dev,
    );
    dev.sync().unwrap();
    let before = mini_neptune::stats();
    let actual = silu(layer.forward_causal_3d(x))
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let after = mini_neptune::stats();
    assert_eq!(after.fused_regions, before.fused_regions + 1);
    assert_eq!(after.fallback, before.fallback);
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.into_iter().zip(expected) {
        assert!((got - want).abs() < 1e-4, "got {got}, expected {want}");
    }
}
