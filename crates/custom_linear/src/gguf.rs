//! CPU decoding shared by checkpoint readers and linear fallbacks.

fn f16_at(bytes: &[u8], offset: usize) -> f32 {
    burn::tensor::f16::from_le_bytes([bytes[offset], bytes[offset + 1]]).to_f32()
}

fn unpack_k_scale_min(s: &[u8], i: usize) -> (u8, u8) {
    if i < 4 {
        (s[i] & 63, s[i + 4] & 63)
    } else {
        (
            (s[i + 4] & 15) | ((s[i - 4] >> 6) << 4),
            (s[i + 4] >> 4) | ((s[i] >> 6) << 4),
        )
    }
}

/// Number of values and packed bytes in one GGUF block of this type.
pub fn gguf_block_spec(ty: u32) -> Option<(usize, usize)> {
    match ty {
        0 => Some((1, 4)),
        1 | 30 => Some((1, 2)),
        6 => Some((32, 22)),
        8 => Some((32, 34)),
        10 => Some((256, 84)),
        11 => Some((256, 110)),
        12 => Some((256, 144)),
        13 => Some((256, 176)),
        14 => Some((256, 210)),
        _ => None,
    }
}

fn unpack_q3_scales(sc12: &[u8]) -> [i8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let a0 = u32::from_le_bytes([sc12[0], sc12[1], sc12[2], sc12[3]]);
    let a1 = u32::from_le_bytes([sc12[4], sc12[5], sc12[6], sc12[7]]);
    let tmp = u32::from_le_bytes([sc12[8], sc12[9], sc12[10], sc12[11]]);
    let aux = [
        (a0 & KMASK2) | ((tmp & KMASK1) << 4),
        (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
        ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
        ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
    ];
    let mut out = [0i8; 16];
    for (k, w) in aux.iter().enumerate() {
        let bytes = w.to_le_bytes();
        for c in 0..4 {
            out[k * 4 + c] = bytes[c] as i8;
        }
    }
    out
}

fn dequantize_chunk_into(raw: &[u8], ty: u32, bs: usize, bytes: usize, out: &mut [f32]) {
    for (b, y) in raw.chunks_exact(bytes).zip(out.chunks_exact_mut(bs)) {
        match ty {
            0 => y[0] = f32::from_le_bytes(b.try_into().unwrap()),
            1 => y[0] = f16_at(b, 0),
            30 => y[0] = burn::tensor::bf16::from_le_bytes([b[0], b[1]]).to_f32(),
            6 => {
                let d = f16_at(b, 0);
                let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
                for j in 0..16 {
                    let qb = b[6 + j];
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = ((qh >> (j + 16)) & 1) << 4;
                    let q0 = ((qb & 0x0f) as u32 | xh0) as i32 - 16;
                    let q1 = ((qb >> 4) as u32 | xh1) as i32 - 16;
                    y[j] = d * q0 as f32;
                    y[j + 16] = d * q1 as f32;
                }
            }
            8 => {
                let d = f16_at(b, 0);
                for j in 0..32 {
                    y[j] = d * (b[2 + j] as i8 as f32);
                }
            }
            10 => {
                let d = f16_at(b, 80);
                let dm = f16_at(b, 82);
                let mut is = 0usize;
                for h in 0..2 {
                    let q = &b[16 + h * 32..16 + (h + 1) * 32];
                    for j in 0..4 {
                        let shift = j * 2;
                        let sc0 = b[is];
                        let dl0 = d * (sc0 & 0x0f) as f32;
                        let ml0 = dm * (sc0 >> 4) as f32;
                        for l in 0..16 {
                            y[h * 128 + j * 32 + l] = dl0 * ((q[l] >> shift) & 3) as f32 - ml0;
                        }
                        let sc1 = b[is + 1];
                        let dl1 = d * (sc1 & 0x0f) as f32;
                        let ml1 = dm * (sc1 >> 4) as f32;
                        for l in 0..16 {
                            y[h * 128 + j * 32 + 16 + l] =
                                dl1 * ((q[l + 16] >> shift) & 3) as f32 - ml1;
                        }
                        is += 2;
                    }
                }
            }
            11 => {
                let hm = &b[0..32];
                let qs = &b[32..96];
                let scales = unpack_q3_scales(&b[96..108]);
                let d_all = f16_at(b, 108);
                let mut is = 0usize;
                let mut m = 1u8;
                for h in 0..2 {
                    let q = &qs[h * 32..(h + 1) * 32];
                    for j in 0..4 {
                        let shift = j * 2;
                        let dl0 = d_all * (scales[is] as i32 - 32) as f32;
                        for l in 0..16 {
                            let q3 =
                                ((q[l] >> shift) & 3) as i32 - if (hm[l] & m) != 0 { 0 } else { 4 };
                            y[h * 128 + j * 32 + l] = dl0 * q3 as f32;
                        }
                        let dl1 = d_all * (scales[is + 1] as i32 - 32) as f32;
                        for l in 0..16 {
                            let q3 = ((q[l + 16] >> shift) & 3) as i32
                                - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                            y[h * 128 + j * 32 + 16 + l] = dl1 * q3 as f32;
                        }
                        is += 2;
                        m = m.wrapping_shl(1);
                    }
                }
            }
            12 | 13 => {
                let d = f16_at(b, 0);
                let dm = f16_at(b, 2);
                let scales = &b[4..16];
                let qoff = if ty == 12 { 16 } else { 48 };
                for g in 0..8 {
                    let (s, m) = unpack_k_scale_min(scales, g);
                    for j in 0..32 {
                        let byte = b[qoff + (g / 2) * 32 + j];
                        let mut q = if g % 2 == 0 { byte & 15 } else { byte >> 4 };
                        if ty == 13 {
                            q |= ((b[16 + j] >> g) & 1) << 4;
                        }
                        y[g * 32 + j] = d * s as f32 * q as f32 - dm * m as f32;
                    }
                }
            }
            14 => {
                let d = f16_at(b, 208);
                for h in 0..2 {
                    for j in 0..32 {
                        let lo0 = b[h * 64 + j];
                        let lo1 = b[h * 64 + j + 32];
                        let hi = b[128 + h * 32 + j];
                        let qs = [
                            (lo0 & 15) | ((hi & 3) << 4),
                            (lo1 & 15) | (((hi >> 2) & 3) << 4),
                            (lo0 >> 4) | (((hi >> 4) & 3) << 4),
                            (lo1 >> 4) | (((hi >> 6) & 3) << 4),
                        ];
                        for g in 0..4 {
                            let s = b[192 + h * 8 + j / 16 + 2 * g] as i8;
                            y[h * 128 + g * 32 + j] = d * s as f32 * (qs[g] as i32 - 32) as f32;
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }
}

/// Decode complete GGUF blocks to FP32. Large quantized tensors are unpacked in parallel.
pub fn dequantize_f32(data: &[u8], ty: u32) -> Result<Vec<f32>, &'static str> {
    let (bs, bytes) = gguf_block_spec(ty).ok_or("unsupported GGUF tensor type")?;
    if !data.len().is_multiple_of(bytes) {
        return Err("truncated GGUF quantization block");
    }
    let num_blocks = data.len() / bytes;
    let mut out = vec![
        0.0f32;
        num_blocks
            .checked_mul(bs)
            .ok_or("GGUF tensor size overflow")?
    ];
    if out.len() >= 512 * 256 && bs >= 32 {
        let workers = std::thread::available_parallelism()
            .map(|p| p.get().clamp(1, 8))
            .unwrap_or(4);
        let blocks_per_worker = num_blocks.div_ceil(workers);
        std::thread::scope(|s| {
            for (in_chunk, out_chunk) in data
                .chunks(blocks_per_worker * bytes)
                .zip(out.chunks_mut(blocks_per_worker * bs))
            {
                s.spawn(move || dequantize_chunk_into(in_chunk, ty, bs, bytes, out_chunk));
            }
        });
    } else {
        dequantize_chunk_into(data, ty, bs, bytes, &mut out);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q3_k_unpacks_all_six_scale_bits() {
        let mut block = [0u8; 110];
        // q=1, block multiplier=1. Each 16-value group should equal its signed scale.
        block[..32].fill(0xff);
        block[32..96].fill(0x55);
        block[108..110].copy_from_slice(&0x3c00u16.to_le_bytes());
        let scale: [u8; 16] = std::array::from_fn(|i| ((i * 13 + 5) % 64) as u8);
        for (i, s) in scale.iter().copied().enumerate() {
            block[96 + i % 8] |= (s & 15) << (4 * (i / 8));
            block[104 + i % 4] |= (s >> 4) << (2 * (i / 4));
        }
        let decoded = dequantize_f32(&block, 11).unwrap();
        assert_eq!(decoded.len(), 256);
        for (group, expected) in decoded.chunks_exact(16).zip(scale) {
            assert!(group.iter().all(|&x| x == f32::from(expected) - 32.0));
        }
        assert!(dequantize_f32(&block[..109], 11).is_err());
    }
}
