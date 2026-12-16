use super::{assert_close, gradient_u8, rgb_fill};
use crate::rng;
use crate::{ImageArray, parse_chain};
use ndarray::{Array2, Array3};

#[test]
fn noise_streams_differ_per_chain_position() {
    let a = ImageArray::new(8, 8).add_noise(30, 123, false, 1);
    let b = ImageArray::new(8, 8).add_noise(30, 456, false, 1);
    assert_ne!(a, b, "different seeds must produce different noise");

    let chained = ImageArray::new(8, 8).apply_effects(parse_chain("noise:30;noise:30").unwrap(), 7);
    let single = ImageArray::new(8, 8).apply_effects(parse_chain("noise:30").unwrap(), 7);
    assert_ne!(
        chained, single,
        "repeated noise must draw from independent streams"
    );
}

#[test]
fn noise_seed_override_pins_output() {
    let under_seven =
        ImageArray::new(8, 8).apply_effects(parse_chain("noise:strength=30,seed=42").unwrap(), 7);
    let under_ninety_nine =
        ImageArray::new(8, 8).apply_effects(parse_chain("noise:strength=30,seed=42").unwrap(), 99);
    assert_eq!(
        under_seven, under_ninety_nine,
        "an explicit seed must ignore the master seed"
    );
}

#[test]
fn noise_blocksize_zero_clamps() {
    let zero_bs =
        ImageArray::new(8, 8).apply_effects(parse_chain("noise:strength=30,block=0").unwrap(), 42);
    let one_bs =
        ImageArray::new(8, 8).apply_effects(parse_chain("noise:strength=30,block=1").unwrap(), 42);
    assert_eq!(zero_bs, one_bs, "block size 0 must clamp to 1");
}

#[test]
fn noise_default_blocksize_equal_one() {
    let default_bs =
        ImageArray::new(8, 8).apply_effects(parse_chain("noise:strength=30").unwrap(), 42);
    let explicit_bs =
        ImageArray::new(8, 8).apply_effects(parse_chain("noise:strength=30,block=1").unwrap(), 42);
    assert_eq!(
        default_bs, explicit_bs,
        "unspecified block size result must equal block size 1"
    );
}

#[test]
fn noise_block_shares_one_offset_within_blocks() {
    let strength = 30u8;
    let span = 2 * u32::from(strength) + 1;
    let out: Array3<f32> = ImageArray::from(rgb_fill(8, 8, [128, 128, 128]))
        .add_noise(strength, 42, false, 2)
        .into();
    for c in 0..3 {
        for by in 0..4usize {
            for bx in 0..4usize {
                let unit = (rng::hash_xy(42, bx as u32, by as u32, c as u32, 0) >> 40) as f32
                    * 2f32.powi(-24);
                let expected = 128.0 + (f64::from(unit) * f64::from(span)).floor() as f32
                    - f32::from(strength);
                for (y, x) in [
                    (by * 2, bx * 2),
                    (by * 2, bx * 2 + 1),
                    (by * 2 + 1, bx * 2),
                    (by * 2 + 1, bx * 2 + 1),
                ] {
                    assert_close(out[[y, x, c]], expected, 1e-4);
                }
            }
        }
    }
    let block_offsets: Vec<f32> = (0..4usize)
        .flat_map(|by| (0..4usize).map(move |bx| (by, bx)))
        .map(|(by, bx)| {
            let unit = (rng::hash_xy(42, bx as u32, by as u32, 0, 0) >> 40) as f32 * 2f32.powi(-24);
            (f64::from(unit) * f64::from(span)).floor() as f32 - f32::from(strength)
        })
        .collect();
    assert!(
        block_offsets.iter().any(|o| *o != block_offsets[0]),
        "block grain must vary between blocks"
    );
}

#[test]
fn noise_oversized_block_shifts_whole_frame() {
    let strength = 30u8;
    let span = 2 * u32::from(strength) + 1;
    let out: Array3<f32> = ImageArray::from(rgb_fill(8, 8, [128, 128, 128]))
        .add_noise(strength, 42, false, 99)
        .into();
    for c in 0..3 {
        let unit = (rng::hash_xy(42, 0, 0, c as u32, 0) >> 40) as f32 * 2f32.powi(-24);
        let expected =
            128.0 + (f64::from(unit) * f64::from(span)).floor() as f32 - f32::from(strength);
        for y in 0..8 {
            for x in 0..8 {
                assert_close(out[[y, x, c]], expected, 1e-4);
            }
        }
    }
}

#[test]
fn pixelmask_master_seed_changes_mask() {
    let a = ImageArray::new(16, 16).apply_effects(parse_chain("pixelmask:0.5").unwrap(), 1);
    let b = ImageArray::new(16, 16).apply_effects(parse_chain("pixelmask:0.5").unwrap(), 2);
    assert_ne!(a, b, "different master seeds must change the mask");
}

#[test]
fn pixelmask_seed_override_pins_output() {
    let a =
        ImageArray::new(16, 16).apply_effects(parse_chain("pixelmask:p=0.5,seed=42").unwrap(), 1);
    let b =
        ImageArray::new(16, 16).apply_effects(parse_chain("pixelmask:p=0.5,seed=42").unwrap(), 2);
    assert_eq!(a, b, "an explicit seed must ignore the master seed");
}

#[test]
fn pixelmask_nonpositive_probability_is_identity() {
    let img = ImageArray::from(gradient_u8(4, 4));
    for p in ["0", "0.0", "-1", "nan"] {
        assert_eq!(
            ImageArray::from(gradient_u8(4, 4))
                .apply_effects(parse_chain(&format!("pixelmask:{p}")).unwrap(), 5),
            img,
            "p={p} must not change the image"
        );
    }
}

#[test]
fn pixelmask_replaces_destroyed_pixels_exactly() {
    let base = ImageArray::from(gradient_u8(8, 8));
    let base_arr: Array3<f32> = base.clone().into();
    let out: Array3<f32> = base
        .apply_effects(parse_chain("pixelmask:p=0.5,black=true").unwrap(), 3)
        .into();
    for (orig, masked) in base_arr.iter().zip(out.iter()) {
        assert!(
            *masked == *orig || *masked == 0.0,
            "unexpected value {} (original {})",
            *masked,
            *orig
        );
    }
}

#[test]
fn pixelmask_hit_rate_tracks_probability() {
    let base = ImageArray::from(gradient_u8(64, 64));
    let base_arr: Array3<f32> = base.clone().into();
    let out: Array3<f32> = base
        .apply_effects(parse_chain("pixelmask:p=0.25,black=true").unwrap(), 9)
        .into();
    let hits = base_arr
        .iter()
        .zip(out.iter())
        .filter(|(a, b)| a != b)
        .count();
    let rate = hits as f32 / base_arr.len() as f32;
    assert!(
        (rate - 0.25).abs() < 0.03,
        "hit rate {rate} deviates from p=0.25"
    );
}

#[test]
fn smoothmask_golden_cell_one_matches_raw_hashes() {
    // At cell=1 the interpolation weights collapse onto the lattice corner
    // itself, so the mask must equal direct hash_xy comparisons. This pins
    // the plumbing: salt 2, channel 0, the 24-bit extraction, and the
    // (x, y) argument order of hash_xy.
    let orig: Array3<f32> = ImageArray::from(gradient_u8(2, 2)).into();
    let out: Array3<f32> = ImageArray::from(gradient_u8(2, 2))
        .apply_effects(
            parse_chain("smoothmask:level=0.5,cell=1,seed=9,black=true").unwrap(),
            1,
        )
        .into();
    for y in 0..2 {
        for x in 0..2 {
            let corner = (rng::hash_xy(9, x as u32, y as u32, 0, 2) >> 40) as f32 * 2f32.powi(-24);
            for c in 0..3 {
                let expected = if corner < 0.5 { 0.0 } else { orig[[y, x, c]] };
                assert_eq!(out[[y, x, c]], expected, "pixel ({y}, {x}) channel {c}");
            }
        }
    }
}

#[test]
fn smoothmask_coarser_cells_agree_more_between_neighbors() {
    // Neighbor agreement of the mask must increase with cell size: at
    // cell=1 the field is per-pixel independent (agreement ~0.5 at
    // level=0.5), at cell=8 neighbors share lattice corners. Checked per
    // seed rather than on averages; no magic constants.
    let neighbor_agreement = |cell: u32, seed: u64| -> f32 {
        let chain = format!("smoothmask:level=0.5,cell={cell},seed={seed},black=true");
        let base = ImageArray::from(gradient_u8(32, 32));
        let orig: Array3<f32> = base.clone().into();
        let out: Array3<f32> = base.apply_effects(parse_chain(&chain).unwrap(), 1).into();
        let mut pairs = 0.0f32;
        let mut agreeing = 0.0f32;
        for y in 0..32 {
            for x in 0..31 {
                let a = out[[y, x, 0]] != orig[[y, x, 0]];
                let b = out[[y, x + 1, 0]] != orig[[y, x + 1, 0]];
                pairs += 1.0;
                agreeing += f32::from(a == b);
            }
        }
        agreeing / pairs
    };
    for seed in 1..=4 {
        let fine = neighbor_agreement(1, seed);
        let coarse = neighbor_agreement(8, seed);
        assert!(
            coarse > fine,
            "cell=8 agreement {coarse} must exceed cell=1 agreement {fine} (seed {seed})"
        );
    }
}

#[test]
fn smoothmask_hit_rate_near_half_at_level_one_half() {
    // Pinned to cell=1, octaves=1 so destroyed pixels are independent:
    // sigma for 4096 pixels is ~0.008, making the +/-0.06 window ~7 sigma.
    // At coarser cells the lattice cells are the independent units and the
    // deviation grows accordingly. The expectation is exactly 0.5: the
    // field is a weighted mean of uniform corner values, and u -> 1-u
    // leaves that distribution invariant.
    let base = ImageArray::from(gradient_u8(64, 64));
    let orig: Array3<f32> = base.clone().into();
    let out: Array3<f32> = base
        .apply_effects(
            parse_chain("smoothmask:level=0.5,cell=1,octaves=1,black=true").unwrap(),
            9,
        )
        .into();
    let mut destroyed = 0usize;
    for y in 0..64 {
        for x in 0..64 {
            if out[[y, x, 0]] != orig[[y, x, 0]] {
                destroyed += 1;
            }
        }
    }
    let rate = destroyed as f32 / (64.0 * 64.0);
    assert!(
        (rate - 0.5).abs() < 0.06,
        "hit rate {rate} deviates from 0.5"
    );
}

#[test]
fn smoothmask_master_seed_changes_mask() {
    let a = ImageArray::new(16, 16)
        .apply_effects(parse_chain("smoothmask:level=0.5,cell=1").unwrap(), 1);
    let b = ImageArray::new(16, 16)
        .apply_effects(parse_chain("smoothmask:level=0.5,cell=1").unwrap(), 2);
    assert_ne!(a, b, "different master seeds must change the mask");
}

#[test]
fn smoothmask_seed_override_pins_output() {
    let a = ImageArray::new(16, 16).apply_effects(
        parse_chain("smoothmask:level=0.5,cell=1,seed=42").unwrap(),
        1,
    );
    let b = ImageArray::new(16, 16).apply_effects(
        parse_chain("smoothmask:level=0.5,cell=1,seed=42").unwrap(),
        2,
    );
    assert_eq!(a, b, "an explicit seed must ignore the master seed");
}

#[test]
fn smoothmask_nonpositive_level_is_identity() {
    let img = ImageArray::from(gradient_u8(4, 4));
    for level in ["0", "0.0", "-1", "nan"] {
        assert_eq!(
            ImageArray::from(gradient_u8(4, 4)).apply_effects(
                parse_chain(&format!("smoothmask:level={level}")).unwrap(),
                5
            ),
            img,
            "level={level} must not change the image"
        );
    }
}

#[test]
fn smoothmask_level_at_or_above_one_destroys_everything() {
    // the field is a convex combination of values in [0, 1), so it stays
    // below 1 everywhere and level >= 1 must mask the whole frame
    for level in ["1", "1.5"] {
        let out: Array3<f32> = ImageArray::from(gradient_u8(4, 4))
            .apply_effects(
                parse_chain(&format!("smoothmask:level={level}")).unwrap(),
                5,
            )
            .into();
        assert!(
            out.iter().all(|&v| v == 255.0),
            "level={level} must destroy the whole frame"
        );
    }
}

#[test]
fn smoothmask_destroys_all_channels_together() {
    // rgb_fill keeps every original value clear of the fill value, so
    // `out != orig` identifies destroyed pixels exactly (gradient values
    // can coincide with the fill and would corrupt the per-channel check)
    let base = ImageArray::from(rgb_fill(8, 8, [100, 150, 200]));
    let orig: Array3<f32> = base.clone().into();
    let out: Array3<f32> = base
        .apply_effects(
            parse_chain("smoothmask:level=0.5,cell=1,black=true").unwrap(),
            3,
        )
        .into();
    assert!(
        out.iter().zip(orig.iter()).any(|(m, o)| m != o),
        "level=0.5 must destroy something"
    );
    for y in 0..8 {
        for x in 0..8 {
            let destroyed = out[[y, x, 0]] != orig[[y, x, 0]];
            for c in 1..3 {
                assert_eq!(
                    out[[y, x, c]] != orig[[y, x, c]],
                    destroyed,
                    "channel {c} disagrees with channel 0 at ({y}, {x})"
                );
            }
            if destroyed {
                for c in 0..3 {
                    assert_eq!(
                        out[[y, x, c]],
                        0.0,
                        "destroyed pixel ({y}, {x}) channel {c}"
                    );
                }
            }
        }
    }
}

#[test]
fn smoothmask_replaces_destroyed_pixels_exactly() {
    // parallel to pixelmask_replaces_destroyed_pixels_exactly: every pixel
    // is either untouched or exactly the fill value, for both fill flags
    for black in [false, true] {
        let chain = format!("smoothmask:level=0.4,cell=2,black={black}");
        let base = ImageArray::from(gradient_u8(16, 16));
        let orig: Array3<f32> = base.clone().into();
        let out: Array3<f32> = base.apply_effects(parse_chain(&chain).unwrap(), 3).into();
        let fill = if black { 0.0 } else { 255.0 };
        for (masked, original) in out.iter().zip(orig.iter()) {
            assert!(
                *masked == *original || *masked == fill,
                "unexpected value {masked} (original {original}, black={black})"
            );
        }
        assert!(
            out.iter().zip(orig.iter()).any(|(m, o)| m != o),
            "level=0.4 must destroy something (black={black})"
        );
    }
}

#[test]
fn smoothmask_octaves_change_mask_on_odd_size() {
    // 5x6 exercises the +1 boundary grid on an odd image size
    let one = ImageArray::from(gradient_u8(5, 6))
        .apply_effects(parse_chain("smoothmask:level=0.5,octaves=1").unwrap(), 7);
    let three = ImageArray::from(gradient_u8(5, 6))
        .apply_effects(parse_chain("smoothmask:level=0.5,octaves=3").unwrap(), 7);
    assert_eq!(Array3::<f32>::from(one.clone()).shape(), &[5, 6, 3]);
    assert_eq!(Array3::<f32>::from(three.clone()).shape(), &[5, 6, 3]);
    assert_ne!(one, three, "octaves must change the field");
}

#[test]
fn smoothmask_zero_cell_and_octaves_clamp_to_one() {
    let zero_cell = ImageArray::new(16, 16)
        .apply_effects(parse_chain("smoothmask:level=0.5,cell=0").unwrap(), 42);
    let one_cell = ImageArray::new(16, 16)
        .apply_effects(parse_chain("smoothmask:level=0.5,cell=1").unwrap(), 42);
    assert_eq!(zero_cell, one_cell, "cell 0 must clamp to 1");

    let zero_octaves = ImageArray::new(16, 16)
        .apply_effects(parse_chain("smoothmask:level=0.5,octaves=0").unwrap(), 42);
    let one_octave = ImageArray::new(16, 16)
        .apply_effects(parse_chain("smoothmask:level=0.5,octaves=1").unwrap(), 42);
    assert_eq!(zero_octaves, one_octave, "octaves 0 must clamp to 1");
}

#[test]
fn smoothmask_octaves_cap_at_eight() {
    let capped = ImageArray::new(16, 16)
        .apply_effects(parse_chain("smoothmask:level=0.5,octaves=99").unwrap(), 42);
    let eight = ImageArray::new(16, 16)
        .apply_effects(parse_chain("smoothmask:level=0.5,octaves=8").unwrap(), 42);
    assert_eq!(capped, eight, "octaves beyond 8 must clamp to 8");
}

#[test]
fn smoothmask_oversized_cell_does_not_crash() {
    // regression guard: a huge cell must saturate the per-octave shift
    // instead of wrapping or panicking (house pattern for oversized inputs)
    let out: Array3<f32> = ImageArray::from(gradient_u8(8, 8))
        .apply_effects(
            parse_chain("smoothmask:level=0.5,cell=4294967295,octaves=8").unwrap(),
            42,
        )
        .into();
    assert_eq!(out.shape(), &[8, 8, 3]);
}

#[test]
fn smoothmask_mask_is_size_independent() {
    // the level semantics rely on the field depending only on (seed, x, y):
    // growing the canvas must not change any existing pixel's mask bit.
    // rgb_fill keeps original values clear of the fill value, so the
    // destroyed-pixel test is exact.
    let mask_at = |h: usize, w: usize| -> Array2<bool> {
        let base = ImageArray::from(rgb_fill(h, w, [100, 150, 200]));
        let orig: Array3<f32> = base.clone().into();
        let out: Array3<f32> = base
            .apply_effects(parse_chain("smoothmask:level=0.5,cell=4").unwrap(), 11)
            .into();
        Array2::from_shape_fn((h, w), |(y, x)| out[[y, x, 0]] != orig[[y, x, 0]])
    };
    let small = mask_at(16, 16);
    let big = mask_at(40, 40);
    for y in 0..16 {
        for x in 0..16 {
            assert_eq!(
                big[[y, x]],
                small[[y, x]],
                "mask changed at ({y}, {x}) when the canvas grew"
            );
        }
    }
    assert!(
        small.iter().any(|&m| m) && small.iter().any(|&m| !m),
        "the 16x16 window must contain both mask states"
    );
}
