use super::{assert_close, gradient_u8, rgb_fill};
use crate::compress::{ImageCompressor, simple_subsample, simple_unsubsample};
use crate::{AberrationCoords, ImageArray};
use ndarray::{Array2, Array3, array};

fn mean_abs_diff(a: &Array3<u8>, b: &Array3<u8>) -> f32 {
    let total: f32 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (*x as f32 - *y as f32).abs())
        .sum();
    total / a.len() as f32
}

#[test]
fn simple_subsample_averages_two_by_two_blocks() {
    let mat = array![
        [1., 2., 3., 4.],
        [5., 6., 7., 8.],
        [9., 10., 11., 12.],
        [13., 14., 15., 16.]
    ];
    let subsampled = simple_subsample(&mat.view(), 2);
    assert_eq!(subsampled, array![[3.5, 5.5], [11.5, 13.5]]);
}

#[test]
fn simple_unsubsample_replicates_samples_by_factor() {
    let mat = array![[1., 2.], [3., 4.]];
    let upsampled = simple_unsubsample(&mat.view(), 2);
    assert_eq!(
        upsampled,
        array![
            [1., 1., 2., 2.],
            [1., 1., 2., 2.],
            [3., 3., 4., 4.],
            [3., 3., 4., 4.]
        ]
    );
}

#[test]
fn subsample_round_trip_preserves_constant_planes() {
    let mat = Array2::from_shape_fn((4, 4), |_| 7.5_f32);
    let restored = simple_unsubsample(&simple_subsample(&mat.view(), 2).view(), 2);
    assert_eq!(restored.shape(), mat.shape());
    assert_eq!(restored, mat);
}

#[test]
fn compressor_preserves_dimensions_for_small_images() {
    for (height, width) in [(1_usize, 1_usize), (7, 5), (10, 10)] {
        let compressed =
            ImageCompressor::from_rgb(rgb_fill(height, width, [128, 64, 200])).compress(Some(50));
        let array = Array3::<u8>::from(compressed);
        assert_eq!(array.shape(), &[height, width, 3]);
    }
}

#[test]
fn compressor_compresses_constant_gray_losslessly() {
    let compressed =
        ImageCompressor::from_rgb(rgb_fill(16, 16, [128, 128, 128])).compress(Some(50));
    let array = Array3::<u8>::from(compressed);
    assert!(array.iter().all(|&v| v == 128));
}

#[test]
fn compressor_treats_out_of_range_qualities_identically() {
    let rgb = gradient_u8(8, 8);
    let clamped_low = ImageCompressor::from_rgb(rgb.clone()).compress(Some(0));
    let minimum = ImageCompressor::from_rgb(rgb.clone()).compress(Some(1));
    let clamped_high = ImageCompressor::from_rgb(rgb.clone()).compress(Some(200));
    let maximum = ImageCompressor::from_rgb(rgb).compress(Some(100));
    assert_eq!(clamped_low, minimum);
    assert_eq!(clamped_high, maximum);
}

#[test]
fn compressor_defaults_to_quality_fifty() {
    let rgb = gradient_u8(8, 8);
    assert_eq!(
        ImageCompressor::from_rgb(rgb.clone()).compress(None),
        ImageCompressor::from_rgb(rgb).compress(Some(50))
    );
}

#[test]
fn compressor_high_quality_stays_closer_to_original() {
    let rgb = gradient_u8(8, 8);
    let high = Array3::<u8>::from(ImageCompressor::from_rgb(rgb.clone()).compress(Some(100)));
    let low = Array3::<u8>::from(ImageCompressor::from_rgb(rgb.clone()).compress(Some(1)));
    assert!(mean_abs_diff(&high, &rgb) < mean_abs_diff(&low, &rgb));
}

#[test]
fn compressor_equality_tracks_image_content() {
    let same = ImageCompressor::from_rgb(rgb_fill(4, 4, [90, 130, 40]));
    let identical = ImageCompressor::from_rgb(rgb_fill(4, 4, [90, 130, 40]));
    let different = ImageCompressor::from_rgb(rgb_fill(4, 4, [91, 130, 40]));
    assert_eq!(same, identical);
    assert_ne!(same, different);
}

#[test]
fn repeat_compression_with_zero_passes_is_identity() {
    let img = ImageArray::from(gradient_u8(3, 4));
    assert_eq!(img.clone().repeat_compression(0), img);
}

#[test]
fn repeat_compression_single_pass_matches_quality_fifty() {
    let rgb = gradient_u8(8, 8);
    let expected = ImageArray::from(Array3::<f32>::from(
        ImageCompressor::from_rgb(rgb.clone()).compress(Some(50)),
    ));
    assert_eq!(ImageArray::from(rgb).repeat_compression(1), expected);
}

#[test]
fn repeat_compression_clamps_pass_count() {
    let rgb = gradient_u8(8, 8);
    assert_eq!(
        ImageArray::from(rgb.clone()).repeat_compression(200),
        ImageArray::from(rgb).repeat_compression(50)
    );
}

#[test]
fn compressor_conversions_preserve_content() {
    let compressor = ImageCompressor::from_rgb(gradient_u8(4, 4));
    let direct = Array3::<u8>::from(compressor.clone());
    let converted = Array3::<u8>::from(ImageArray::from(compressor));
    assert_eq!(converted, direct);
}

#[test]
fn image_array_compress_preserves_constant_gray() {
    let img = ImageArray::from(rgb_fill(16, 16, [128, 128, 128]));
    let array = Array3::<u8>::from(img.compress(Some(50)));
    assert_eq!(array.shape(), &[16, 16, 3]);
    assert!(array.iter().all(|&v| v == 128));
}

#[test]
fn image_compressor_from_image_array_matches_direct_construction() {
    let rgb = gradient_u8(8, 8);
    let via_array = ImageCompressor::from(ImageArray::from(rgb.clone()));
    assert_eq!(via_array, ImageCompressor::from_rgb(rgb));
}

#[test]
fn compressor_preserves_dimensions_for_odd_sizes() {
    for (height, width) in [
        (451usize, 801),
        (801, 451),
        (451, 817),
        (451, 809),
        (800, 801),
    ] {
        let compressed = ImageCompressor::from_rgb(gradient_u8(height, width)).compress(Some(50));
        let array = Array3::<u8>::from(compressed);
        assert_eq!(
            array.shape(),
            &[height, width, 3],
            "compressor changed dimensions for {height}x{width}"
        );
    }
}

#[test]
fn destroy_pipeline_preserves_dimensions_for_odd_sizes() {
    for (height, width) in [(451usize, 801), (801, 451), (451, 817)] {
        let destroyed = ImageArray::from(gradient_u8(height, width))
            .reduce_color(3)
            .chroma_aberrate(AberrationCoords::new(20, 20, 0, 20, 20, 2))
            .sharpen()
            .repeat_compression(3)
            .blowout(2, 2)
            .sharpen();
        let array = Array3::<u8>::from(destroyed);
        assert_eq!(
            array.shape(),
            &[height, width, 3],
            "pipeline changed dimensions for {height}x{width}"
        );
    }
}

#[test]
fn decimate_preserves_shape_for_odd_sizes_and_factors() {
    for (h, w) in [(5usize, 6usize), (7, 7), (9, 5)] {
        for f in [1usize, 2, 3, 4] {
            for blur in [true, false] {
                let out: Array3<f32> = ImageArray::from(gradient_u8(h, w))
                    .decimate((f, f), blur)
                    .into();
                assert_eq!(out.shape(), &[h, w, 3], "{h}x{w} f={f} blur={blur}");
            }
        }
    }
    let out: Array3<f32> = ImageArray::from(gradient_u8(451, 801))
        .decimate((3, 3), true)
        .into();
    assert_eq!(out.shape(), &[451, 801, 3]);
}

#[test]
fn decimate_unit_factor_is_bitwise_identity() {
    let expected = gradient_u8(7, 5).mapv(f32::from);
    for blur in [true, false] {
        let out: Array3<f32> = ImageArray::from(gradient_u8(7, 5))
            .decimate((1, 1), blur)
            .into();
        assert_eq!(out, expected, "blur={blur}");
    }
}

#[test]
fn decimate_zero_factor_clamps_to_identity() {
    // regression: factor 0 used to panic in moire and warn+noop in pixellate
    let expected = gradient_u8(4, 4).mapv(f32::from);
    for blur in [true, false] {
        for f in [(0usize, 0usize), (0, 1), (1, 0)] {
            let out: Array3<f32> = ImageArray::from(gradient_u8(4, 4)).decimate(f, blur).into();
            assert_eq!(out, expected, "factor {f:?} blur={blur}");
        }
    }
}

#[test]
fn decimate_output_stays_in_u8_range() {
    let out: Array3<f32> = ImageArray::from(gradient_u8(9, 11))
        .decimate((3, 2), true)
        .into();
    assert!(out.iter().all(|&v| (0. ..=255.).contains(&v)));
}

#[test]
fn pixellate_block_means_are_exact_on_divisible_dims() {
    let inpa = gradient_u8(4, 4).mapv(f32::from);
    let out: Array3<f32> = ImageArray::from(gradient_u8(4, 4))
        .decimate((2, 2), true)
        .into();
    for by in 0..2 {
        for bx in 0..2 {
            let mean = inpa
                .slice(ndarray::s![by * 2..by * 2 + 2, bx * 2..bx * 2 + 2, 0])
                .sum()
                / 4.;
            assert_close(out[[by * 2, bx * 2, 0]], mean, 1e-4);
        }
    }
}

#[test]
fn pixellate_border_blocks_clamp_at_the_edge() {
    // regression: 5x6 f=2, bottom-right block is 1x2; its value must be the
    // edge-clamped mean of rows 4..5 / cols 4..6, not a conv-padding artifact
    let inpa = gradient_u8(5, 6).mapv(f32::from);
    let out: Array3<f32> = ImageArray::from(gradient_u8(5, 6))
        .decimate((2, 2), true)
        .into();
    let mean = (inpa[[4, 4, 0]] + inpa[[4, 5, 0]]) / 2.;
    assert_close(out[[4, 4, 0]], mean, 1e-4);
    assert_close(out[[4, 5, 0]], mean, 1e-4);
}

#[test]
fn moire_decimation_keeps_block_topleft_sample() {
    let inpa = gradient_u8(6, 6).mapv(f32::from);
    let out: Array3<f32> = ImageArray::from(gradient_u8(6, 6))
        .decimate((2, 2), false)
        .into();
    for (y, x) in [(0usize, 0usize), (3, 4), (5, 5)] {
        assert_close(out[[y, x, 0]], inpa[[y / 2 * 2, x / 2 * 2, 0]], 1e-6);
    }
}

#[test]
fn pixellate_and_moire_differ_on_detail() {
    let pix: Array3<f32> = ImageArray::from(gradient_u8(6, 6))
        .decimate((2, 2), true)
        .into();
    let moi: Array3<f32> = ImageArray::from(gradient_u8(6, 6))
        .decimate((2, 2), false)
        .into();
    assert!(pix.iter().zip(moi.iter()).any(|(a, b)| (a - b).abs() > 0.5));
}

#[test]
fn decimate_oversized_factor_does_not_crash() {
    // regression: u32::MAX factors used to abort on a 64 GiB allocation
    for blur in [true, false] {
        let out: Array3<f32> = ImageArray::from(gradient_u8(8, 8))
            .decimate((u32::MAX as usize, 2), blur)
            .into();
        assert_eq!(out.shape(), &[8, 8, 3], "blur={blur}");
    }
    // clamped to the dimension: the whole plane becomes one block
    let out: Array3<f32> = ImageArray::from(rgb_fill(8, 8, [100, 150, 200]))
        .decimate((u32::MAX as usize, u32::MAX as usize), true)
        .into();
    assert_eq!(
        out[[0, 0, 0]],
        100.0,
        "oversized factor on a constant image must collapse to its mean"
    );
}
