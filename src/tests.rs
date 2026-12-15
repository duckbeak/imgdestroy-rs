use super::*;
use crate::compress::{ImageCompressor, simple_subsample, simple_unsubsample};
use crate::image_array::{plane2array, plane2img};
use ndarray::{Array2, array};

fn rgb_fill(height: usize, width: usize, channels: [u8; 3]) -> Array3<u8> {
    Array3::from_shape_fn((height, width, 3), |(_y, _x, c)| channels[c])
}

fn gradient_u8(height: usize, width: usize) -> Array3<u8> {
    Array3::from_shape_fn((height, width, 3), |(y, x, c)| {
        ((y * width + x + c) % 256) as u8
    })
}

fn single_pixel(value: f32) -> ImageArray {
    ImageArray::from(Array3::from_shape_vec((1, 1, 3), vec![value; 3]).unwrap())
}

fn pixel(img: &ImageArray) -> [f32; 3] {
    let array: Array3<f32> = img.clone().into();
    [array[[0, 0, 0]], array[[0, 0, 1]], array[[0, 0, 2]]]
}

fn assert_close(actual: f32, expected: f32, tolerance: f32) {
    assert!(
        (actual - expected).abs() < tolerance,
        "expected {expected}, got {actual}"
    );
}

fn mean_abs_diff(a: &Array3<u8>, b: &Array3<u8>) -> f32 {
    let total: f32 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (*x as f32 - *y as f32).abs())
        .sum();
    total / a.len() as f32
}

#[test]
fn rgb2yuv_maps_red_to_known_components() {
    let yuv = rgb2yuv(&rgb_fill(1, 1, [255, 0, 0]));
    assert_close(yuv[[0, 0, 0]], 76.245, 1e-3);
    assert_close(yuv[[0, 0, 1]], 84.905, 1e-3);
    assert_close(yuv[[0, 0, 2]], 255.5, 1e-3);
}

#[test]
fn rgb2yuv_maps_gray_to_neutral_chroma() {
    let yuv = rgb2yuv(&rgb_fill(2, 2, [128, 128, 128]));
    for channel in 0..3 {
        assert_close(yuv[[0, 0, channel]], 128., 1e-3);
    }
}

#[test]
fn rgb2yuv_maps_black_and_white_to_luma_extremes() {
    let black = rgb2yuv(&rgb_fill(1, 1, [0, 0, 0]));
    let white = rgb2yuv(&rgb_fill(1, 1, [255, 255, 255]));
    assert_close(black[[0, 0, 0]], 0., 1e-3);
    assert_close(white[[0, 0, 0]], 255., 1e-3);
    for channel in 1..3 {
        assert_close(black[[0, 0, channel]], 128., 1e-3);
        assert_close(white[[0, 0, channel]], 128., 1e-3);
    }
}

#[test]
fn yuv2rgb_maps_neutral_yuv_to_mid_gray() {
    let yuv = Array3::from_shape_fn((1, 1, 3), |_| 128.0_f32);
    let rgb = yuv2rgb(&yuv);
    for channel in 0..3 {
        assert_eq!(rgb[[0, 0, channel]], 128.0);
    }
}

#[test]
fn yuv2rgb_round_trips_rgb_within_tolerance() {
    let rgb = rgb_fill(1, 1, [100, 150, 200]);
    let round_trip = yuv2rgb(&rgb2yuv(&rgb));
    assert_close(round_trip[[0, 0, 0]], 100., 0.5);
    assert_close(round_trip[[0, 0, 1]], 150., 0.5);
    assert_close(round_trip[[0, 0, 2]], 200., 0.5);
}

#[test]
fn yuv2rgb_preserves_input_shape() {
    let yuv = Array3::from_shape_fn((4, 3, 3), |(y, x, c)| (y * 3 + x + c) as f32);
    assert_eq!(yuv2rgb(&yuv).shape(), yuv.shape());
}

#[test]
fn error_variants_render_readable_messages() {
    assert_eq!(
        ImgDestroyError::BufferTooSmallError.to_string(),
        "Buffer too small!"
    );
    assert_eq!(
        ImgDestroyError::MemoryLayoutError.to_string(),
        "Cannot obtain array slice, nonstandard memory layout"
    );
    assert_eq!(
        ImgDestroyError::ShapeError.to_string(),
        "Cannot convert vector to array, wrong shape"
    );
}

#[test]
fn plane2array_maps_row_major_pixels() {
    let img = image::GrayImage::from_raw(3, 2, vec![1, 2, 3, 4, 5, 6]).unwrap();
    let plane = plane2array(img).unwrap();
    assert_eq!(plane.shape(), &[2, 3]);
    assert_eq!(
        plane.iter().copied().collect::<Vec<u8>>(),
        vec![1, 2, 3, 4, 5, 6]
    );
}

#[test]
fn plane_round_trip_preserves_pixels() {
    let img = image::GrayImage::from_raw(3, 2, vec![1, 2, 3, 4, 5, 6]).unwrap();
    let restored = plane2img(&plane2array(img).unwrap().view()).unwrap();
    assert_eq!(
        restored.into_raw(),
        image::GrayImage::from_raw(3, 2, vec![1, 2, 3, 4, 5, 6])
            .unwrap()
            .into_raw()
    );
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
fn image_array_new_creates_zeroed_rgb_planes() {
    let array: Array3<f32> = ImageArray::new(3, 5).into();
    assert_eq!(array.shape(), &[3, 5, 3]);
    assert!(array.iter().all(|&v| v == 0.0));
}

#[test]
fn image_array_from_u8_array_preserves_values() {
    let rgb = rgb_fill(2, 2, [10, 20, 30]);
    let array = Array3::<u8>::from(ImageArray::from(rgb.clone()));
    assert_eq!(array, rgb);
}

#[test]
fn array3_u8_conversion_clamps_and_truncates() {
    let img =
        ImageArray::from(Array3::from_shape_vec((1, 1, 3), vec![-10.0, 127.9, 300.7]).unwrap());
    let array = Array3::<u8>::from(img);
    assert_eq!(array[[0, 0, 0]], 0);
    assert_eq!(array[[0, 0, 1]], 127);
    assert_eq!(array[[0, 0, 2]], 255);
}

#[test]
fn dynamic_image_conversion_preserves_rgb_pixels() {
    let mut rgb = image::RgbImage::new(2, 2);
    rgb.put_pixel(0, 0, image::Rgb([10, 20, 30]));
    rgb.put_pixel(1, 0, image::Rgb([40, 50, 60]));
    rgb.put_pixel(0, 1, image::Rgb([70, 80, 90]));
    rgb.put_pixel(1, 1, image::Rgb([100, 110, 120]));
    let array = Array3::<f32>::from(ImageArray::from(image::DynamicImage::ImageRgb8(rgb)));
    assert_eq!(array.shape(), &[2, 2, 3]);
    assert_eq!(array[[0, 0, 0]], 10.0);
    assert_eq!(array[[0, 1, 0]], 40.0);
    assert_eq!(array[[1, 0, 0]], 70.0);
    assert_eq!(array[[1, 1, 2]], 120.0);
}

#[test]
fn rgb_image_conversion_round_trips_pixels() {
    let mut rgb = image::RgbImage::new(2, 2);
    rgb.put_pixel(0, 0, image::Rgb([1, 2, 3]));
    rgb.put_pixel(1, 1, image::Rgb([4, 5, 6]));
    let restored = image::RgbImage::from(ImageArray::from(image::DynamicImage::ImageRgb8(rgb)));
    assert_eq!(restored.width(), 2);
    assert_eq!(restored.height(), 2);
    assert_eq!(restored.get_pixel(0, 0), &image::Rgb([1, 2, 3]));
    assert_eq!(restored.get_pixel(1, 1), &image::Rgb([4, 5, 6]));
}

#[test]
fn sharpen_keeps_constant_images_unchanged() {
    let img = ImageArray::from(rgb_fill(4, 5, [100, 100, 100]));
    assert_eq!(img.clone().sharpen(), img);
}

#[test]
fn sharpen_boosts_center_and_flattens_edges() {
    let mut data = vec![10_u8; 27];
    data[12] = 20;
    let sharpened = ImageArray::from(Array3::from_shape_vec((3, 3, 3), data).unwrap()).sharpen();
    let array = Array3::<f32>::from(sharpened);
    assert_eq!(array[[1, 1, 0]], 60.0);
    assert_eq!(array[[0, 0, 0]], 10.0);
    assert_eq!(array[[0, 1, 0]], 0.0);
}

#[test]
fn sharpen_preserves_dimensions_of_small_images() {
    let img = ImageArray::from(rgb_fill(2, 2, [100, 100, 100]));
    let sharpened = img.clone().sharpen();
    assert_eq!(Array3::<f32>::from(sharpened.clone()).shape(), &[2, 2, 3]);
    assert_eq!(sharpened, img);
}

#[test]
fn reduce_color_with_zero_factor_is_identity() {
    let img = ImageArray::from(gradient_u8(3, 4));
    assert_eq!(img.clone().reduce_color(0), img);
}

#[test]
fn reduce_color_quantizes_to_power_of_two_steps() {
    assert_eq!(pixel(&single_pixel(11.0).reduce_color(1))[0], 12.0);
    assert_eq!(pixel(&single_pixel(10.0).reduce_color(1))[0], 10.0);
    assert_eq!(pixel(&single_pixel(100.0).reduce_color(3))[0], 104.0);
}

#[test]
fn reduce_color_with_max_factor_collapses_midtones() {
    assert_eq!(pixel(&single_pixel(127.0).reduce_color(8))[0], 0.0);
    assert_eq!(pixel(&single_pixel(128.0).reduce_color(8))[0], 255.0);
}

#[test]
fn reduce_color_treats_oversized_factors_like_the_maximum() {
    let img = ImageArray::from(gradient_u8(3, 4));
    assert_eq!(img.clone().reduce_color(9), img.reduce_color(8));
}

#[test]
fn blowout_with_zero_factors_is_identity() {
    let img = ImageArray::from(gradient_u8(3, 4));
    assert_eq!(img.clone().blowout(0, 0), img);
}

#[test]
fn blowout_keeps_neutral_gray_stable() {
    let img = ImageArray::from(rgb_fill(2, 2, [128, 128, 128]));
    assert_eq!(img.clone().blowout(4, 4), img);
}

#[test]
fn blowout_darkens_saturated_red_luma() {
    let array = Array3::<u8>::from(ImageArray::from(rgb_fill(1, 1, [255, 0, 0])).blowout(2, 0));
    assert_eq!(array[[0, 0, 0]], 203);
    assert_eq!(array[[0, 0, 1]], 0);
    assert_eq!(array[[0, 0, 2]], 0);
}

#[test]
fn blowout_mutes_saturated_red_chroma() {
    let array = Array3::<u8>::from(ImageArray::from(rgb_fill(1, 1, [255, 0, 0])).blowout(0, 1));
    assert_eq!(array[[0, 0, 0]], 184);
    assert_eq!(array[[0, 0, 1]], 30);
    assert_eq!(array[[0, 0, 2]], 30);
}

#[test]
fn chroma_aberrate_with_zero_coords_is_identity() {
    let img = ImageArray::from(gradient_u8(3, 4));
    let coords = AberrationCoords::new(0, 0, 0, 0, 0, 0);
    assert_eq!(img.clone().chroma_aberrate(coords), img);
}

#[test]
fn chroma_aberrate_compression_overlays_only_target_channel() {
    let img = ImageArray::from(gradient_u8(4, 4));
    let coords = AberrationCoords::new(1, 0, 0, 0, 0, 1);
    let original = Array3::<u8>::from(img.clone());
    let result = Array3::<u8>::from(img.chroma_aberrate(coords));
    assert_eq!(result.shape(), &[4, 4, 3]);
    assert_eq!(result.slice(s![.., 0, 0]), original.slice(s![.., 0, 0]));
    for channel in 1..3 {
        assert_eq!(
            result.slice(s![.., .., channel]),
            original.slice(s![.., .., channel])
        );
    }
    assert_ne!(result.slice(s![.., .., 0]), original.slice(s![.., .., 0]));
}

#[test]
fn chroma_aberrate_expansion_resamples_only_target_channel() {
    let img = ImageArray::from(gradient_u8(4, 4));
    let coords = AberrationCoords::new(0, 0, 0, 1, 0, 0);
    let original = Array3::<u8>::from(img.clone());
    let result = Array3::<u8>::from(img.chroma_aberrate(coords));
    assert_eq!(result.shape(), &[4, 4, 3]);
    for channel in 1..3 {
        assert_eq!(
            result.slice(s![.., .., channel]),
            original.slice(s![.., .., channel])
        );
    }
    assert_ne!(result.slice(s![.., .., 0]), original.slice(s![.., .., 0]));
}

#[test]
fn chroma_aberrate_clamps_extreme_coords_without_panicking() {
    let img = ImageArray::from(gradient_u8(4, 4));
    let coords = AberrationCoords::new(999, 999, 5, 999, 999, 7);
    let result = Array3::<u8>::from(img.chroma_aberrate(coords));
    assert_eq!(result.shape(), &[4, 4, 3]);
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
                let expected = 128.0
                    + (rng::hash_xy(42, bx as u32, by as u32, c as u32, 0) % u64::from(span))
                        as f32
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
            (rng::hash_xy(42, bx as u32, by as u32, 0, 0) % u64::from(span)) as f32
                - f32::from(strength)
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
        let expected = 128.0 + (rng::hash_xy(42, 0, 0, c as u32, 0) % u64::from(span)) as f32
            - f32::from(strength);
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
