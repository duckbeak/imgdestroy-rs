use super::assert_close;
use crate::noise::{gauss_at, gauss_field, smooth_noise_field, white_noise_field};

#[test]
fn gauss_at_golden_values_match_reference_math() {
    assert_eq!(gauss_at(3, 5, 0, 42, 10), -0.83832407_f32);
    assert_eq!(gauss_at(3, 5, 1, 42, 10), 0.36347196_f32);
}

#[test]
fn gauss_field_statistics_match_unit_normal() {
    let field = gauss_field(7, (256, 256), 10, None);
    let n = field.len() as f64;
    let mean = field.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = field.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n - mean * mean;
    let max_abs = field.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    assert_close(mean as f32, 0.0, 0.02);
    assert_close(var as f32, 1.0, 0.1);
    assert!(max_abs <= 3.5, "bounded tail violated: {max_abs}");
}

#[test]
fn gauss_field_is_deterministic() {
    let a = gauss_field(7, (64, 64), 10, None);
    let b = gauss_field(7, (64, 64), 10, None);
    assert_eq!(a, b, "same seed and salt must reproduce the field");
}

#[test]
fn gauss_field_channel_none_equals_channel_zero() {
    let default_c = gauss_field(9, (16, 16), 10, None);
    let zero_c = gauss_field(9, (16, 16), 10, Some(0));
    let one_c = gauss_field(9, (16, 16), 10, Some(1));
    assert_eq!(default_c, zero_c, "None must mean channel 0");
    assert_ne!(one_c, zero_c, "chroma layers must decorrelate from luma");
}

#[test]
fn white_noise_field_stays_in_unit_range_and_is_deterministic() {
    let a = white_noise_field(42, (64, 64), 10, None);
    assert!(a.iter().all(|&v| (0.0..1.0).contains(&v)));
    assert_eq!(a, white_noise_field(42, (64, 64), 10, None));
}

#[test]
fn white_noise_field_seeds_and_channels_decorrelate() {
    let base = white_noise_field(1, (64, 64), 10, None);
    assert_ne!(base, white_noise_field(2, (64, 64), 10, None));
    assert_ne!(base, white_noise_field(1, (64, 64), 10, Some(1)));
}

#[test]
fn smooth_noise_field_stays_in_unit_range() {
    let field = smooth_noise_field(11, (37, 23), 5, 4);
    assert!(field.iter().all(|&v| (0.0..1.0).contains(&v)));
}
