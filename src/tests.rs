use super::*;

mod lossy;
mod noise;
mod pixels;
mod rng_effects;

fn rgb_fill(height: usize, width: usize, channels: [u8; 3]) -> Array3<u8> {
    Array3::from_shape_fn((height, width, 3), |(_y, _x, c)| channels[c])
}

fn gradient_u8(height: usize, width: usize) -> Array3<u8> {
    Array3::from_shape_fn((height, width, 3), |(y, x, c)| {
        ((y * width + x + c) % 256) as u8
    })
}

fn assert_close(actual: f32, expected: f32, tolerance: f32) {
    assert!(
        (actual - expected).abs() < tolerance,
        "expected {expected}, got {actual}"
    );
}
