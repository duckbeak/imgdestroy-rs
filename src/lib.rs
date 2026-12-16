//! Lossy image degradation through repeated JPEG-like compression and
//! destruction effects.

mod compress;
mod effect_parser;
mod effects;
mod image_array;
mod noise;
mod rng;

#[cfg(test)]
mod tests;

use ndarray::{Zip, prelude::*};

pub use crate::effect_parser::{gen_effectlist, parse_chain};
pub use crate::effects::{Effect, EffectParserError};
pub use crate::image_array::{AberrationCoords, ImageArray, ImgDestroyError};

/// Converts an RGB image (H x W x 3) to YUV with BT.601 coefficients.
fn rgb2yuv(rgb: &Array3<u8>) -> Array3<f32> {
    let mut yuv: Array3<f32> = Array3::default(rgb.raw_dim());
    let mut rgb: Array3<f32> = rgb.mapv(f32::from);

    let (r, g, b) = rgb.multi_slice_mut((s![.., .., 0], s![.., .., 1], s![.., .., 2]));
    let (y, u, v) = yuv.multi_slice_mut((s![.., .., 0], s![.., .., 1], s![.., .., 2]));

    Zip::from(&r)
        .and(&g)
        .and(&b)
        .map_assign_into(y, |r, g, b| 0.299 * r + 0.587 * g + 0.114 * b);
    Zip::from(&r)
        .and(&g)
        .and(&b)
        .map_assign_into(u, |r, g, b| -0.169 * r - 0.331 * g + 0.500 * b + 128.);
    Zip::from(&r)
        .and(&g)
        .and(&b)
        .map_assign_into(v, |r, g, b| 0.500 * r - 0.419 * g - 0.081 * b + 128.);

    yuv
}

/// Converts a YUV image (H x W x 3, U/V centered at 128) back to RGB.
fn yuv2rgb(yuv: &Array3<f32>) -> Array3<f32> {
    let mut rgb: Array3<f32> = Array3::default(yuv.raw_dim());
    let mut yuv = yuv - 128.;

    let (r, g, b) = rgb.multi_slice_mut((s![.., .., 0], s![.., .., 1], s![.., .., 2]));
    let (y, u, v) = yuv.multi_slice_mut((s![.., .., 0], s![.., .., 1], s![.., .., 2]));

    Zip::from(&y)
        .and(&v)
        .map_assign_into(r, |y, v| y + 1.402 * v + 128.);
    Zip::from(&y)
        .and(&u)
        .and(&v)
        .map_assign_into(g, |y, u, v| y - 0.344 * u - 0.714 * v + 128.);
    Zip::from(&y)
        .and(&u)
        .map_assign_into(b, |y, u| y + 1.772 * u + 128.);

    rgb
}
