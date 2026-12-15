use std::ops::AddAssign;

use log::{info, warn};
use ndarray::{Zip, prelude::*};
use ndarray_conv::{ConvExt, ConvMode, PaddingMode};

use crate::{compress::ImageCompressor, rgb2yuv, rng, yuv2rgb};

#[derive(Debug)]
pub enum ImgDestroyError {
    BufferTooSmallError,
    MemoryLayoutError,
    ShapeError,
}

impl std::fmt::Display for ImgDestroyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BufferTooSmallError => write!(f, "Buffer too small!"),
            Self::MemoryLayoutError => {
                write!(f, "Cannot obtain array slice, nonstandard memory layout")
            }
            Self::ShapeError => write!(f, "Cannot convert vector to array, wrong shape"),
        }
    }
}

impl std::error::Error for ImgDestroyError {}

pub fn plane2array(img: image::GrayImage) -> Result<Array2<u8>, ImgDestroyError> {
    Array2::from_shape_vec(
        (img.height() as usize, img.width() as usize),
        img.into_raw(),
    )
    .map_err(|_e| ImgDestroyError::ShapeError)
}

pub fn plane2img(array: &ArrayView2<u8>) -> Result<image::GrayImage, ImgDestroyError> {
    let array = array.as_standard_layout();
    match array.as_slice() {
        Some(slice) => {
            image::GrayImage::from_raw(array.dim().1 as u32, array.dim().0 as u32, slice.to_vec())
                .ok_or(ImgDestroyError::BufferTooSmallError)
        }
        None => Err(ImgDestroyError::MemoryLayoutError),
    }
}

/// Downsampling + nearest-neighbor upscale.
///
/// Downsamples a plane by `factor`, then upscales back to the plane's
/// original shape, replicating each coarse sample into an f×f block.
/// With `blur` the downsample is a box filter, without it the top-left
/// sample of each block is kept.
///
/// Factor components must be `>= 1`; [`ImageArray::decimate`] clamps before calling.
pub fn resample(img: &ArrayView2<f32>, factor: (usize, usize), blur: bool) -> Array2<f32> {
    let (h, w) = img.dim();
    let (fy, fx) = factor;

    if blur {
        let coarse = Array2::from_shape_fn((h.div_ceil(fy), w.div_ceil(fx)), |(by, bx)| {
            let block = img.slice(s![
                by * fy..(by * fy + fy).min(h),
                bx * fx..(bx * fx + fx).min(w)
            ]);
            block.sum() / block.len() as f32
        });
        Array2::from_shape_fn((h, w), |(y, x)| coarse[[y / fy, x / fx]])
    } else {
        Array2::from_shape_fn((h, w), |(y, x)| img[[y / fy * fy, x / fx * fx]])
    }
}

/// Offsets and channel picks for [`ImageArray::chroma_aberrate`].
///
/// One channel is shrunk toward the image center and overlaid back
/// (`compress_*`), another is scaled up and cropped back to size
/// (`expand_*`), simulating lens chromatic aberration. Channels are indexed
/// 0 = red, 1 = green, 2 = blue and clamped to that range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AberrationCoords {
    compress_x: u32,
    compress_y: u32,
    compress_c: usize,
    expand_x: u32,
    expand_y: u32,
    expand_c: usize,
}

impl AberrationCoords {
    pub fn new(
        compress_x: u32,
        compress_y: u32,
        compress_channel: usize,
        expand_x: u32,
        expand_y: u32,
        expand_channel: usize,
    ) -> Self {
        AberrationCoords {
            compress_x,
            compress_y,
            compress_c: compress_channel.clamp(0, 2),
            expand_x,
            expand_y,
            expand_c: expand_channel.clamp(0, 2),
        }
    }
}

/// An RGB image kept as an `Array3<f32>` (H x W x 3) plus chained degradation effects.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ImageArray {
    image: Array3<f32>,
}

impl ImageArray {
    pub fn new(height: usize, width: usize) -> Self {
        ImageArray {
            image: Array3::zeros((height, width, 3)),
        }
    }

    fn get_u8(&self) -> Array3<u8> {
        self.image.mapv(|v| v.clamp(0., 255.) as u8)
    }
    fn get_f32(&self) -> Array3<f32> {
        self.image.clone()
    }

    /// Convolves each color channel with a 3x3 sharpening kernel
    pub fn sharpen(mut self) -> Self {
        if let Some(mat) = self
            .image
            .axis_iter(Axis(2))
            .map(|mat| {
                mat.conv(
                    &array![[0., -1., 0.], [-1., 5., -1.], [0., -1., 0.]],
                    ConvMode::Same,
                    PaddingMode::Replicate,
                )
                .unwrap_or(mat.to_owned())
                .insert_axis(Axis(2))
            })
            .reduce(|acc, mat| ndarray::concatenate![Axis(2), acc, mat])
        {
            self.image = mat;
        }
        self
    }

    /// Posterizes the image by rounding each channel value to a
    /// multiple of `2^factor`; `factor` is clamped to [0, 8].
    pub fn reduce_color(mut self, factor: u8) -> Self {
        let f: f32 = 2_u16.pow(factor.clamp(0, 8).into()).clamp(1, 255).into();
        self.image = (self.image / f).round() * f;
        self
    }

    /// Amplifies luma contrast and chroma saturation in YUV space around
    /// the midpoint 128; channels clip at 0 and 255.
    ///
    /// A factor of 0 leaves that component unchanged.
    pub fn blowout(mut self, luma_factor: u8, chroma_factor: u8) -> Self {
        if luma_factor == 0 && chroma_factor == 0 {
            return self;
        }

        let mut yuv = rgb2yuv(&self.get_u8());
        let luma_factor: f32 = luma_factor.into();
        let chroma_factor: f32 = chroma_factor.into();

        let chroma_premult = yuv
            .slice(s![.., .., 0])
            .mapv(|v| chroma_factor * (128. - (127. - v).abs()) / 128.);

        if luma_factor > 0. {
            yuv.slice_mut(s![.., .., 0])
                .map_inplace(|v| *v = (luma_factor * (*v - 128.)).clamp(-128., 128.) + 128.0);
        }
        if chroma_factor > 0. {
            Zip::from(yuv.slice_mut(s![.., .., 1]))
                .and(&chroma_premult)
                .for_each(|v, c| *v = (c * (*v - 128.)).clamp(-128., 128.) + 128.);
            Zip::from(yuv.slice_mut(s![.., .., 2]))
                .and(&chroma_premult)
                .for_each(|v, c| *v = (c * (*v - 128.)).clamp(-128., 128.) + 128.);
        }
        self.image = yuv2rgb(&yuv);
        self
    }

    /// Shifts one channel toward the image center and another away from it,
    /// simulating lens chromatic aberration; see [`AberrationCoords`].
    ///
    /// Offsets of 0 skip the corresponding operation.
    pub fn chroma_aberrate(mut self, amount: AberrationCoords) -> Self {
        if amount.compress_x != 0 || amount.compress_y != 0 {
            let cx = amount.compress_x.clamp(0, (self.image.dim().1 / 2) as u32);
            let cy = amount.compress_y.clamp(0, (self.image.dim().0 / 2) as u32);

            plane2img(&self.get_u8().slice(s![.., .., amount.compress_c]))
                .map(|mut plane| {
                    let (w, h) = (plane.width(), plane.height());
                    let top = image::DynamicImage::ImageLuma8(plane.clone())
                        .thumbnail_exact((w - 2 * cx).max(1), (h - 2 * cy).max(1));
                    image::imageops::overlay(&mut plane, &top.into_luma8(), cx.into(), cy.into());

                    plane2array(plane)
                        .map(|plane| {
                            self.image
                                .slice_mut(s![.., .., amount.compress_c])
                                .assign(&plane.mapv(f32::from));
                        })
                        .unwrap_or_else(|e| warn!("Chroma plane conversion error: {}", e));
                })
                .unwrap_or_else(|e| warn!("Chroma plane conversion error: {}", e));
        }

        if amount.expand_x != 0 || amount.expand_y != 0 {
            let ex = amount.expand_x.clamp(0, (self.image.dim().1 / 2) as u32);
            let ey = amount.expand_y.clamp(0, (self.image.dim().0 / 2) as u32);

            plane2img(&self.get_u8().slice(s![.., .., amount.expand_c]))
                .map(|plane| {
                    let (w, h) = (plane.width(), plane.height());
                    let plane = image::DynamicImage::ImageLuma8(plane)
                        .resize_exact(w + 2 * ex, h + 2 * ey, image::imageops::Triangle)
                        .crop_imm(ex, ey, w, h);

                    plane2array(plane.into())
                        .map(|plane| {
                            self.image
                                .slice_mut(s![.., .., amount.expand_c])
                                .assign(&plane.mapv(f32::from));
                        })
                        .unwrap_or_else(|e| warn!("Chroma plane conversion error: {}", e));
                })
                .unwrap_or_else(|e| warn!("Chroma plane conversion error: {}", e));
        }
        self
    }

    /// Compresses the image once with the JPEG-like codec; `None` means quality 50.
    pub fn compress(mut self, quality: Option<u8>) -> Self {
        self.image = ImageCompressor::from_rgb(self.get_u8())
            .compress(quality)
            .into();
        self
    }

    /// Compresses the image `passes` times, with the quality ramping from
    /// 50 down to 1 across the passes; 0 passes leaves the image unchanged.
    pub fn repeat_compression(mut self, passes: u8) -> Self {
        if passes == 0 {
            return self;
        }

        let comp = ImageCompressor::from_rgb(self.get_u8());
        self.image = ndarray::linspace::<f32>(50., 1., passes.clamp(1, 50).into())
            .map(|q| q.trunc() as u8)
            .inspect(|q| info!("Compressing with quality {q}"))
            .fold(comp, |comp, q| comp.compress(Some(q)))
            .into();

        self
    }

    /// Pixelation (`blur = true`) or aliasing decimation (`blur = false`) by `factor`.
    /// Output shape always equals input shape.
    ///
    /// Factor components are clamped to `[1, dimension]`
    pub fn decimate(mut self, factor: (usize, usize), blur: bool) -> Self {
        let (h, w) = (self.image.dim().0, self.image.dim().1);
        let factor = (factor.0.clamp(1, h.max(1)), factor.1.clamp(1, w.max(1)));
        let mat = self
            .image
            .axis_iter(Axis(2))
            .map(|plane| resample(&plane, factor, blur).insert_axis(Axis(2)))
            .reduce(|acc, plane| ndarray::concatenate![Axis(2), acc, plane])
            .expect("ImageArray always has 3 channels");
        self.image = mat;
        self
    }

    /// Add simple noise to the image.
    ///
    /// Mono `false` adds colourful static, `true` monocolour grain.
    /// Block controls grain block size, minimum 1 = noise for each pixel
    pub fn add_noise(mut self, strength: u8, seed: u64, mono: bool, block: u32) -> Self {
        if strength == 0 {
            return self;
        }
        let block = block.max(1) as usize;

        let span = 2 * u32::from(strength) + 1;
        let (h, w, c) = self.image.dim();
        for i in 0..c {
            let channel = if mono { 0 } else { i };
            let offsets: Array2<f32> = Array2::from_shape_fn((h, w), |(y, x)| {
                let r = rng::hash_xy(
                    seed,
                    (x / block) as u32,
                    (y / block) as u32,
                    channel as u32,
                    0,
                );
                (r % u64::from(span)) as f32 - f32::from(strength)
            });
            self.image.slice_mut(s![.., .., i]).add_assign(&offsets);
        }

        self
    }

    /// Sets random pixels to black or white.
    ///
    /// Each pixel is masked independently with probability `p`; the mask
    /// `mask_low` selects the fill value: `false` for white (255), `true` for black (0).
    pub fn mask_pixels(mut self, p: f32, seed: u64, mask_low: bool) -> Self {
        if p == 0.0 {
            return self;
        }

        let threshold = (p * 2.0f32.powi(64)) as u64;
        let (h, w, c) = self.image.dim();
        let mask_val = if mask_low { 0.0 } else { 255.0 };
        let mask: Array2<bool> = Array2::from_shape_fn((h, w), |(y, x)| {
            rng::hash_xy(seed, x as u32, y as u32, 0, 1) < threshold
        });
        for i in 0..c {
            Zip::from(self.image.slice_mut(s![.., .., i]))
                .and(&mask)
                .for_each(|v, m| {
                    if *m {
                        *v = mask_val;
                    }
                });
        }
        self
    }

    /// Like pixel mask, but smooth blobs.
    ///
    /// multi-octave value noise on a `cell`-sized lattice: each octave
    /// doubles cell size and halves its weight, the normalized sum is
    /// compared against `level`. The field is bell-shaped around 0.5,
    /// so `level` is *not* a probability.
    ///
    /// `level <= 0` is a no-op; `level >= 1` destroys the whole frame
    /// (the field stays below 1 everywhere).
    /// The mask is shared by all three channels, destroyed pixels become 255.0, or 0.0.
    pub fn mask_regions(
        mut self,
        level: f32,
        seed: u64,
        cell: u32,
        octaves: u8,
        mask_low: bool,
    ) -> Self {
        if level <= 0.0 || level.is_nan() {
            return self;
        }
        let (h, w, c) = self.image.dim();
        let mask: Array2<bool> =
            smooth_noise_field(seed, (h, w), cell, octaves).mapv(|v| v < level);
        let mask_val = if mask_low { 0.0 } else { 255.0 };
        for i in 0..c {
            Zip::from(self.image.slice_mut(s![.., .., i]))
                .and(&mask)
                .for_each(|v, m| {
                    if *m {
                        *v = mask_val;
                    }
                });
        }
        self
    }
}

/// Quintic fade `6t⁵ − 15t⁴ + 10t³`
fn fade(t: f32) -> f32 {
    let t3 = t * t * t;
    t3 * (6.0 * t * t - 15.0 * t + 10.0)
}

/// Grid-cached multi-octave value noise, normalized to [0, 1).
///
/// Each octave halves its weight and doubles the lattice cell size
/// (saturating, so oversized `cell` values cannot overflow).
/// lattice corners are hashed once per octave.
fn smooth_noise_field(seed: u64, (h, w): (usize, usize), cell: u32, octaves: u8) -> Array2<f32> {
    let cell = cell.max(1) as usize;
    let octaves = octaves.clamp(1, 8) as usize;
    let cells: Vec<usize> = (0..octaves).map(|o| cell.saturating_mul(1 << o)).collect();
    let grids: Vec<Array2<f32>> = cells
        .iter()
        .enumerate()
        .map(|(o, &cell_o)| {
            let (gh, gw) = (h.div_ceil(cell_o) + 1, w.div_ceil(cell_o) + 1);
            Array2::from_shape_fn((gh, gw), |(iy, ix)| {
                (rng::hash_xy(seed, ix as u32, iy as u32, 0, 2 + o as u64) >> 40) as f32
                    * 2f32.powi(-24)
            })
        })
        .collect();

    Array2::from_shape_fn((h, w), |(y, x)| {
        let mut field = 0.0;
        let mut norm = 0.0;
        for (o, (&cell_o, corners)) in cells.iter().zip(&grids).enumerate() {
            let weight = 0.5f32.powi(o as i32);
            let inv_cell = 1.0 / cell_o as f32;

            let ix = x / cell_o;
            let iy = y / cell_o;
            let sx = fade((x % cell_o) as f32 * inv_cell);
            let sy = fade((y % cell_o) as f32 * inv_cell);
            let top = corners[[iy, ix]] + (corners[[iy, ix + 1]] - corners[[iy, ix]]) * sx;
            let bottom =
                corners[[iy + 1, ix]] + (corners[[iy + 1, ix + 1]] - corners[[iy + 1, ix]]) * sx;

            field += (top + (bottom - top) * sy) * weight;
            norm += weight;
        }
        field / norm
    })
}

impl From<Array3<u8>> for ImageArray {
    fn from(value: Array3<u8>) -> Self {
        ImageArray {
            image: value.mapv(f32::from),
        }
    }
}

impl From<Array3<f32>> for ImageArray {
    fn from(value: Array3<f32>) -> Self {
        ImageArray { image: value }
    }
}

impl From<image::DynamicImage> for ImageArray {
    fn from(value: image::DynamicImage) -> Self {
        let image = Array3::from_shape_vec(
            (value.height() as usize, value.width() as usize, 3),
            value.into_rgb8().into_raw(),
        )
        .unwrap_or_default()
        .mapv(f32::from);
        ImageArray { image }
    }
}

impl From<ImageArray> for Array3<u8> {
    fn from(value: ImageArray) -> Self {
        value.get_u8()
    }
}

impl From<ImageArray> for Array3<f32> {
    fn from(value: ImageArray) -> Self {
        value.get_f32()
    }
}

impl From<ImageArray> for image::RgbImage {
    fn from(value: ImageArray) -> Self {
        let array = value.get_u8();
        array.as_standard_layout().as_slice().map_or(
            image::RgbImage::new(array.dim().1 as u32, array.dim().0 as u32),
            |slice| {
                image::RgbImage::from_raw(
                    array.dim().1 as u32,
                    array.dim().0 as u32,
                    slice.to_vec(),
                )
                .unwrap_or(image::RgbImage::new(
                    array.dim().1 as u32,
                    array.dim().0 as u32,
                ))
            },
        )
    }
}
