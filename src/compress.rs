use ndarray::{Zip, prelude::*};
use ndarray_conv::{ConvExt, ConvMode, PaddingMode};
use ndrustfft::{nddct2_inplace, nddct3_inplace};

use crate::{image_array::ImageArray, rgb2yuv, yuv2rgb};

const BASE_LUMA_Q: [[u16; 8]; 8] = [
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
];

const BASE_CHROMA_Q: [[u16; 8]; 8] = [
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
];

pub fn simple_subsample(mat: &ArrayView2<f32>, factor: usize) -> Array2<f32> {
    let mat = mat
        .conv(
            &array![[0.25, 0.25], [0.25, 0.25]],
            // Same anchor = bottom left, not top right
            ConvMode::Explicit {
                padding: [[0, 1], [0, 1]],
                strides: [1, 1],
            },
            PaddingMode::Replicate,
        )
        .unwrap_or(mat.to_owned());
    mat.slice_move(s![..;factor, ..;factor])
}

pub fn simple_unsubsample(img: &ArrayView2<f32>, factor: usize) -> Array2<f32> {
    Array2::<f32>::from_shape_fn(img.raw_dim() * factor, |(i, j)| {
        img.get((i / factor, j / factor)).copied().unwrap_or(0.0)
    })
}

/// A JPEG-like codec: 8x8 DCT tiles, standard JPEG quantization tables with
/// quality scaling, and 2x chroma subsampling.
///
/// The image is held in YUV space (U/V centered at 128).
/// Default quality level is 50.
#[derive(Clone)]
pub struct ImageCompressor {
    image: Array3<f32>,
    shape: (usize, usize),

    luma_q: Array2<u16>,
    chroma_q: Array2<u16>,

    dfft_handler: ndrustfft::DctHandler<f32>,
}

impl ImageCompressor {
    pub fn from_rgb(rgb: Array3<u8>) -> Self {
        ImageCompressor::from_yuv(rgb2yuv(&rgb))
    }

    pub fn from_yuv(yuv: Array3<f32>) -> Self {
        let shape = (yuv.dim().0, yuv.dim().1);
        ImageCompressor {
            image: yuv,
            shape,
            luma_q: Array2::<u16>::from_shape_fn((8, 8), |(i, j)| BASE_LUMA_Q[i][j]),
            chroma_q: Array2::<u16>::from_shape_fn((8, 8), |(i, j)| BASE_CHROMA_Q[i][j]),
            dfft_handler: ndrustfft::DctHandler::new(8),
        }
    }

    fn scale_quantizers(&self, factor: Option<u8>) -> (Array2<f32>, Array2<f32>) {
        let factor: u16 = factor.unwrap_or(50).clamp(1, 100).into();
        let scale = u32::from(if factor < 50 {
            5000 / factor
        } else {
            200 - 2 * factor
        });

        let scaler = |mat: &Array2<u16>| {
            ((scale * mat.mapv(u32::from) + 50) / 100)
                .mapv(|v| v as f32)
                .clamp(1., f32::MAX)
        };
        (scaler(&self.luma_q), scaler(&self.chroma_q))
    }

    fn compress_tile(
        &self,
        tile: &ArrayView2<f32>,
        out: &mut ArrayViewMut2<f32>,
        quantizer: &Array2<f32>,
    ) {
        out.assign(tile);
        out.mapv_inplace(|tile| tile - 128.);

        nddct2_inplace(out, &self.dfft_handler, 0);
        nddct2_inplace(out, &self.dfft_handler, 1);

        Zip::from(&mut *out)
            .and(quantizer.view())
            .for_each(|v, &q| *v = (*v / q).round() * q);

        nddct3_inplace(out, &self.dfft_handler, 0);
        nddct3_inplace(out, &self.dfft_handler, 1);

        out.mapv_inplace(|v| (v / 256. + 128.).clamp(0., 255.));
    }

    fn compress_y(&mut self, quantizer: &Array2<f32>) {
        let mut y2: Array2<f32> = Array2::zeros((
            (self.shape.0 + (8 - self.shape.0 % 8) % 8).max(8),
            (self.shape.1 + (8 - self.shape.1 % 8) % 8).max(8),
        ));
        let mut y_padded = Array2::<f32>::zeros(y2.dim());
        y_padded
            .slice_mut(s![..self.image.dim().0, ..self.image.dim().1])
            .assign(&self.image.slice(s![.., .., 0]));

        let width = y2.ncols() / 8;
        y_padded
            .windows_with_stride((8, 8), (8, 8))
            .into_iter()
            .enumerate()
            .for_each(|(idx, tile)| {
                self.compress_tile(
                    &tile,
                    &mut y2.slice_mut(s![
                        8 * (idx / width)..8 * (idx / width + 1),
                        8 * (idx % width)..8 * (idx % width + 1)
                    ]),
                    quantizer,
                );
            });
        self.image
            .slice_mut(s![.., .., 0])
            .assign(&y2.slice(s![..self.shape.0, ..self.shape.1]));
    }

    fn compress_uv(&mut self, quantizer: &Array2<f32>) {
        let mut uv2: Array3<f32> = Array3::zeros((
            (self.shape.0.div_ceil(2) + (8 - self.shape.0.div_ceil(2) % 8) % 8).max(16),
            (self.shape.1.div_ceil(2) + (8 - self.shape.1.div_ceil(2) % 8) % 8).max(16),
            2,
        ));

        let width = uv2.dim().1 / 8;
        let shape = (uv2.dim().0, uv2.dim().1);
        self.image
            .slice(s![.., .., 1..])
            .axis_iter(Axis(2))
            .map(|mat| simple_subsample(&mat, 2))
            .map(|mat| {
                Array2::<f32>::from_shape_fn(shape, |(i, j)| {
                    mat.get((i, j)).copied().unwrap_or_default()
                })
            })
            .enumerate()
            .for_each(|(channel, mat)| {
                mat.windows_with_stride((8, 8), (8, 8))
                    .into_iter()
                    .enumerate()
                    .for_each(|(idx, tile)| {
                        self.compress_tile(
                            &tile,
                            &mut uv2.slice_mut(s![
                                8 * (idx / width)..8 * (idx / width + 1),
                                8 * (idx % width)..8 * (idx % width + 1),
                                channel
                            ]),
                            quantizer,
                        );
                    });
            });
        self.image.slice_mut(s![.., .., 1]).assign(
            &simple_unsubsample(&uv2.slice(s![.., .., 0]), 2)
                .slice(s![..self.shape.0, ..self.shape.1]),
        );
        self.image.slice_mut(s![.., .., 2]).assign(
            &simple_unsubsample(&uv2.slice(s![.., .., 1]), 2)
                .slice(s![..self.shape.0, ..self.shape.1]),
        );
    }

    /// Compresses the image at the given JPEG quality, consuming self.
    pub fn compress(mut self, quality: Option<u8>) -> Self {
        let (luma_q, chroma_q) = self.scale_quantizers(quality);

        self.compress_y(&luma_q);
        self.compress_uv(&chroma_q);

        self
    }
}

impl std::fmt::Debug for ImageCompressor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageCompressor")
            .field("image", &self.image)
            .field("shape", &self.shape)
            .field("luma_q", &self.luma_q)
            .finish()
    }
}

impl PartialEq for ImageCompressor {
    fn eq(&self, other: &Self) -> bool {
        self.image == other.image
    }
}

impl From<ImageCompressor> for Array3<f32> {
    fn from(value: ImageCompressor) -> Self {
        yuv2rgb(&value.image)
    }
}

impl From<ImageCompressor> for Array3<u8> {
    fn from(value: ImageCompressor) -> Self {
        yuv2rgb(&value.image).mapv(|v| v.clamp(0., 255.) as u8)
    }
}

impl From<ImageCompressor> for ImageArray {
    fn from(value: ImageCompressor) -> Self {
        let image: Array3<u8> = value.into();
        ImageArray::from(image)
    }
}

impl From<ImageArray> for ImageCompressor {
    fn from(value: ImageArray) -> Self {
        let image: Array3<u8> = value.into();
        ImageCompressor::from_rgb(image)
    }
}
