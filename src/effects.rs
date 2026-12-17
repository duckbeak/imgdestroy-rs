use std::borrow::Borrow;

use log::info;

use crate::image_array::{AberrationCoords, ImageArray};
use crate::rng::stream_seed;

/// Effects that can be applied to an image
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum Effect {
    /// posterize
    ReduceColor(u8),
    /// unsharp mask
    Sharpen,
    /// one JPEG-like compression at specified quality level
    Compress(u8),
    /// specified number of compression passes, quality ramping down 50 -> 1
    RepeatCompress(u8),
    /// increase luma and chroma saturation by factor
    Blowout { luma: u8, chroma: u8 },
    /// expand or contract colour channel by a number of pixels
    ChromaAberrate(AberrationCoords),
    /// pixelate `fy`x`fx` blocks, nearest-neighbor upscale
    Pixellate(u32, u32),
    /// keep each block's top-left sample, nearest-neighbor upscale
    Moire(u32, u32),
    /// add simple noise to the image
    Noise {
        strength: u8,
        seed: Option<u64>,
        is_mono: bool,
        block: u32,
    },
    /// add noise to image per scanline
    ScanlineNoise {
        strength: u8,
        seed: Option<u64>,
        color_only: bool,
        linesize: u32,
    },
    PixelMask {
        probability: f32,
        seed: Option<u64>,
        mask_black: bool,
    },
    /// destroy smooth noise-driven regions below a field level
    SmoothMask {
        level: f32,
        seed: Option<u64>,
        cell: u32,
        octaves: u8,
        mask_black: bool,
    },
}

impl Effect {
    pub fn apply(&self, img: ImageArray, stream: u64) -> ImageArray {
        info!("Applying effect: {self:?} (stream: {stream})");
        match self {
            Effect::ReduceColor(factor) => img.reduce_color(*factor),
            Effect::Sharpen => img.sharpen(),
            Effect::Compress(quality) => img.compress(Some(*quality)),
            Effect::RepeatCompress(passes) => img.repeat_compression(*passes),
            Effect::Blowout { luma, chroma } => img.blowout(*luma, *chroma),
            Effect::ChromaAberrate(aberration_coords) => img.chroma_aberrate(*aberration_coords),
            Effect::Pixellate(y, x) => img.decimate((*y as usize, *x as usize), true),
            Effect::Moire(y, x) => img.decimate((*y as usize, *x as usize), false),
            Effect::Noise {
                strength,
                seed,
                is_mono,
                block,
            } => img.add_noise(*strength, seed.unwrap_or(stream), *is_mono, *block),
            Effect::ScanlineNoise {
                strength,
                seed,
                color_only,
                linesize,
            } => img.add_scanline_noise(*strength, seed.unwrap_or(stream), *color_only, *linesize),
            Effect::PixelMask {
                probability,
                seed,
                mask_black,
            } => img.mask_pixels(*probability, seed.unwrap_or(stream), *mask_black),
            Effect::SmoothMask {
                level,
                seed,
                cell,
                octaves,
                mask_black,
            } => img.mask_regions(*level, seed.unwrap_or(stream), *cell, *octaves, *mask_black),
        }
    }
}

#[derive(Debug)]
pub enum EffectParserError {
    FormatError,
    UnknownEffect(String),
    BadArguments {
        name: String,
        args: String,
        expected: String,
    },
    ChainError {
        position: usize,
    },
}

impl std::fmt::Display for EffectParserError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FormatError => write!(f, "Bad string format! Should be [name]:[arg1],[arg2]..."),
            Self::UnknownEffect(name) => write!(f, "Effect {name} unknown!"),
            Self::BadArguments {
                name,
                args,
                expected,
            } => {
                write!(
                    f,
                    "Arguments to {name} bad, got: `{args}`, expects: {expected}"
                )
            }
            Self::ChainError { position } => {
                write!(f, "Empty effect at chain position {position}!")
            }
        }
    }
}

impl std::error::Error for EffectParserError {}

impl ImageArray {
    /// Applies effects to ImageArray from left to right
    pub fn apply_effects<I>(self, effects: I, seed: u64) -> Self
    where
        I: IntoIterator,
        I::Item: Borrow<Effect>,
    {
        effects
            .into_iter()
            .enumerate()
            .fold(self, |acc_img, (i, effect)| {
                effect.borrow().apply(acc_img, stream_seed(seed, i as u64))
            })
    }
}
