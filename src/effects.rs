use log::info;

use crate::image_array::{AberrationCoords, ImageArray};

/// Effects that can be applied to an image
#[non_exhaustive]
#[derive(Debug, PartialEq)]
pub enum Effect {
    ReduceColor(u8),
    Sharpen,
    Compress(u8),
    RepeatCompress(u8),
    Blowout { luma: u8, chroma: u8 },
    ChromaAberrate(AberrationCoords),
}

impl Effect {
    pub fn apply(self, img: ImageArray) -> ImageArray {
        info!("Applying effect: {self:?}");
        match self {
            Effect::ReduceColor(factor) => img.reduce_color(factor),
            Effect::Sharpen => img.sharpen(),
            Effect::Compress(quality) => img.compress(Some(quality)),
            Effect::RepeatCompress(passes) => img.repeat_compression(passes),
            Effect::Blowout { luma, chroma } => img.blowout(luma, chroma),
            Effect::ChromaAberrate(aberration_coords) => img.chroma_aberrate(aberration_coords),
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
    pub fn apply_effects(self, effects: impl IntoIterator<Item = Effect>) -> Self {
        effects
            .into_iter()
            .fold(self, |acc_img, effect| effect.apply(acc_img))
    }
}
