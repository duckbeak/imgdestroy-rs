//! String parsing for [`Effect`]: `name:arg1,arg2` where each argument is
//! either a positional value or a `key=value` pair

use std::str::FromStr;

use crate::{AberrationCoords, Effect, EffectParserError};

/// A parsed argument value; the variant mirrors the parameter's declared type.
#[derive(Clone, Copy, Debug, PartialEq)]
enum ArgValue {
    U8(u8),
    U32(u32),
    U64(u64),
    U64Opt(Option<u64>),
    I32(i32),
    F32(f32),
    F64(f64),
    Usize(usize),
    Bool(bool),
}

impl ArgValue {
    const fn kind(self) -> ValueKind {
        match self {
            Self::U8(_) => ValueKind::U8,
            Self::U32(_) => ValueKind::U32,
            Self::U64(_) => ValueKind::U64,
            Self::U64Opt(_) => ValueKind::U64Opt,
            Self::I32(_) => ValueKind::I32,
            Self::F32(_) => ValueKind::F32,
            Self::F64(_) => ValueKind::F64,
            Self::Usize(_) => ValueKind::Usize,
            Self::Bool(_) => ValueKind::Bool,
        }
    }
}

/// The value type of a parameter: parses raw strings and names itself in
/// usage messages.
#[allow(dead_code)] // not all of them used currently
#[derive(Clone, Copy)]
enum ValueKind {
    U8,
    U32,
    U64,
    U64Opt,
    I32,
    F32,
    F64,
    Usize,
    Bool,
}

impl ValueKind {
    fn parse(self, raw: &str) -> Option<ArgValue> {
        match self {
            Self::U8 => raw.parse().ok().map(ArgValue::U8),
            Self::U32 => raw.parse().ok().map(ArgValue::U32),
            Self::U64 => raw.parse().ok().map(ArgValue::U64),
            Self::U64Opt => raw.parse().ok().map(|v| ArgValue::U64Opt(Some(v))),
            Self::I32 => raw.parse().ok().map(ArgValue::I32),
            Self::F32 => raw.parse().ok().map(ArgValue::F32),
            Self::F64 => raw.parse().ok().map(ArgValue::F64),
            Self::Usize => raw.parse().ok().map(ArgValue::Usize),
            Self::Bool => raw.parse().ok().map(ArgValue::Bool),
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::U64Opt => "u64",
            Self::I32 => "i32",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Usize => "usize",
            Self::Bool => "bool",
        }
    }
}

/// One parameter of an effect: its string key, value type, and default
/// value if optional.
struct ParamSpec {
    key: &'static str,
    kind: ValueKind,
    default: Option<ArgValue>,
}

impl ParamSpec {
    const fn required(key: &'static str, kind: ValueKind) -> Self {
        Self {
            key,
            kind,
            default: None,
        }
    }

    const fn optional(key: &'static str, default: ArgValue) -> Self {
        Self {
            key,
            kind: default.kind(),
            default: Some(default),
        }
    }

    const fn u8(key: &'static str) -> Self {
        Self {
            key,
            kind: ValueKind::U8,
            default: None,
        }
    }

    const fn u32(key: &'static str) -> Self {
        Self {
            key,
            kind: ValueKind::U32,
            default: None,
        }
    }

    const fn u8_opt(key: &'static str, default: u8) -> Self {
        Self {
            key,
            kind: ValueKind::U8,
            default: Some(ArgValue::U8(default)),
        }
    }

    const fn u32_opt(key: &'static str, default: u32) -> Self {
        Self {
            key,
            kind: ValueKind::U32,
            default: Some(ArgValue::U32(default)),
        }
    }

    const fn usize_opt(key: &'static str, default: usize) -> Self {
        Self {
            key,
            kind: ValueKind::Usize,
            default: Some(ArgValue::Usize(default)),
        }
    }
}

/// Parser spec for an effect
struct EffectSpec {
    name: &'static str,
    params: &'static [ParamSpec],
    build: fn(&[ArgValue]) -> Effect,
}

impl EffectSpec {
    fn required_count(&self) -> usize {
        self.params
            .iter()
            .take_while(|param| param.default.is_none())
            .count()
    }

    fn usage_str(&self) -> String {
        let render = |params: &[ParamSpec]| {
            params
                .iter()
                .map(|param| format!("{}=<{}>", param.key, param.kind.name()))
                .collect::<Vec<_>>()
                .join(",")
        };
        let (required, optional) = self.params.split_at(self.required_count());
        let required_part = render(required);
        let optional_part = render(optional);
        match (required_part.is_empty(), optional_part.is_empty()) {
            (true, true) => "no args".to_string(),
            (true, false) => format!("[{optional_part}]"),
            (false, true) => required_part,
            (false, false) => format!("{required_part},[{optional_part}]"),
        }
    }
}

const EFFECT_SPECS: &[EffectSpec] = &[
    EffectSpec {
        name: "reduce_color",
        params: &[ParamSpec::u8("factor")],
        build: |values| {
            let &[ArgValue::U8(factor)] = values else {
                unreachable!()
            };
            Effect::ReduceColor(factor)
        },
    },
    EffectSpec {
        name: "sharpen",
        params: &[],
        build: |_| Effect::Sharpen,
    },
    EffectSpec {
        name: "compress",
        params: &[ParamSpec::u8_opt("quality", 50)],
        build: |values| {
            let &[ArgValue::U8(quality)] = values else {
                unreachable!()
            };
            Effect::Compress(quality)
        },
    },
    EffectSpec {
        name: "repeat_compress",
        params: &[ParamSpec::u8("passes")],
        build: |values| {
            let &[ArgValue::U8(passes)] = values else {
                unreachable!()
            };
            Effect::RepeatCompress(passes)
        },
    },
    EffectSpec {
        name: "blowout",
        params: &[ParamSpec::u8("luma"), ParamSpec::u8("chroma")],
        build: |values| {
            let &[ArgValue::U8(luma), ArgValue::U8(chroma)] = values else {
                unreachable!()
            };
            Effect::Blowout { luma, chroma }
        },
    },
    EffectSpec {
        name: "chroma_aberrate",
        params: &[
            ParamSpec::u32_opt("compress_x", 0),
            ParamSpec::u32_opt("compress_y", 0),
            ParamSpec::usize_opt("compress_channel", 0),
            ParamSpec::u32_opt("expand_x", 0),
            ParamSpec::u32_opt("expand_y", 0),
            ParamSpec::usize_opt("expand_channel", 0),
        ],
        build: |values| {
            let &[
                ArgValue::U32(compress_x),
                ArgValue::U32(compress_y),
                ArgValue::Usize(compress_channel),
                ArgValue::U32(expand_x),
                ArgValue::U32(expand_y),
                ArgValue::Usize(expand_channel),
            ] = values
            else {
                unreachable!()
            };
            Effect::ChromaAberrate(AberrationCoords::new(
                compress_x,
                compress_y,
                compress_channel,
                expand_x,
                expand_y,
                expand_channel,
            ))
        },
    },
    EffectSpec {
        name: "pixellate",
        params: &[ParamSpec::u32("y"), ParamSpec::u32("x")],
        build: |values| {
            let &[ArgValue::U32(y), ArgValue::U32(x)] = values else {
                unreachable!()
            };
            Effect::Pixellate(y, x)
        },
    },
    EffectSpec {
        name: "moire",
        params: &[ParamSpec::u32("y"), ParamSpec::u32("x")],
        build: |values| {
            let &[ArgValue::U32(y), ArgValue::U32(x)] = values else {
                unreachable!()
            };
            Effect::Moire(y, x)
        },
    },
    EffectSpec {
        name: "noise",
        params: &[
            ParamSpec::u8("strength"),
            ParamSpec::optional("mono", ArgValue::Bool(false)),
            ParamSpec::u32_opt("block", 1),
            ParamSpec {
                key: "seed",
                kind: ValueKind::U64Opt,
                default: Some(ArgValue::U64Opt(None)),
            },
        ],
        build: |values| {
            let &[
                ArgValue::U8(strength),
                ArgValue::Bool(is_mono),
                ArgValue::U32(block),
                ArgValue::U64Opt(seed),
            ] = values
            else {
                unreachable!()
            };
            Effect::Noise {
                strength,
                seed,
                is_mono,
                block,
            }
        },
    },
    EffectSpec {
        name: "scanline_noise",
        params: &[
            ParamSpec::u8("strength"),
            ParamSpec::optional("color_only", ArgValue::Bool(false)),
            ParamSpec::u32_opt("linesize", 1),
            ParamSpec {
                key: "seed",
                kind: ValueKind::U64Opt,
                default: Some(ArgValue::U64Opt(None)),
            },
        ],
        build: |values| {
            let &[
                ArgValue::U8(strength),
                ArgValue::Bool(color_only),
                ArgValue::U32(linesize),
                ArgValue::U64Opt(seed),
            ] = values
            else {
                unreachable!()
            };
            Effect::ScanlineNoise {
                strength,
                seed,
                color_only,
                linesize,
            }
        },
    },
    EffectSpec {
        name: "pixelmask",
        params: &[
            ParamSpec::required("p", ValueKind::F32),
            ParamSpec::optional("black", ArgValue::Bool(false)),
            ParamSpec {
                key: "seed",
                kind: ValueKind::U64Opt,
                default: Some(ArgValue::U64Opt(None)),
            },
        ],
        build: |values| {
            let &[
                ArgValue::F32(p),
                ArgValue::Bool(mask_black),
                ArgValue::U64Opt(seed),
            ] = values
            else {
                unreachable!()
            };
            Effect::PixelMask {
                probability: p,
                seed,
                mask_black,
            }
        },
    },
    EffectSpec {
        name: "smoothmask",
        params: &[
            ParamSpec::required("level", ValueKind::F32),
            ParamSpec::u32_opt("cell", 8),
            ParamSpec::u8_opt("octaves", 1),
            ParamSpec::optional("black", ArgValue::Bool(false)),
            ParamSpec {
                key: "seed",
                kind: ValueKind::U64Opt,
                default: Some(ArgValue::U64Opt(None)),
            },
        ],
        build: |values| {
            let &[
                ArgValue::F32(level),
                ArgValue::U32(cell),
                ArgValue::U8(octaves),
                ArgValue::Bool(mask_black),
                ArgValue::U64Opt(seed),
            ] = values
            else {
                unreachable!()
            };
            Effect::SmoothMask {
                level,
                seed,
                cell,
                octaves,
                mask_black,
            }
        },
    },
];

/// Parsed argument token: bare positional raw string or a `key=value` pair
enum EffectArg<'a> {
    Positional(&'a str),
    Keyed(&'a str, &'a str),
}

fn parse_tokens(args: &str) -> Option<Vec<EffectArg<'_>>> {
    if args.trim().is_empty() {
        return Some(Vec::new());
    }
    args.split(',')
        .map(|token| {
            let token = token.trim();
            if token.is_empty() {
                return None;
            }
            match token.split_once('=') {
                Some((key, value)) => Some(EffectArg::Keyed(key.trim(), value.trim())),
                None => Some(EffectArg::Positional(token)),
            }
        })
        .collect()
}

fn resolve_args<'a>(tokens: &[EffectArg<'a>], spec: &EffectSpec) -> Option<Vec<Option<&'a str>>> {
    let has_positional = tokens
        .iter()
        .any(|token| matches!(token, EffectArg::Positional(_)));
    let has_keyed = tokens
        .iter()
        .any(|token| matches!(token, EffectArg::Keyed(..)));
    match (has_positional, has_keyed) {
        (true, true) => None,
        (false, true) => {
            let mut raws: Vec<Option<&'a str>> = vec![None; spec.params.len()];
            let mut seen = vec![false; spec.params.len()];
            for token in tokens {
                let EffectArg::Keyed(key, raw) = token else {
                    return None;
                };
                let idx = spec.params.iter().position(|param| param.key == *key)?;
                if seen[idx] {
                    return None;
                }
                seen[idx] = true;
                raws[idx] = Some(*raw);
            }
            if spec
                .params
                .iter()
                .zip(&seen)
                .any(|(param, &is_set)| param.default.is_none() && !is_set)
            {
                return None;
            }
            Some(raws)
        }
        _ => {
            let required = spec.required_count();
            if tokens.len() < required || tokens.len() > spec.params.len() {
                return None;
            }
            let mut raws: Vec<Option<&'a str>> = vec![None; spec.params.len()];
            for (idx, token) in tokens.iter().enumerate() {
                let EffectArg::Positional(raw) = token else {
                    return None;
                };
                raws[idx] = Some(*raw);
            }
            Some(raws)
        }
    }
}

/// Converts raw slots into parameter type
fn parse_values(raws: &[Option<&str>], spec: &EffectSpec) -> Option<Vec<ArgValue>> {
    spec.params
        .iter()
        .zip(raws)
        .map(|(param, raw)| match raw {
            Some(raw) => param.kind.parse(raw),
            None => param.default,
        })
        .collect()
}

impl FromStr for Effect {
    type Err = EffectParserError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim();
        let (name, args) = match s.split_once(':') {
            Some((name, args)) => (name.trim(), args),
            None => (s, ""),
        };
        if name.is_empty() {
            return Err(EffectParserError::FormatError);
        }
        let spec = EFFECT_SPECS
            .iter()
            .find(|spec| spec.name == name)
            .ok_or_else(|| EffectParserError::UnknownEffect(name.to_string()))?;

        parse_tokens(args)
            .and_then(|tokens| resolve_args(&tokens, spec))
            .and_then(|raws| parse_values(&raws, spec))
            .map(|values| (spec.build)(&values))
            .ok_or_else(|| EffectParserError::BadArguments {
                name: name.to_string(),
                args: args.to_string(),
                expected: spec.usage_str(),
            })
    }
}

/// Parses an effect chain like `"sharpen;compress:50"` into effects, left to right.
///
/// Segments are split on `;` and parsed individually.
/// Empty and whitespace-only segments are rejected.
pub fn parse_chain(chain: &str) -> Result<Vec<Effect>, EffectParserError> {
    chain
        .split(';')
        .enumerate()
        .map(|(idx, seg)| {
            if seg.trim().is_empty() {
                Err(EffectParserError::ChainError { position: idx })
            } else {
                Effect::from_str(seg)
            }
        })
        .collect()
}

/// Generate list of currently available effects.
/// Lists names and parameter specifications.
pub fn gen_effectlist() -> String {
    EFFECT_SPECS
        .iter()
        .map(|spec| format!("{}: {}", spec.name, spec.usage_str()))
        .reduce(|acc, s| acc + ", " + &s)
        .unwrap_or("no effects defined".to_string())
}
