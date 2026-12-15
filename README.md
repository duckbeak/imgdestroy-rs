# imgdestroy-rs

imgdestroy-rs is a Rust command-line tool and library that degrades images
through repeat compression, sharpening and crushing. Both a library (`imgdestroy-rs`) and a
CLI binary (`imgdestroy-cli`) are provided.

## Installation

Build from source with Cargo:

```sh
cargo install --path .
```

This installs the `imgdestroy-cli` binary into `~/.cargo/bin`. For development
or library use, clone the repository and run `cargo build`.

## Usage

```sh
imgdestroy-cli [OPTIONS] <FILE>
```

`<FILE>` is the input image in any format the `image` crate supports (PNG,
JPEG, WebP, TIFF).

Options:

| Option | Description | Default |
| --- | --- | --- |
| `-o, --out-path <PATH>` | Where the result is written | `./out.png` |
| `-e, --effect <EFFECT>` | Effect chain to apply, e.g. `"sharpen;compress:50"`; repeat for several chains | built-in deep-fry chain |
| `-v, --verbosity` | Log verbosity: `-v` debug, `-vv` trace (`RUST_LOG` overrides) | info |

The output format follows the extension of `--out-path`; the default
`./out.png` writes PNG.

### Effect chains

Effects are written as `name` or `name:args` and chained with `;`:

```sh
imgdestroy-cli photo.jpg -e "sharpen;compress:50"
```

Arguments are comma-separated after `:`, either positional in the order
listed below or as `key=value` pairs in any order - don't mix both styles.
Trailing optional arguments keep their defaults.
Chains must not contain empty segments.
`imgdestroy-cli --help` prints the same effect list.

| Effect | Arguments | Description |
| --- | --- | --- |
| `reduce_color` | `factor=<u8>` | Posterize: round each channel to a multiple of `2^factor` (clamped to 0-8) |
| `sharpen` | no args | Unsharp masking |
| `compress` | `[quality=<u8>]` | One JPEG-like compression pass (default 50, clamped to 1-100) |
| `repeat_compress` | `passes=<u8>` | Compress `passes` times, quality ramping from 50 down to 1 (capped at 50 passes) |
| `blowout` | `luma=<u8>,chroma=<u8>` | Amplify luma contrast and chroma saturation; 0 leaves that component unchanged |
| `pixellate` | `y=<u32>,x=<u32>` | Pixelate `y`×`x` blocks; factors are clamped to the image dimensions |
| `moire` | `y=<u32>,x=<u32>` | Like `pixellate` but keeps each block's top-left sample instead of averaging the block, so details aliases |
| `chroma_aberrate` | `[compress_x=<u32>,compress_y=<u32>,compress_channel=<usize>, expand_x=<u32>,expand_y=<u32>,expand_channel=<usize>]` (all default 0) | Simulate lens chromatic aberration: shrink one channel toward the center (`compress_*`) and enlarge another (`expand_*`); channels are 0 red, 1 green, 2 blue |
| `noise` | `strength=<u8>,[mono=<bool>,block=<u32>,seed=<u64>]` | Add noise to the image, with a fairly arbitrary strength value. Mono = grey grain, not mono = colourful static, each of size `block` |
| `pixelmask` | `p=<f32>,[black=<bool>,seed=<u64>]` | With probability p, turn random pixels white or black |
| `smoothmask` | `level=<f32>,[cell=<u32>,octaves=<u8>,black=<bool>,seed=<u64>]` | Like `pixelmask`, but with smooth blobby regions. `cell` determines region size, `octaves` fractional border detail. `level` is not quite a probability, but should be in [0,1] |

Blowout amounts work like strengths: 0 leaves the image alone, larger
values push the image harder toward blown highlights and saturated colors.

Without `-e`, the built-in chain
`reduce_color:3;sharpen;repeat_compress:2;blowout:1,2;sharpen` is applied.

### Examples

Standard deep-fry, using the default chain:

```sh
imgdestroy-cli photo.jpg
```

Only compress, no sharpening or other effects:

```sh
imgdestroy-cli photo.jpg -e "compress"
```

Severe degradation:

```sh
imgdestroy-cli photo.jpg -o destroyed.png -e "reduce_color:3;sharpen;repeat_compress:5;blowout:2,2"
```

Chromatic aberration with the default compression quality, positionally
(`8,8` fills `compress_x` and `compress_y`), then a separate chain with
key=value arguments:

```sh
imgdestroy-cli photo.jpg -e "chroma_aberrate:8,8"
imgdestroy-cli photo.jpg -e "chroma_aberrate:compress_x=8,compress_y=8"
```

## Adding an effect

The effect DSL is table-driven: one `EffectSpec` row drives parsing,
validation, usage messages and `--help`, so the CLI itself never needs
manual alteration. 
A new effect means an image operation, an enum variant and a spec row, 
preferrably also tests and a README row:

1. **Image operation** (`src/image_array.rs`): implement the transform as
   a `pub fn` on `ImageArray` that consumes `self` and returns `Self`,
   preferrably with a doc comment describing what it does.
2. **Effect variant** (`src/effects.rs`): add a variant to the `Effect`
   enum and a match arm in `Effect::apply` that calls the new method;
   logging is handled once at the top of `apply`.
3. **Parser spec** (`src/effect_parser.rs`): add an `EffectSpec` to
   `EFFECT_SPECS`:
   - `name` is the name used in chains, e.g. `my_effect`.
   - `params` lists arguments in the order positional arguments must
     appear; use the generic `ParamSpec::required(key, kind)`/`optional(key, kind, default)`
     constructors or add specialised ones.
   - `build` destructures the `&[ArgValue]` slice in parameter order into
     the variant. The parser guarantees arity and types beforehand, so the
     `let &[ArgValue::U8(x)] = values else { unreachable!() }` pattern is
     safe.
4. **Tests** (`tests/effect_parser.rs`): cover parsing (positional and/or
   `key=value`), defaults for omitted optional arguments, and the error
   cases the new effect can produce - the existing tests show the pattern.
5. **README**: add a row to the effect table under
   [Effect chains](#effect-chains).

`--help` (via `gen_effectlist()`) and the expectation text in
`BadArguments` errors are rendered from `EFFECT_SPECS` and stay in sync
automatically.
If an argument needs a type beyond the supported
`u8`/`u32`/`i32`/`usize`/`bool`, extend `ValueKind` and `ArgValue` in
`src/effect_parser.rs` first.
