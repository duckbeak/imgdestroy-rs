use std::{path::PathBuf, process::exit};

use clap::Parser;
use log::info;

use imgdestroy_rs::{Effect, ImageArray, gen_effectlist, parse_chain};

fn effect_help() -> String {
    format!(
        "Effects: {} \nArguments are positional or key=value; repeat -e or use ';' in one value.",
        gen_effectlist()
    )
}

#[derive(Parser)]
#[command(
    version,
    about,
    long_about = None,
    after_help = format!("{}\n\nLog verbosity: -v debug, -vv trace; RUST_LOG overrides (e.g. RUST_LOG=warn to quiet).", effect_help())
)]
struct Args {
    #[arg(value_name = "FILE")]
    in_path: PathBuf,
    #[arg(short, long, value_name = "PATH", default_value_t = String::from("./out.png"))]
    out_path: String,

    #[arg(short, long, help = "effect (chain) to apply")]
    effect: Vec<String>,

    #[arg(short, long, help = "repeat chain n times (omit = 1)", value_parser = clap::value_parser!(u8).range(2..))]
    loops: Option<u8>,

    #[arg(long, help = "RNG seed", default_value_t = 0)]
    seed: u64,

    #[arg(short, long, action = clap::ArgAction::Count)]
    verbosity: u8,
}

fn default_chain() -> Vec<Effect> {
    vec![
        Effect::ReduceColor(3),
        Effect::Sharpen,
        Effect::RepeatCompress(2),
        Effect::Blowout { luma: 1, chroma: 2 },
        Effect::Sharpen,
    ]
}

fn main() {
    let args = Args::parse();

    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(
        match args.verbosity {
            0 => "info",
            1 => "debug",
            _ => "trace",
        },
    ))
    .init();

    let effects: Vec<_> = match args.effect.len() {
        0 => {
            let chain = default_chain();
            info!("Using default chain: {chain:?}");
            chain
        }
        _ => args
            .effect
            .iter()
            .flat_map(|s| {
                parse_chain(s).unwrap_or_else(|e| {
                    eprintln!("Failed to parse effect string {s}: {e}");
                    exit(1)
                })
            })
            .collect(),
    };

    let img: ImageArray = image::open(&args.in_path)
        .unwrap_or_else(|e| {
            eprintln!("Failed to open image {}: {e}", args.in_path.display());
            exit(2)
        })
        .into();

    image::RgbImage::from(
        img.apply_effects(
            effects
                .iter()
                .cycle()
                .take(effects.len() * args.loops.unwrap_or(1) as usize),
            args.seed,
        ),
    )
    .save(args.out_path)
    .unwrap_or_else(|e| {
        eprintln!("Failed to save image: {e}");
        exit(3)
    })
}
