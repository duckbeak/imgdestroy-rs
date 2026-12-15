use std::str::FromStr;

use imgdestroy_rs::{AberrationCoords, Effect, EffectParserError, parse_chain};

fn parse(input: &str) -> Effect {
    Effect::from_str(input).unwrap_or_else(|err| panic!("{input:?} should parse, got {err}"))
}

#[test]
fn parses_positional_arguments() {
    assert_eq!(parse("reduce_color:4"), Effect::ReduceColor(4));
    assert_eq!(parse("repeat_compress:3"), Effect::RepeatCompress(3));
    assert_eq!(
        parse("blowout:10,20"),
        Effect::Blowout {
            luma: 10,
            chroma: 20
        }
    );
    assert_eq!(
        parse("chroma_aberrate:2,3,1,4,5,2"),
        Effect::ChromaAberrate(AberrationCoords::new(2, 3, 1, 4, 5, 2))
    );
}

#[test]
fn parses_key_value_arguments() {
    assert_eq!(parse("reduce_color:factor=4"), Effect::ReduceColor(4));
    assert_eq!(parse("compress:quality=75"), Effect::Compress(75));
    assert_eq!(parse("repeat_compress:passes=3"), Effect::RepeatCompress(3));
    assert_eq!(
        parse("blowout:luma=10,chroma=20"),
        Effect::Blowout {
            luma: 10,
            chroma: 20
        }
    );
    assert_eq!(
        parse("chroma_aberrate:compress_x=2,expand_y=5,expand_channel=2"),
        Effect::ChromaAberrate(AberrationCoords::new(2, 0, 0, 0, 5, 2))
    );
}

#[test]
fn parses_effects_without_arguments() {
    assert_eq!(parse("sharpen"), Effect::Sharpen);
    assert_eq!(parse("sharpen:"), Effect::Sharpen);
}

#[test]
fn applies_defaults_for_omitted_optional_arguments() {
    assert_eq!(parse("compress"), Effect::Compress(50));
    assert_eq!(parse("compress:"), Effect::Compress(50));
    assert_eq!(
        parse("chroma_aberrate"),
        Effect::ChromaAberrate(AberrationCoords::new(0, 0, 0, 0, 0, 0))
    );
    assert_eq!(
        parse("chroma_aberrate:1,2"),
        Effect::ChromaAberrate(AberrationCoords::new(1, 2, 0, 0, 0, 0))
    );
}

#[test]
fn tolerates_surrounding_whitespace() {
    assert_eq!(parse(" compress : 50 "), Effect::Compress(50));
    assert_eq!(parse("reduce_color: 4 "), Effect::ReduceColor(4));
    assert_eq!(
        parse(" blowout : luma = 1 , chroma = 2 "),
        Effect::Blowout { luma: 1, chroma: 2 }
    );
}

#[test]
fn rejects_empty_or_nameless_input() {
    for input in ["", "   ", ":50"] {
        assert!(
            matches!(
                Effect::from_str(input).unwrap_err(),
                EffectParserError::FormatError
            ),
            "{input:?} should be a FormatError"
        );
    }
}

#[test]
fn reports_unknown_effects() {
    match Effect::from_str("frobnicate:1").unwrap_err() {
        EffectParserError::UnknownEffect(name) => assert_eq!(name, "frobnicate"),
        other => panic!("expected UnknownEffect, got {other:?}"),
    }
}

#[test]
fn rejects_invalid_values() {
    for input in [
        "compress:256",
        "compress:abc",
        "reduce_color:factor",
        "compress:quality=",
    ] {
        assert!(
            matches!(
                Effect::from_str(input).unwrap_err(),
                EffectParserError::BadArguments { .. }
            ),
            "{input:?} should be a BadArguments error"
        );
    }
}

#[test]
fn rejects_wrong_arity() {
    for input in [
        "reduce_color:",
        "reduce_color:4,5",
        "blowout:10",
        "blowout:10,20,30",
        "sharpen:1",
        "compress:50,60",
    ] {
        assert!(
            matches!(
                Effect::from_str(input).unwrap_err(),
                EffectParserError::BadArguments { .. }
            ),
            "{input:?} should be a BadArguments error"
        );
    }
}

#[test]
fn rejects_bad_keys() {
    for input in [
        "blowout:luma=1",
        "blowout:chroma=1",
        "blowout:hue=1,chroma=2",
        "blowout:luma=1,luma=2,chroma=3",
        "compress:quality=50,quality=60",
    ] {
        assert!(
            matches!(
                Effect::from_str(input).unwrap_err(),
                EffectParserError::BadArguments { .. }
            ),
            "{input:?} should be a BadArguments error"
        );
    }
}

#[test]
fn rejects_mixed_argument_styles_and_empty_tokens() {
    for input in [
        "blowout:luma=1,2",
        "compress:50,",
        "compress:,50",
        "compress:,,",
    ] {
        assert!(
            matches!(
                Effect::from_str(input).unwrap_err(),
                EffectParserError::BadArguments { .. }
            ),
            "{input:?} should be a BadArguments error"
        );
    }
}

#[test]
fn bad_arguments_error_reports_input_and_expectation() {
    match Effect::from_str("compress:999").unwrap_err() {
        EffectParserError::BadArguments {
            name,
            args,
            expected,
        } => {
            assert_eq!(name, "compress");
            assert_eq!(args, "999");
            assert_eq!(expected, "[quality=<u8>]");
        }
        other => panic!("expected BadArguments, got {other:?}"),
    }
}

#[test]
fn error_messages_mention_names_and_expectations() {
    assert!(
        Effect::from_str("frobnicate:1")
            .unwrap_err()
            .to_string()
            .contains("frobnicate")
    );
    let missing_chroma = Effect::from_str("blowout:luma=1").unwrap_err().to_string();
    assert!(
        missing_chroma.contains("blowout")
            && missing_chroma.contains("luma=1")
            && missing_chroma.contains("chroma=<u8>")
    );
}

#[test]
fn parses_wider_integer_types() {
    assert_eq!(
        parse("chroma_aberrate:compress_x=300"),
        Effect::ChromaAberrate(AberrationCoords::new(300, 0, 0, 0, 0, 0))
    );
}

#[test]
fn rejects_values_overflowing_their_type() {
    for input in [
        "chroma_aberrate:compress_x=4294967296",
        "chroma_aberrate:compress_channel=99999999999999999999",
    ] {
        assert!(
            matches!(
                Effect::from_str(input).unwrap_err(),
                EffectParserError::BadArguments { .. }
            ),
            "{input:?} should be a BadArguments error"
        );
    }
}

#[test]
fn parse_chain_splits_on_semicolons() {
    assert_eq!(
        parse_chain("sharpen;compress:75").unwrap(),
        vec![Effect::Sharpen, Effect::Compress(75)]
    );
    assert_eq!(parse_chain("sharpen").unwrap(), vec![Effect::Sharpen]);
}

#[test]
fn parse_chain_tolerates_whitespace_around_segments() {
    assert_eq!(
        parse_chain(" sharpen ; compress : 50 ").unwrap(),
        vec![Effect::Sharpen, Effect::Compress(50)]
    );
}

#[test]
fn parse_chain_rejects_empty_segments_with_position() {
    for (input, position) in [
        ("", 0),
        (";sharpen", 0),
        ("sharpen;;compress", 1),
        ("sharpen;", 1),
        ("sharpen; ;compress", 1),
    ] {
        match parse_chain(input) {
            Err(EffectParserError::ChainError { position: reported }) => {
                assert_eq!(reported, position, "{input:?}: wrong position")
            }
            other => panic!("{input:?}: expected ChainError at {position}, got {other:?}"),
        }
    }
}

#[test]
fn parse_chain_propagates_per_effect_errors_unchanged() {
    match parse_chain("sharpen;frobnicate") {
        Err(EffectParserError::UnknownEffect(name)) => assert_eq!(name, "frobnicate"),
        other => panic!("expected UnknownEffect, got {other:?}"),
    }
    match parse_chain("sharpen;compress:256") {
        Err(EffectParserError::BadArguments { name, .. }) => assert_eq!(name, "compress"),
        other => panic!("expected BadArguments, got {other:?}"),
    }
}

#[test]
fn parses_pixellate_and_moire() {
    assert_eq!(parse("pixellate:2,3"), Effect::Pixellate(2, 3));
    assert_eq!(parse("moire:4,5"), Effect::Moire(4, 5));
    assert_eq!(parse("pixellate:y=2,x=3"), Effect::Pixellate(2, 3));
    assert_eq!(parse("moire:x=5,y=4"), Effect::Moire(4, 5));
}

#[test]
fn rejects_incomplete_pixellate_and_moire_args() {
    for input in [
        "pixellate",
        "pixellate:2",
        "pixellate:2,3,4",
        "moire",
        "moire:1",
    ] {
        assert!(
            matches!(
                Effect::from_str(input).unwrap_err(),
                EffectParserError::BadArguments { .. }
            ),
            "{input} should be rejected"
        );
    }
}

#[test]
fn parses_smoothmask_positional_and_keyed() {
    assert_eq!(
        parse("smoothmask:0.5"),
        Effect::SmoothMask {
            level: 0.5,
            seed: None,
            cell: 8,
            octaves: 1,
            mask_black: false
        }
    );
    // pins the positional order: level, cell, octaves, black, seed
    assert_eq!(
        parse("smoothmask:0.5,4,2,true,5"),
        Effect::SmoothMask {
            level: 0.5,
            seed: Some(5),
            cell: 4,
            octaves: 2,
            mask_black: true
        }
    );
    assert_eq!(
        parse("smoothmask:level=0.5,cell=2,octaves=3,black=true,seed=7"),
        Effect::SmoothMask {
            level: 0.5,
            seed: Some(7),
            cell: 2,
            octaves: 3,
            mask_black: true
        }
    );
}

#[test]
fn rejects_incomplete_or_invalid_smoothmask_args() {
    for input in [
        "smoothmask:",
        "smoothmask:cell=8",
        "smoothmask:abc",
        "smoothmask:0.5,wrong=8",
    ] {
        assert!(
            matches!(
                Effect::from_str(input).unwrap_err(),
                EffectParserError::BadArguments { .. }
            ),
            "{input:?} should be a BadArguments error"
        );
    }
}
