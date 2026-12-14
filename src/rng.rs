//! RNG primitives: PCG32-XSH-RR, SplitMix64

#[allow(unused)]
const PCG32_MULT: u64 = 6364136223846793005;
const MIX_CONSTANTS: (u64, u64, u64) = (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB);
const HASH_CONSTANTS: (u64, u64) = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F);

#[allow(unused)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pcg32 {
    state: u64,
    increment: u64,
}

#[allow(unused)]
impl Pcg32 {
    pub fn new(seed: u64, stream: u64) -> Self {
        let mut rng = Pcg32 {
            state: 0,
            increment: (stream << 1) | 1,
        };

        rng.next_u32();
        rng.state = rng.state.wrapping_add(seed);
        rng.next_u32();

        rng
    }

    pub fn next_u32(&mut self) -> u32 {
        let oldstate = self.state;
        self.state = oldstate
            .wrapping_mul(PCG32_MULT)
            .wrapping_add(self.increment);

        let xorshifted: u32 = (((oldstate >> 18) ^ oldstate) >> 27) as u32;
        let rot: u32 = (oldstate >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * 2f32.powi(-24)
    }

    pub fn next_bool(&mut self, p: f32) -> bool {
        self.next_f32() < p
    }

    pub fn next_range(&mut self, bound: u32) -> u32 {
        let threshold = bound.wrapping_neg() % bound;
        let mut rand = self.next_u32();
        while rand < threshold {
            rand = self.next_u32();
        }
        rand % bound
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.next_range((i + 1) as u32) as usize;
            items.swap(i, j);
        }
    }
}

pub fn mix64(state: u64) -> u64 {
    let mut result = state.wrapping_add(MIX_CONSTANTS.0);
    result = (result ^ (result >> 30)).wrapping_mul(MIX_CONSTANTS.1);
    result = (result ^ (result >> 27)).wrapping_mul(MIX_CONSTANTS.2);
    result ^ (result >> 31)
}

pub fn hash_xy(seed: u64, x: u32, y: u32, channel: u32, salt: u64) -> u64 {
    let k = seed
        ^ (x as u64).wrapping_mul(HASH_CONSTANTS.0)
        ^ (y as u64).wrapping_mul(HASH_CONSTANTS.1)
        ^ ((channel as u64) << 32)
        ^ salt;
    mix64(k)
}

pub fn stream_seed(master: u64, index: u64) -> u64 {
    mix64(mix64(master) ^ index)
}

#[test]
fn matches_c_reference_output() {
    let mut rng = Pcg32::new(42, 54);
    for expected in [
        0xa15c02b7, 0x7b47f409, 0xba1d3330, 0x83d2f293, 0xbfa4784b, 0xcbed606e, 0xbfc6a3ad,
        0x812fff6d, 0xe61f305a, 0xf9384b90, 0x32db86fe, 0x1dc035f9, 0xed786826, 0x3822441d,
        0x2ba113d7, 0x1c5b818b,
    ] {
        assert_eq!(rng.next_u32(), expected);
    }
}

#[test]
fn bounded_matches_c_reference_dice() {
    let mut rng = Pcg32::new(42, 54);
    for _ in 0..6 {
        rng.next_u32();
    } // consume the 32bit section
    for _ in 0..65 {
        rng.next_range(2); // the demo's coin section runs before the dice
    }
    let dice: [u32; 33] = [
        3, 4, 1, 1, 2, 2, 3, 2, 4, 3, 2, 4, 3, 3, 5, 2, 3, 1, 3, 1, 5, 1, 4, 1, 5, 6, 4, 6, 6, 2,
        6, 3, 3,
    ];
    for expected in dice {
        assert_eq!(rng.next_range(6), expected - 1);
    }
}

#[test]
fn shuffle_matches_c_reference_cards() {
    let mut rng = Pcg32::new(42, 54);
    for _ in 0..6 {
        rng.next_u32();
    }
    for _ in 0..65 {
        rng.next_range(2);
    }
    for _ in 0..33 {
        rng.next_range(6);
    }

    let mut cards: Vec<u8> = (0..52).collect();
    rng.shuffle(&mut cards);

    assert_eq!(
        cards,
        vec![
            46, 51, 22, 11, 10, 13, 8, 38, 49, 17, 40, 50, 42, 3, 15, 12, 2, 36, 1, 41, 27, 47, 7,
            24, 48, 6, 21, 0, 14, 44, 32, 23, 19, 5, 33, 39, 30, 35, 9, 29, 43, 18, 4, 20, 26, 31,
            34, 16, 28, 45, 25, 37,
        ]
    );
}

#[test]
fn mix64_matches_splitmix_reference() {
    for (input, expected) in [
        (0u64, 0xe220a8397b1dcdaf),
        (1, 0x910a2dec89025cc1),
        (2, 0x975835de1c9756ce),
        (42, 0xbdd732262feb6e95),
        (54, 0xbc46b610e9d3f375),
        (0xDEADBEEFCAFEBABE, 0x0d7d93560d1929d2),
    ] {
        assert_eq!(mix64(input), expected);
    }
}
