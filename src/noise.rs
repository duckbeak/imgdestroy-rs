//! Value-noise fields built on [`crate::rng::hash_xy`].
//!
//! Reserved hash salts: 0 = `add_noise` grain, 1 = `mask_pixels`,
//! 2..=9 = `smooth_noise_field` octaves.
//! New consumers start at 10.
//!
//! Field functions return values in [0, 1); the `gauss` functions return
//! signed N(0, 1) draws for additive grain.

use ndarray::Array2;

use crate::rng;

/// White noise field, normalised to [0, 1)
pub fn white_noise_field(
    seed: u64,
    (h, w): (usize, usize),
    salt: u64,
    channel: Option<u32>,
) -> Array2<f32> {
    Array2::from_shape_fn((h, w), |(iy, ix)| {
        (rng::hash_xy(
            seed,
            ix as u32,
            iy as u32,
            channel.unwrap_or_default(),
            salt,
        ) >> 40) as f32
            * 2f32.powi(-24)
    })
}

/// Quintic fade `6t⁵ − 15t⁴ + 10t³`
fn fade(t: f32) -> f32 {
    let t3 = t * t * t;
    t3 * (6.0 * t * t - 15.0 * t + 10.0)
}

/// Grid-cached multi-octave value noise, normalised to [0, 1).
///
/// Each octave halves its weight and doubles the lattice cell size
/// (saturating, so oversized `cell` values cannot overflow).
/// lattice corners are hashed once per octave.
pub fn smooth_noise_field(
    seed: u64,
    (h, w): (usize, usize),
    cell: u32,
    octaves: u8,
) -> Array2<f32> {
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

/// Approximate Gaussian through Irwin-Hall, splitting hash in 4 * 16 bits
#[allow(unused)]
pub fn gauss_at(x: u32, y: u32, c: u32, seed: u64, salt: u64) -> f32 {
    let hash = rng::hash_xy(seed, x, y, c, salt);
    let s = u32::from(hash as u16)
        + u32::from((hash >> 16) as u16)
        + u32::from((hash >> 32) as u16)
        + u32::from((hash >> 48) as u16);
    (s as f32 - 131_070.0) / 37_843.36 // center 4·32767.5; sigma 65536/√3
}

/// Approximate Gaussian field
#[allow(unused)]
pub fn gauss_field(
    seed: u64,
    (h, w): (usize, usize),
    salt: u64,
    channel: Option<u32>,
) -> Array2<f32> {
    Array2::from_shape_fn((h, w), |(iy, ix)| {
        gauss_at(
            ix as u32,
            iy as u32,
            channel.unwrap_or_default(),
            seed,
            salt,
        )
    })
}

// Per-scanline white noise
#[allow(unused)]
pub fn scanline_noise_field(
    seed: u64,
    (h, w): (usize, usize),
    salt: u64,
    channel: Option<u32>,
) -> Array2<f32> {
    let noise = gauss_field(seed, (h, 1), salt, channel);
    Array2::from_shape_fn((h, w), |(iy, _)| noise[[iy, 0]])
}
