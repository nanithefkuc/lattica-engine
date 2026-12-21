//! Measures decoding beyond the guaranteed packing radius of `BW_16` and
//! `Λ_24`.

use lattica_engine::{AmbientScratch, BarnesWall16, DecodeError, Leech24};

const SAMPLES: usize = 2_000;
const NODE_BUDGET: u64 = 1 << 24;
const RADII: [f64; 4] = [0.95, 1.05, 1.25, 1.50];

struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed | 1,
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        let bits = u32::try_from(self.next_u64() >> 32).unwrap();
        f64::from(bits) / (f64::from(u32::MAX) + 1.0)
    }

    /// Standard normal via polar Box–Muller.
    fn normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        loop {
            let u = 2.0 * self.unit() - 1.0;
            let v = 2.0 * self.unit() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                self.spare = Some(v * factor);
                return u * factor;
            }
        }
    }
}

fn direction<const N: usize>(rng: &mut Rng, radius: f64) -> [f64; N] {
    let mut point = [0.0; N];
    loop {
        let mut norm_sq = 0.0;
        for value in &mut point {
            let draw = rng.normal();
            *value = draw;
            norm_sq += draw * draw;
        }
        if norm_sq > 0.0 {
            let scale = radius / norm_sq.sqrt();
            for value in &mut point {
                *value *= scale;
            }
            return point;
        }
    }
}

fn measure<const N: usize>(
    name: &str,
    mut decode: impl FnMut(&[f64], &mut [i64]) -> Result<u64, DecodeError>,
) {
    let mut rng = Rng::new(0x4c41_5454_4943_4101 ^ u64::try_from(N).unwrap());
    for radius in RADII {
        let mut errors = 0usize;
        let mut exhausted = 0usize;
        let mut out = [0i64; N];
        for _ in 0..SAMPLES {
            let received = direction::<N>(&mut rng, radius);
            match decode(&received, &mut out) {
                Ok(_) => errors += usize::from(out.iter().any(|&value| value != 0)),
                Err(DecodeError::BudgetExhausted { .. }) => exhausted += 1,
                Err(error) => panic!("{name} failed at radius {radius}: {error}"),
            }
        }
        println!(
            "{name} radius={radius:.2} word_errors={errors}/{SAMPLES} budget_exhausted={exhausted}/{SAMPLES}"
        );
    }
}

fn main() {
    let barnes_wall = BarnesWall16::new().unwrap();
    let mut bw_scratch = AmbientScratch::new();
    measure::<16>("BW_16", |received, out| {
        barnes_wall.nearest(received, out, NODE_BUDGET, &mut bw_scratch)
    });

    let leech = Leech24::new().unwrap();
    let mut leech_scratch = AmbientScratch::new();
    measure::<24>("Lambda_24", |received, out| {
        leech.nearest(received, out, NODE_BUDGET, &mut leech_scratch)
    });
}
