//! The codec encoder: a recording at 24 kHz -> the latents of a voice, 64 numbers per 1920 samples.
//!
//! It mirrors the decoder: every convolution is causal, so the recording passes through one frame at a time, and only the last
//! strided convolution, which holds 80 % of the weights, sees all frames together.
use crate::decoder::{residuals, rows, snake, Residual, Snake, DILATIONS, FRAME};
use crate::engine::Voice;
use crate::gguf::Gguf;
use crate::lm::LATENT;
use crate::matrix::Matrix;
use crate::pool::Pool;
use crate::{Error, Result};
use std::path::Path;

const RATES: [usize; 4] = [3, 5, 8, 16];
const CHANNELS: [usize; 5] = [128, 256, 512, 1024, 2048];
/// Taps of the first convolution, one of which is zero.
const TAPS_IN: usize = 8;
const TAPS_OUT: usize = 3;

struct Stage {
    residuals: Vec<Residual>,
    snake: Snake,
    /// Convolution of stride s and kernel 2s, as a matrix over 2s rows of the signal.
    down: Matrix,
}

pub struct Encoder {
    conv_in: Matrix,
    stages: Vec<Stage>,
    mean: Matrix,
    pool: Pool,
}

impl Encoder {
    /// `path`: the GGUF file that the Python package `donglaotts-rs` makes from the released codec.
    pub fn open(path: &Path, threads: usize) -> Result<Encoder> {
        let g = &Gguf::open(path)?;
        let conv = |name: &str, shape, unpack| Matrix::load(g, &format!("{name}.weight"), Some(&format!("{name}.bias")), shape, unpack);
        let mut stages = Vec::new();
        for (i, &rate) in RATES.iter().enumerate() {
            let (c, out) = (CHANNELS[i], CHANNELS[i + 1]);
            let block = format!("enc.block.{}.block", i + 1);
            let unit = |(j, &d): (usize, &usize)| Residual::load(g, &format!("{block}.{j}.block"), c, d);
            stages.push(Stage {
                residuals: DILATIONS.iter().enumerate().map(unit).collect::<Result<_>>()?,
                snake: Snake::load(g, &format!("{block}.3.alpha"), c)?,
                down: conv(&format!("enc.down{i}"), (out, 2 * rate * c), i < 3)?,
            });
        }
        Ok(Encoder {
            conv_in: conv("enc.in", (CHANNELS[0], TAPS_IN), true)?,
            stages,
            mean: conv("enc.mu", (LATENT, TAPS_OUT * CHANNELS[4]), true)?,
            pool: Pool::new(threads),
        })
    }

    /// The voice of a mono recording at 24 kHz. A last part shorter than a frame (80 ms) is filled with silence.
    ///
    /// The model was trained with prompts of at most 5 s that end in a pause; the Python package cuts recordings that way.
    pub fn encode(&self, audio: &[f32]) -> Result<Voice> {
        if audio.is_empty() || audio.iter().any(|x| !x.is_finite()) {
            return Err(Error::new("the recording is empty or has samples that are not finite numbers"));
        }
        let pool = &self.pool;
        let mut input = vec![0.0; TAPS_IN - 1];
        let mut units: Vec<_> = CHANNELS[..4]
            .iter()
            .flat_map(|&c| DILATIONS.map(|d| vec![0.0; 6 * d * c]))
            .collect();
        // The padding of the original is 2 * ceil(s / 2); for an odd stride the last row of the input is then not used yet.
        let mut down: Vec<_> = (0..4).map(|i| vec![0.0; RATES[i].next_multiple_of(2) * CHANNELS[i]]).collect();
        let (mut line, mut last) = (Vec::new(), Vec::new());
        for frame in audio.chunks(FRAME) {
            let mut frame = frame.to_vec();
            frame.resize(FRAME, 0.0);
            let mut x = apply(&self.conv_in, &windows(&frame, 1, TAPS_IN, 1, &mut input), pool);
            for (i, stage) in self.stages.iter().enumerate() {
                let c = CHANNELS[i];
                residuals(&stage.residuals, &mut x, &mut units[i * 3..][..3], &mut line, pool);
                rows(&mut x, c, pool, &|x| snake(x, &stage.snake));
                let w = windows(&x, c, 2 * RATES[i], RATES[i], &mut down[i]);
                if i < 3 {
                    x = apply(&stage.down, &w, pool);
                } else {
                    last.extend(w);
                }
            }
        }
        let x = apply(&self.stages[3].down, &last, pool);
        let mut history = vec![0.0; (TAPS_OUT - 1) * CHANNELS[4]];
        Voice::new(apply(&self.mean, &windows(&x, CHANNELS[4], TAPS_OUT, 1, &mut history), pool))
    }
}

fn apply(m: &Matrix, x: &[f32], pool: &Pool) -> Vec<f32> {
    let mut y = vec![0.0; x.len() / m.cols * m.rows];
    m.apply(x, &mut y, pool);
    y
}

/// The `taps` rows of `[history | x]` that each output of a strided convolution looks at, one output after the other.
/// `history` becomes the end of x.
fn windows(x: &[f32], c: usize, taps: usize, stride: usize, history: &mut Vec<f32>) -> Vec<f32> {
    let keep = history.len();
    history.extend_from_slice(x);
    let n = x.len() / (stride * c);
    let mut out = Vec::with_capacity(n * taps * c);
    for t in 0..n {
        out.extend_from_slice(&history[t * stride * c..][..taps * c]);
    }
    history.drain(..history.len() - keep);
    out
}
