//! Tests against the real model. They pass without doing anything unless two files are given:
//!
//! ```text
//! python3 ../cpp/tools/make_reference.py --voice voice.npy --out ref.gguf     # vectors from the ONNX runtime
//! DTTS_TEST_MODEL=student-f32.gguf DTTS_TEST_REF=ref.gguf cargo test --release
//! ```
use crate::decoder::Decoder;
use crate::gguf::Gguf;
use crate::lm::{Lm, Segment, LATENT};
use crate::pool::Pool;
use crate::{Engine, Params, Request, Voice};
use std::path::PathBuf;

struct Files {
    model: PathBuf,
    reference: Gguf,
}

fn files() -> Option<Files> {
    let var = |k| std::env::var_os(k).map(PathBuf::from);
    let (Some(model), Some(reference)) = (var("DTTS_TEST_MODEL"), var("DTTS_TEST_REF")) else {
        eprintln!("skipped: DTTS_TEST_MODEL and DTTS_TEST_REF are not set");
        return None;
    };
    Some(Files {
        model,
        reference: Gguf::open(&reference).unwrap(),
    })
}

impl Files {
    fn cases(&self) -> std::ops::Range<usize> {
        0..self.reference.u32("ref.cases").unwrap()
    }
    fn get(&self, case: usize, name: &str) -> Vec<f32> {
        self.reference.all(&format!("c{case}.{name}"))
    }
    fn tokens(&self, case: usize) -> Vec<u32> {
        self.get(case, "tokens").iter().map(|&t| t as u32).collect()
    }
}

fn max_error(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

fn snr_db(a: &[f32], reference: &[f32]) -> f32 {
    let n = a.len().min(reference.len());
    let signal: f32 = reference[..n].iter().map(|v| v * v).sum();
    let noise: f32 = a[..n].iter().zip(&reference[..n]).map(|(a, b)| (a - b) * (a - b)).sum();
    10.0 * (signal / noise.max(1e-20)).log10()
}

/// Every frame computed from the reference's previous frame. All cases run together, so this also covers shared passes in which
/// prompts of different lengths meet.
#[test]
fn model_matches_onnx() {
    let Some(f) = files() else { return };
    let exact = f.model.to_string_lossy().contains("f32");
    let pool = Pool::new(4);
    let lm = Lm::load(&Gguf::open(&f.model).unwrap(), 1024).unwrap();
    let voice = f.reference.all("voice");
    let mut caches: Vec<_> = f.cases().map(|_| lm.cache(1024)).collect();
    let (latents, eos): (Vec<_>, Vec<_>) = f.cases().map(|c| (f.get(c, "latent"), f.get(c, "eos"))).unzip();
    let noise: Vec<_> = f.cases().map(|c| f.get(c, "noise")).collect();
    let (mut worst, mut worst_eos) = (0f32, 0f32);
    for t in 0..eos.iter().map(Vec::len).max().unwrap() {
        let mut x = Vec::new();
        let mut segments = Vec::new();
        let live: Vec<usize> = f.cases().filter(|&c| t < eos[c].len()).collect();
        for (c, cache) in caches.iter_mut().enumerate().filter(|(c, _)| live.contains(c)) {
            let at = x.len();
            if t == 0 {
                x.extend(lm.prompt(cache, &f.tokens(c), &voice, &pool));
            } else {
                lm.push_latent(&latents[c][(t - 1) * LATENT..t * LATENT], &mut x, &pool);
            }
            let noise = noise[c][t * LATENT..][..LATENT].try_into().unwrap();
            let mut prev = [0.0; LATENT];
            if t > 0 {
                prev.copy_from_slice(&latents[c][(t - 1) * LATENT..t * LATENT]);
            }
            segments.push(Segment {
                prev,
                cache,
                rows: (x.len() - at) / lm.d,
                noise,
            });
        }
        for (frame, c) in lm.forward(&mut x, &mut segments, &pool).iter().zip(live) {
            worst = worst.max(max_error(&frame.latent, &latents[c][t * LATENT..][..LATENT]));
            worst_eos = worst_eos.max((frame.eos - eos[c][t]).abs());
        }
    }
    eprintln!("largest error: latent {worst:.1e}, end-of-speech logit {worst_eos:.1e}");
    if exact {
        assert!(worst < 1e-3 && worst_eos < 1e-3);
    }
}

#[test]
fn decoder_matches_onnx_in_chunks_of_any_size() {
    let Some(f) = files() else { return };
    let exact = f.model.to_string_lossy().contains("f32");
    let decoder = Decoder::load(&Gguf::open(&f.model).unwrap()).unwrap();
    for case in f.cases() {
        let want = f.get(case, "wav");
        let latents = &f.get(case, "latent")[..want.len() / crate::decoder::FRAME * LATENT];
        for (chunk, threads) in [(1, 1), (4, 4), (7, 3)] {
            let (mut state, mut audio, pool) = (decoder.state(), Vec::new(), Pool::new(threads));
            for l in latents.chunks(chunk * LATENT) {
                decoder.decode(l, &mut state, &mut audio, &pool);
            }
            assert_eq!(audio.len(), want.len());
            let snr = snr_db(&audio, &want);
            eprintln!("case {case}, chunks of {chunk}: {snr:.0} dB");
            assert!(snr > if exact { 90.0 } else { 45.0 });
        }
    }
}

#[test]
fn batch_gives_the_same_audio_as_one_by_one() {
    let Some(f) = files() else { return };
    let engine = Engine::open(&f.model, 4).unwrap();
    let voice = Voice::new(f.reference.all("voice")).unwrap();
    let tokens: Vec<_> = (0..7).map(|i| f.tokens(i % f.cases().len())).collect();
    let requests: Vec<_> = (0..7)
        .map(|i| Request {
            tokens: &tokens[i],
            voice: &voice,
            params: Params {
                seed: i as u64,
                ..engine.defaults()
            },
        })
        .collect();
    for (r, (audio, stats)) in requests.iter().zip(engine.synthesize_batch(&requests, 3).unwrap()) {
        let (alone, one) = engine.synthesize(r).unwrap();
        assert!(stats.finished && one.finished);
        // An end-of-speech logit that sits on the threshold can end one of the two a frame (1920 samples) earlier.
        assert!(audio.len().abs_diff(alone.len()) <= crate::decoder::FRAME);
        let common = audio.len().min(alone.len()).min(2 * crate::SAMPLE_RATE);
        // Each frame is computed from the previous one, so the different order of additions grows over a sentence (as it does
        // between this runtime and the C++ one), in places to a different reading of its last second: only the first 2 s are
        // compared. `model_matches_onnx` checks shared passes without that feedback.
        let snr = snr_db(&audio[..common], &alone[..common]);
        assert!(snr > 20.0, "{snr} dB");
    }
}

#[test]
fn a_sink_can_stop_early() {
    let Some(f) = files() else { return };
    let engine = Engine::open(&f.model, 2).unwrap();
    let voice = Voice::new(f.reference.all("voice")).unwrap();
    let tokens = f.tokens(0);
    let request = Request {
        tokens: &tokens,
        voice: &voice,
        params: engine.defaults(),
    };
    let mut calls = 0;
    engine
        .stream(&request, |_| {
            calls += 1;
            false
        })
        .unwrap();
    assert_eq!(calls, 1);
    assert!(engine.synthesize(&Request { tokens: &[], ..request }).is_err());
}
