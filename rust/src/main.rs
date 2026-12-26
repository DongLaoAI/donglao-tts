use donglaotts::{Engine, Error, Request, Result, Stats, Voice, SAMPLE_RATE};
use std::path::{Path, PathBuf};
use std::time::Instant;

const USAGE: &str = "\
usage: dtts --model student.gguf --voice voice.npy (--text STR | --text-file FILE | --phonemes STR | --phonemes-file FILE) [options]

  --text STR            text of any length: spoken sentence by sentence, with pauses
  --text-file FILE      one text per line
  --g2p-dict FILE       sea_g2p.bin, needed for text (or set DTTS_G2P_DICT)
  --phonemes STR        one utterance, as sea-g2p phonemes
  --phonemes-file FILE  one utterance per line, optionally followed by a tab and its seed
  --show-phonemes       print the phonemes of --text and stop
  --out FILE            WAV file for a single text (default: out.wav)
  --out-dir DIR         write 0000.wav, 0001.wav, ... (without it, a file of several texts is only timed)
  --threads N           CPU threads (default: 4, or fewer on a smaller machine)
  --batch N             generate up to N utterances together: more audio per second, later first audio (default: 1)
  --seed N  --temp X  --eos-threshold X  --max-seconds X
  --quiet               print the summary only";

#[derive(Default)]
struct Args {
    values: std::collections::HashMap<String, String>,
    quiet: bool,
    show_phonemes: bool,
}

impl Args {
    fn parse() -> Result<Args> {
        const KNOWN: [&str; 15] = [
            "model",
            "voice",
            "text",
            "text-file",
            "g2p-dict",
            "phonemes",
            "phonemes-file",
            "out",
            "out-dir",
            "threads",
            "batch",
            "seed",
            "temp",
            "eos-threshold",
            "max-seconds",
        ];
        let mut args = Args::default();
        let mut it = std::env::args().skip(1);
        while let Some(a) = it.next() {
            match a.strip_prefix("--") {
                Some("quiet") => args.quiet = true,
                Some("show-phonemes") => args.show_phonemes = true,
                Some(k) if KNOWN.contains(&k) => {
                    let v = it.next().ok_or_else(|| Error::new(format!("{a} needs a value")))?;
                    args.values.insert(k.to_string(), v);
                }
                _ => return Err(Error::new(format!("unknown option {a}\n\n{USAGE}"))),
            }
        }
        Ok(args)
    }
    fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(String::as_str)
    }
    fn need(&self, key: &str) -> Result<&str> {
        self.get(key).ok_or_else(|| Error::new(format!("--{key} is missing\n\n{USAGE}")))
    }
    fn number<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T> {
        self.get(key).map_or(Ok(default), |v| {
            v.parse().map_err(|_| Error::new(format!("--{key}: not a number: {v}")))
        })
    }
}

fn write_wav(path: &Path, audio: &[f32]) -> Result<()> {
    let bytes = (audio.len() * 2) as u32;
    let mut w = Vec::with_capacity(44 + bytes as usize);
    w.extend(b"RIFF");
    w.extend((36 + bytes).to_le_bytes());
    w.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    w.extend((SAMPLE_RATE as u32).to_le_bytes());
    w.extend((SAMPLE_RATE as u32 * 2).to_le_bytes());
    w.extend(b"\x02\0\x10\0data");
    w.extend(bytes.to_le_bytes());
    w.extend(
        audio
            .iter()
            .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()),
    );
    std::fs::write(path, w).map_err(|e| Error::new(format!("cannot write {}: {e}", path.display())))
}

/// A sentence (or part of one) to speak, and the silence after it.
struct Piece {
    tokens: Vec<u32>,
    seed: u64,
    pause_ms: usize,
}

fn read_items(args: &Args, engine: &Engine, seed: u64) -> Result<Vec<Vec<Piece>>> {
    let file = |key: &str| {
        args.get(key)
            .map(|f| std::fs::read_to_string(f).map_err(|e| Error::new(format!("{f}: {e}"))))
            .transpose()
    };
    if let Some(p) = args.get("phonemes") {
        return Ok(vec![vec![Piece {
            tokens: engine.tokens(p),
            seed,
            pause_ms: 0,
        }]]);
    }
    if let Some(lines) = file("phonemes-file")? {
        let line = |l: &str| {
            let (phonemes, own) = l.split_once('\t').unwrap_or((l, ""));
            vec![Piece {
                tokens: engine.tokens(phonemes),
                seed: own.trim().parse().unwrap_or(seed),
                pause_ms: 0,
            }]
        };
        return Ok(lines.lines().filter(|l| !l.trim().is_empty()).map(line).collect());
    }
    let texts: Vec<String> = match (args.get("text"), file("text-file")?) {
        (Some(t), _) => vec![t.to_string()],
        (_, Some(f)) => f.lines().filter(|l| !l.trim().is_empty()).map(str::to_string).collect(),
        _ => return Err(Error::new(format!("nothing to say\n\n{USAGE}"))),
    };
    let read = reader(args)?;
    let item = |text: &String| {
        let chunks = donglaotts::split_chunks(text, 180);
        chunks
            .iter()
            .zip(seed..)
            .map(|((chunk, end), seed)| Piece {
                tokens: engine.tokens(&read(chunk)),
                seed,
                pause_ms: end.pause_ms(),
            })
            .collect()
    };
    Ok(texts.iter().map(item).collect())
}

/// Text -> phonemes.
#[cfg(feature = "text")]
fn reader(args: &Args) -> Result<impl Fn(&str) -> String> {
    let path = args
        .get("g2p-dict")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("DTTS_G2P_DICT").map(PathBuf::from));
    let path = path.ok_or_else(|| Error::new("text needs the sea-g2p dictionary: --g2p-dict sea_g2p.bin"))?;
    let frontend = donglaotts::Frontend::open(&path)?;
    Ok(move |text: &str| frontend.phonemize(text))
}
#[cfg(not(feature = "text"))]
fn reader(_: &Args) -> Result<fn(&str) -> String> {
    Err(Error::new("this build has no text front end; use --phonemes"))
}

fn run() -> Result<()> {
    let args = Args::parse()?;
    if args.show_phonemes {
        println!("{}", reader(&args)?(args.need("text")?));
        return Ok(());
    }
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = args.number("threads", cores.min(4))?;
    let batch = args.number("batch", 1usize)?;
    let loading = Instant::now();
    let engine = Engine::open(args.need("model")?.as_ref(), threads)?;
    let voice = Voice::read_npy(args.need("voice")?.as_ref())?;
    let load_ms = loading.elapsed().as_secs_f64() * 1000.0;

    let mut params = engine.defaults();
    params.seed = args.number("seed", engine.defaults().seed)?;
    params.temperature = args.number("temp", params.temperature)?;
    params.eos_threshold = args.number("eos-threshold", params.eos_threshold)?;
    params.max_seconds = args.number("max-seconds", params.max_seconds)?;
    let items = read_items(&args, &engine, params.seed)?;
    let requests: Vec<Request> = items
        .iter()
        .flatten()
        .map(|p| Request {
            tokens: &p.tokens,
            voice: &voice,
            params: donglaotts::Params {
                seed: p.seed,
                ..params.clone()
            },
        })
        .collect();

    let started = Instant::now();
    let results = if batch > 1 {
        engine.synthesize_batch(&requests, batch)?
    } else {
        requests.iter().map(|r| engine.synthesize(r)).collect::<Result<Vec<_>>>()?
    };
    let wall = started.elapsed().as_secs_f64();

    // An item is one file: the audio of its pieces with silence in between.
    let mut pieces = results.iter();
    let audio: Vec<Vec<f32>> = items
        .iter()
        .map(|item| {
            let mut audio = Vec::new();
            for (i, piece) in item.iter().enumerate() {
                audio.extend_from_slice(&pieces.next().unwrap().0);
                if i + 1 < item.len() {
                    audio.resize(audio.len() + piece.pause_ms * SAMPLE_RATE / 1000, 0.0);
                }
            }
            audio
        })
        .collect();
    if let Some(dir) = args.get("out-dir").map(PathBuf::from) {
        std::fs::create_dir_all(&dir).map_err(|e| Error::new(format!("{}: {e}", dir.display())))?;
        for (i, audio) in audio.iter().enumerate() {
            write_wav(&dir.join(format!("{i:04}.wav")), audio)?;
        }
    } else if let [audio] = &audio[..] {
        write_wav(args.get("out").unwrap_or("out.wav").as_ref(), audio)?;
    }
    if !args.quiet {
        for (i, (_, s)) in results.iter().enumerate() {
            let note = if s.finished { "" } else { "  (cut at the length limit)" };
            println!(
                "[{i}] {:.2} s audio in {:.0} ms, first audio {:.0} ms{note}",
                s.audio_seconds(),
                s.total_ms,
                s.first_audio_ms
            );
        }
    }
    let mut first: Vec<f64> = results.iter().map(|r| r.1.first_audio_ms).collect();
    first.sort_by(f64::total_cmp);
    let audio: f64 = results.iter().map(|r| Stats::audio_seconds(&r.1)).sum();
    println!(
        "{} utterances, {audio:.1} s audio in {wall:.2} s: {:.1}x real time, median first audio {:.0} ms (loaded in {load_ms:.0} ms)",
        results.len(),
        audio / wall,
        first.get(first.len() / 2).unwrap_or(&0.0)
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("dtts: {e}");
        std::process::exit(1);
    }
}
