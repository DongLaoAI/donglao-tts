//! DongLao-TTS in pure Rust: the student model on the CPU, from the same GGUF files as the C++ runtime.
//!
//! ```no_run
//! use donglaotts::{Engine, Request, Voice};
//! # fn main() -> donglaotts::Result<()> {
//! let engine = Engine::open("student-q8_0.gguf".as_ref(), 4)?;
//! let voice = Voice::read_npy("voice.npy".as_ref())?;
//! let tokens = engine.tokens("sˈin tʃˈaː2w.");
//! let request = Request { tokens: &tokens, voice: &voice, params: engine.defaults() };
//! let (audio, stats) = engine.synthesize(&request)?;
//! # Ok(()) }
//! ```
mod decoder;
mod encoder;
mod engine;
mod gguf;
mod lm;
mod matrix;
mod pool;
#[cfg(test)]
mod reference;
mod simd;
mod text;

pub use encoder::Encoder;
pub use engine::{Engine, Params, Request, Stats, Voice, SAMPLE_RATE};
#[cfg(feature = "text")]
pub use text::Frontend;
pub use text::{split_chunks, Boundary};

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub struct Error(String);

impl Error {
    pub fn new(message: impl Into<String>) -> Error {
        Error(message.into())
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
