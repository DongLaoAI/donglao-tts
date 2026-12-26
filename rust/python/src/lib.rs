//! `donglaotts_rs._core`: phonemes and a voice in, numpy audio out. The Python side of the package adds text, voices and downloads.
use donglaotts::{Encoder as RuntimeEncoder, Engine as Runtime, Error, Params, Request, Stats, Voice};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn invalid(e: Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// One utterance to speak.
#[derive(FromPyObject)]
struct Item<'py>(String, PyReadonlyArray2<'py, f32>, u64);

#[pyclass(frozen)]
struct Engine(Arc<Runtime>);

#[pymethods]
impl Engine {
    /// 256 for a v2 model (voices start with the speaker embedding), 0 for v1.
    #[getter]
    fn speaker_dim(&self) -> usize {
        self.0.speaker_dim()
    }

    #[new]
    fn new(py: Python, path: std::path::PathBuf, threads: usize) -> PyResult<Engine> {
        Ok(Engine(Arc::new(py.detach(|| Runtime::open(&path, threads)).map_err(invalid)?)))
    }

    /// Starts speaking on another thread and returns an iterator of audio pieces.
    fn stream(
        &self,
        item: Item,
        temperature: Option<f32>,
        eos_threshold: Option<f32>,
        max_seconds: Option<f32>,
        chunk_frames: usize,
    ) -> PyResult<Stream> {
        let mut params = self.params(temperature, eos_threshold, max_seconds)?;
        params.chunk_frames = chunk_frames;
        let (tokens, voice, params) = self.read(item, &params)?;
        let engine = self.0.clone();
        let (send, receive) = channel();
        std::thread::Builder::new().name("dtts-stream".into()).spawn(move || {
            let request = Request {
                tokens: &tokens,
                voice: &voice,
                params,
            };
            // A failed send means that the iterator is gone: `false` stops the utterance.
            let end = engine.stream(&request, |audio| send.send(Message::Audio(audio.to_vec())).is_ok());
            let _ = send.send(Message::End(end));
        })?;
        Ok(Stream {
            messages: Mutex::new(Some(receive)),
            stats: Mutex::new(None),
        })
    }

    /// Speaks all items, up to `width` together: `[(audio, stats)]` in the same order.
    fn batch<'py>(
        &self,
        py: Python<'py>,
        items: Vec<Item>,
        width: usize,
        temperature: Option<f32>,
        eos_threshold: Option<f32>,
        max_seconds: Option<f32>,
    ) -> PyResult<Vec<(Bound<'py, PyArray1<f32>>, PyStats)>> {
        let params = self.params(temperature, eos_threshold, max_seconds)?;
        let read = items.into_iter().map(|i| self.read(i, &params)).collect::<PyResult<Vec<_>>>()?;
        let requests: Vec<_> = read
            .iter()
            .map(|(t, v, p)| Request {
                tokens: t,
                voice: v,
                params: p.clone(),
            })
            .collect();
        let results = py.detach(|| self.0.synthesize_batch(&requests, width)).map_err(invalid)?;
        Ok(results
            .into_iter()
            .map(|(audio, stats)| (audio.into_pyarray(py), stats.into()))
            .collect())
    }
}

impl Engine {
    fn params(&self, temperature: Option<f32>, eos_threshold: Option<f32>, max_seconds: Option<f32>) -> PyResult<Params> {
        let d = self.0.defaults();
        let p = Params {
            temperature: temperature.unwrap_or(d.temperature),
            eos_threshold: eos_threshold.unwrap_or(d.eos_threshold),
            max_seconds: max_seconds.unwrap_or(d.max_seconds),
            ..d
        };
        if !(p.temperature.is_finite() && p.temperature >= 0.0 && p.max_seconds > 0.0) || p.eos_threshold.is_nan() {
            return Err(PyValueError::new_err(
                "temperature must be >= 0, max_seconds > 0 and eos_threshold a number",
            ));
        }
        Ok(p)
    }

    fn read(&self, Item(phonemes, voice, seed): Item, params: &Params) -> PyResult<(Vec<u32>, Voice, Params)> {
        let voice = voice.as_array();
        if voice.ncols() != 64 {
            return Err(PyValueError::new_err(format!(
                "a voice has the shape [frames, 64], got {:?}",
                voice.shape()
            )));
        }
        let voice = Voice::new(voice.iter().copied().collect()).map_err(invalid)?;
        Ok((self.0.tokens(&phonemes), voice, Params { seed, ..params.clone() }))
    }
}

/// Recordings in, voices out.
#[pyclass(frozen)]
struct Encoder(RuntimeEncoder);

#[pymethods]
impl Encoder {
    #[new]
    fn new(py: Python, path: std::path::PathBuf, threads: usize) -> PyResult<Encoder> {
        Ok(Encoder(py.detach(|| RuntimeEncoder::open(&path, threads)).map_err(invalid)?))
    }

    /// Mono audio at 24 kHz -> `[frames, 64]`.
    fn encode<'py>(&self, py: Python<'py>, audio: PyReadonlyArray1<f32>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let audio: Vec<f32> = audio.as_array().iter().copied().collect();
        let voice = py.detach(|| self.0.encode(&audio)).map_err(invalid)?;
        voice.latents().to_vec().into_pyarray(py).reshape([voice.frames(), 64])
    }
}

#[pyclass(name = "Stats", frozen, get_all)]
#[derive(Clone)]
struct PyStats {
    frames: usize,
    finished: bool,
    first_audio_ms: f64,
    total_ms: f64,
}

impl From<Stats> for PyStats {
    fn from(s: Stats) -> PyStats {
        PyStats {
            frames: s.frames,
            finished: s.finished,
            first_audio_ms: s.first_audio_ms,
            total_ms: s.total_ms,
        }
    }
}

enum Message {
    Audio(Vec<f32>),
    End(donglaotts::Result<Stats>),
}

#[pyclass(frozen)]
struct Stream {
    messages: Mutex<Option<Receiver<Message>>>,
    /// Known once the last piece was read.
    stats: Mutex<Option<PyStats>>,
}

#[pymethods]
impl Stream {
    fn __iter__(slf: PyRef<Self>) -> PyRef<Self> {
        slf
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f32>>>> {
        loop {
            // Wake up now and then, so that Ctrl-C works while waiting.
            let message = py.detach(|| {
                let messages = self.messages.lock().unwrap();
                messages.as_ref().map(|m| m.recv_timeout(Duration::from_millis(100)))
            });
            match message {
                None => return Ok(None),
                Some(Ok(Message::Audio(audio))) => return Ok(Some(audio.into_pyarray(py))),
                Some(Err(RecvTimeoutError::Timeout)) => py.check_signals()?,
                Some(Ok(Message::End(end))) => {
                    self.close();
                    *self.stats.lock().unwrap() = Some(end.map_err(invalid)?.into());
                    return Ok(None);
                }
                Some(Err(RecvTimeoutError::Disconnected)) => {
                    self.close();
                    return Err(PyRuntimeError::new_err("the synthesis thread failed"));
                }
            }
        }
    }

    /// Stops the utterance; the iterator is then empty.
    fn close(&self) {
        *self.messages.lock().unwrap() = None;
    }

    #[getter]
    fn stats(&self) -> Option<PyStats> {
        self.stats.lock().unwrap().clone()
    }
}

#[pymodule]
fn _core(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()?;
    m.add_class::<Encoder>()?;
    m.add_class::<Stream>()?;
    m.add_class::<PyStats>()
}
