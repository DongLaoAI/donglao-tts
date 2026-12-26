"""ctypes binding of libdtts_c (C API) + the same text frontend as the ONNX runtime. Drop-in style:
from dtts_py import CppTTS
tts = CppTTS("model.gguf", lib="build/libdtts_c.so", vocab="phonemes.json", lm_threads=2, dec_threads=2)
wav, info = tts.synthesize("xin chào", voice_npy_array, seed=0)        # float32 24 kHz
"""

import ctypes as C
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class Opt(C.Structure):
    _fields_ = [
        ("lm_threads", C.c_int),
        ("dec_threads", C.c_int),
        ("kv_f16", C.c_int),
        ("poll", C.c_int),
        ("n_ctx", C.c_int),
        ("use_mmap", C.c_int),
    ]


class Par(C.Structure):
    _fields_ = [
        ("temp", C.c_float),
        ("eos_threshold", C.c_float),
        ("max_sec", C.c_float),
        ("eos_countdown", C.c_int),
        ("seed", C.c_uint64),
        ("chunk_frames", C.c_int),
        ("first_chunk", C.c_int),
        ("overlap", C.c_int),
    ]


class Stats(C.Structure):
    _fields_ = [("frames", C.c_int), ("eos", C.c_int)] + [
        (n, C.c_double)
        for n in ("prefill_ms", "generate_ms", "wait_ms", "total_ms", "first_audio_ms", "audio_sec", "rtf")
    ]


CB = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_float), C.c_size_t, C.c_void_p)


class CppTTS:
    def __init__(
        self, model, lib=None, lm_threads=2, dec_threads=2, kv_f16=False, poll=0, n_ctx=1024, frontend=True, vocab=None
    ):
        self.lib = C.CDLL(str(lib or ROOT / "build" / "libdtts_c.so"))
        L = self.lib
        L.dtts_default_options.restype = Opt
        L.dtts_default_params.restype = Par
        L.dtts_create.restype = C.c_void_p
        L.dtts_create.argtypes = [C.c_char_p, C.POINTER(Opt)]
        L.dtts_free.argtypes = [C.c_void_p]
        L.dtts_last_error.restype = C.c_char_p
        L.dtts_last_error.argtypes = [C.c_void_p]
        for n in ("dtts_sample_rate", "dtts_frame_size", "dtts_voice_dim", "dtts_max_voice_frames"):
            getattr(L, n).argtypes = [C.c_void_p]
        L.dtts_ids_from_phonemes.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(C.c_int32), C.c_int, C.POINTER(C.c_int)]
        L.dtts_stream.argtypes = [
            C.c_void_p,
            C.POINTER(C.c_int32),
            C.c_int,
            C.POINTER(C.c_float),
            C.c_int,
            C.POINTER(Par),
            CB,
            C.c_void_p,
            C.POINTER(Stats),
        ]
        o = L.dtts_default_options()
        o.lm_threads, o.dec_threads, o.kv_f16, o.poll, o.n_ctx = lm_threads, dec_threads, int(kv_f16), poll, n_ctx
        self.h = L.dtts_create(str(model).encode(), C.byref(o))
        if not self.h:
            raise RuntimeError(L.dtts_last_error(None).decode())
        self.sample_rate = L.dtts_sample_rate(self.h)
        self.speaker_dim = 0  # > 0: a v2 model, voices are [4 + frames, 64] (donglaottsv2.voice)
        if hasattr(L, "dtts_speaker_dim"):
            L.dtts_speaker_dim.argtypes = [C.c_void_p]
            self.speaker_dim = L.dtts_speaker_dim(self.h)
        self.fe = None
        if frontend:
            from donglaotts.onnx.frontend import PhonemeFrontend

            self.fe = PhonemeFrontend(vocab or ROOT.parent / "weights" / "v1" / "pytorch" / "phonemes.json")

    def close(self):
        if self.h:
            self.lib.dtts_free(self.h)
            self.h = None

    __del__ = close

    def ids(self, phonemes: str):
        b = phonemes.encode("utf-8")
        n = self.lib.dtts_ids_from_phonemes(self.h, b, None, 0, None)
        out = (C.c_int32 * max(n, 1))()
        self.lib.dtts_ids_from_phonemes(self.h, b, out, n, None)
        return np.ctypeslib.as_array(out)[:n].copy()

    def stream(self, text, voice, seed=0, chunk_frames=4, first_chunk=1, overlap=True, **kw):
        ph = self.fe.phonemize(self.fe.prepare(text))
        yield from self.stream_phonemes(ph, voice, seed, chunk_frames, first_chunk, overlap, **kw)

    def stream_phonemes(self, ph, voice, seed=0, chunk_frames=4, first_chunk=1, overlap=True, **kw):
        # a generator over a callback API: collect pieces (the engine calls back from its decoder thread), then yield them
        pieces, stats = [], Stats()
        ids = self.ids(ph)
        v = np.ascontiguousarray(np.asarray(voice, np.float32).reshape(-1, 64))
        p = self.lib.dtts_default_params()
        p.seed, p.chunk_frames, p.first_chunk, p.overlap = seed, chunk_frames, first_chunk, int(overlap)
        p.eos_countdown = 2  # the model's default (4) keeps 3 frames of decoder noise after the speech
        for k, val in kw.items():
            setattr(p, k, val)

        def cb(ptr, n, user):
            pieces.append(np.ctypeslib.as_array(ptr, (n,)).copy())
            return 0

        rc = self.lib.dtts_stream(
            self.h,
            ids.ctypes.data_as(C.POINTER(C.c_int32)),
            len(ids),
            v.ctypes.data_as(C.POINTER(C.c_float)),
            len(v),
            C.byref(p),
            CB(cb),
            None,
            C.byref(stats),
        )
        if rc:
            raise RuntimeError(self.lib.dtts_last_error(self.h).decode())
        self.last_stats = {k: getattr(stats, k) for k, _ in Stats._fields_}
        yield from pieces

    def synthesize(self, text, voice, seed=0, **kw):
        parts = list(self.stream(text, voice, seed, **kw))
        return (np.concatenate(parts) if parts else np.zeros(0, np.float32)), self.last_stats

    def synthesize_phonemes(self, ph, voice, seed=0, **kw):
        parts = list(self.stream_phonemes(ph, voice, seed, **kw))
        return (np.concatenate(parts) if parts else np.zeros(0, np.float32)), self.last_stats
