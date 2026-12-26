/* donglaotts C API: stable, C-only surface for embedding (Android JNI, iOS/Swift, WASM glue, Python ctypes, Go/Rust FFI).
 * Text -> phoneme ids is NOT part of the engine: feed it the phoneme string of your g2p (dtts_ids_from_phonemes maps symbols to ids).
 * One engine = one utterance at a time (not thread-safe); create one engine per concurrent stream. */
#ifndef DTTS_C_H
#define DTTS_C_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#if defined(_WIN32)
#define DTTS_API __declspec(dllexport)
#else
#define DTTS_API __attribute__((visibility("default")))
#endif

typedef struct dtts_engine dtts_engine;

typedef struct {
    int lm_threads;   /* backbone/flow head threads (the step is memory-bound: 1-4 is plenty); 0 -> 2 */
    int dec_threads;  /* decoder threads; 0 -> 2 */
    int kv_f16;       /* 1: KV cache in f16 (half the memory), 0: f32 */
    int poll;         /* threadpool spin level 0..100 (0 = sleep between ops) */
    int n_ctx;        /* KV cache length in tokens; 0 -> 1024 */
    int use_mmap;     /* 1 (default via dtts_default_options): weights stay in the memory-mapped file */
} dtts_options;

typedef struct {
    float temp;            /* < 0: model default (0.7) */
    float eos_threshold;   /* NaN: model default (-2.0) */
    float max_sec;         /* < 0: model default (20) */
    int eos_countdown;     /* < 0: min(model default 4, 2) */
    uint64_t seed;
    int chunk_frames;      /* frames per decoder call (4 = 320 ms) */
    int first_chunk;       /* frames in the first decoder call (1 = lowest latency) */
    int overlap;           /* 1: decode in a second thread while generating */
} dtts_params;

typedef struct {
    int frames, eos;
    double prefill_ms, generate_ms, wait_ms, total_ms, first_audio_ms, audio_sec, rtf;
} dtts_stats;

/* audio callback: `n` float samples in [-1, 1] at dtts_sample_rate(); called from the decoder thread when overlap = 1. Return 0 to continue, nonzero to stop early. */
typedef int (*dtts_audio_cb)(const float* samples, size_t n, void* user);

DTTS_API dtts_options dtts_default_options(void);
DTTS_API dtts_params dtts_default_params(void);
DTTS_API dtts_engine* dtts_create(const char* gguf_path, const dtts_options* opt); /* NULL on error: see dtts_last_error(NULL) */
DTTS_API void dtts_free(dtts_engine* e);
DTTS_API const char* dtts_last_error(const dtts_engine* e); /* thread-local fallback when e is NULL */
DTTS_API int dtts_sample_rate(const dtts_engine* e);
DTTS_API int dtts_frame_size(const dtts_engine* e);        /* samples per 80 ms frame (1920) */
DTTS_API int dtts_voice_dim(const dtts_engine* e);         /* 64 */
DTTS_API int dtts_max_voice_frames(const dtts_engine* e);  /* voice rows used (v1: 62 = 5 s; v2: 4 speaker rows + 62) */
/* 0 for v1. v2 (256): a voice array starts with the speaker embedding (speaker_dim / voice_dim rows), then the prompt latents. */
DTTS_API int dtts_speaker_dim(const dtts_engine* e);
/* phoneme string (UTF-8) -> ids; returns the number of ids (<= cap written), or -1 on error. Unknown symbols are dropped (count in *dropped). */
DTTS_API int dtts_ids_from_phonemes(const dtts_engine* e, const char* utf8, int32_t* out, int cap, int* dropped);
/* streaming synthesis. voice: [nv, 64] float32 row-major. Returns 0 on success. */
DTTS_API int dtts_stream(dtts_engine* e, const int32_t* ids, int n_ids, const float* voice, int nv, const dtts_params* p,
                         dtts_audio_cb cb, void* user, dtts_stats* stats);
#ifdef __cplusplus
}
#endif
#endif
