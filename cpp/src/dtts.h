// donglaotts C++ runtime (ggml). Public engine API grows with the phases; this header holds the model/weights/LM parts.
#pragma once
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

namespace dtts {

struct HParams {
    int sample_rate = 24000, frame_size = 1920, latent_dim = 64, d_model = 512, n_layers = 6, n_heads = 8, head_dim = 64, ffn_dim = 2048;
    int head_blocks = 6, max_voice_prompt_frames = 62, eos_countdown = 4;
    int speaker_dim = 0;  // > 0: DongLao-TTS v2, the first speaker_rows() rows of a voice are the speaker embedding
    float frame_rate = 12.5f, temp = 0.7f, eos_threshold = -2.0f, max_sec = 20.f, fade_in_ms = 20.f, fade_out_ms = 40.f, rope_max_period = 10000.f;
    std::vector<std::string> vocab;
    std::vector<int> decoder_states;  // (channels, length) pairs
    bool prev_latent = false;  // v2 since 1.2.0: separator tokens in the prefix, previous frame as a token in the flow head
    int speaker_rows() const { return speaker_dim / latent_dim; }
    // backbone positions a voice of nv rows takes (v2: the speaker rows become one token)
    // (with prev_latent also speaker_end and voice_end)
    int voice_tokens(int nv) const { return speaker_dim ? nv - speaker_rows() + 1 + (prev_latent ? 2 : 0) : nv; }
    // backbone positions of nt phonemes (with prev_latent also text_end)
    int text_tokens(int nt) const { return nt + (prev_latent && nt > 0 ? 1 : 0); }
    // throws unless `voice` fits the model (v2: speaker embedding of unit norm in front of the prompt latents)
    void check_voice(const float* voice, int nv) const {
        if (!speaker_dim) return;
        double sq = 0;
        if (voice && nv > speaker_rows()) for (int i = 0; i < speaker_dim; i++) sq += (double)voice[i] * voice[i];
        if (!(std::abs(std::sqrt(sq) - 1.0) <= 0.02)) throw std::invalid_argument("not a DongLao-TTS v2 voice: it must start with the unit-norm speaker embedding (a v1 voice?)");
    }
};

// A GGUF file: weights stay in the memory-mapped file (no copy); tensors are looked up by name.
class Weights {
public:
    explicit Weights(const std::string& path, bool use_mmap = true);
    ~Weights();
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;
    ggml_tensor* get(const std::string& name) const;       // throws if missing
    ggml_tensor* find(const std::string& name) const;      // nullptr if missing
    const HParams& hp() const { return hp_; }
    size_t file_bytes() const { return map_size_; }
private:
    gguf_context* g_ = nullptr;
    ggml_context* ctx_ = nullptr;
    ggml_backend_buffer_t buf_ = nullptr;
    void* map_ = nullptr;
    size_t map_size_ = 0;
    bool mmapped_ = false;
    HParams hp_;
};

enum class KvType { F32, F16 };

// Backbone + 1-step flow head + EOS head with an explicit KV cache (batch 1).
class LM {
public:
    LM(const Weights& w, int n_threads, int n_ctx_max = 1024, KvType kv = KvType::F32, int poll = 50);
    ~LM();
    LM(const LM&) = delete;
    LM& operator=(const LM&) = delete;
    void reset() { pos_ = 0; }
    int pos() const { return pos_; }
    // prefill: [bos | voice @ Wv | embed(tokens)] + the bos latent through the backbone. voice: [nv, 64] row-major. -> latent [64], eos logit
    void prefill(const int32_t* tokens, int nt, const float* voice, int nv, const float* latent, const float* noise, float* latent_out, float* eos_out);
    // one more frame (needs a prefill first)
    void step(const float* latent, const float* noise, float* latent_out, float* eos_out);
    void set_threads(int n);
private:
    struct Impl;
    std::unique_ptr<Impl> p_;
    int pos_ = 0;
};

// Stateful streaming decoder: normalised latents [T, 64] (row-major) -> T * frame_size samples in [-1, 1]. Exact in chunks of any size.
class Decoder {
public:
    Decoder(const Weights& w, int n_threads, int poll = 50);
    ~Decoder();
    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;
    void reset();  // new utterance: zero the causal state
    int decode(const float* latents, int T, float* wav);  // returns the number of samples written (T * 1920)
    void set_threads(int n);
private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

struct EngineOptions {
    int lm_threads = 4, dec_threads = 4;
    KvType kv = KvType::F32;
    bool mmap = true;
    int poll = 50;        // ggml threadpool spin level (0 = sleep between ops: less CPU, a little slower; 100 = spin)
    int n_ctx = 1024;     // KV cache length (prefix + frames)
};

struct SynthParams {
    float temp = -1.f, eos_threshold = NAN, max_sec = -1.f;  // < 0 / NaN: the model defaults
    int eos_countdown = -1;
    uint64_t seed = 0;
    int chunk_frames = 4;   // frames per decoder call once running (the first calls take first_chunk, then 2)
    int first_chunk = 1;
    bool overlap = true;    // decode in a second thread while the next frames are generated
    const float* noises = nullptr;  // [frames, 64] sampling noise (already scaled by sqrt(temp)) replaces the RNG: parity tests
    bool apply_fades = true;
};

struct SynthStats {
    int frames = 0;            // emitted frames
    bool eos = false;
    double prefill_ms = 0, generate_ms = 0, wait_ms = 0, total_ms = 0, first_audio_ms = 0, audio_sec = 0, rtf = 0, ms_per_frame = 0;
};

// The whole synthesiser: phoneme ids + a voice prompt -> audio (24 kHz mono float). One utterance at a time per Engine.
class Engine {
public:
    Engine(const std::string& gguf_path, const EngineOptions& opt = {});
    ~Engine();
    const HParams& hp() const { return w_->hp(); }
    const Weights& weights() const { return *w_; }
    // phoneme string (UTF-8; every code point that is in the vocab becomes one id, the others are dropped) -> ids
    std::vector<int32_t> ids_from_phonemes(const std::string& utf8, int* dropped = nullptr) const;
    // voice: [nv, 64] row-major float32 (nv <= max_voice_prompt_frames). `sink` gets audio pieces in order (called from the decoder thread when overlap).
    SynthStats stream(const int32_t* tokens, int nt, const float* voice, int nv, const SynthParams& p, const std::function<void(const float*, size_t)>& sink);
    std::vector<float> synthesize(const int32_t* tokens, int nt, const float* voice, int nv, const SynthParams& p, SynthStats* stats = nullptr);
private:
    std::unique_ptr<Weights> w_;
    std::unique_ptr<LM> lm_;
    std::unique_ptr<Decoder> dec_;
    int n_ctx_ = 1024;
};

}  // namespace dtts
