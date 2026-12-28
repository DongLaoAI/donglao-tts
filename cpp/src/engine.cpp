// Generation loop, sampling, EOS rule, LM || decoder pipeline, fades. Mirrors donglaotts_onnx/runtime.py (iter_latents / _pieces / stream).
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "dtts.h"

namespace dtts {
namespace {
using clk = std::chrono::steady_clock;
static double msec(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

// xoshiro256** + Box-Muller: deterministic across platforms (the sampling noise must not depend on the C++ library)
struct Rng {
    uint64_t s[4];
    static uint64_t splitmix(uint64_t& x) { uint64_t z = (x += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
    explicit Rng(uint64_t seed) { for (auto& v : s) v = splitmix(seed); }
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t next() { const uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return r; }
    double uni() { return ((next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }  // (0, 1)
    void normal(float* out, int n, float std) {
        for (int i = 0; i < n; i += 2) {
            const double r = std::sqrt(-2.0 * std::log(uni())), a = 6.283185307179586 * uni();
            out[i] = (float)(std::cos(a) * r) * std;
            if (i + 1 < n) out[i + 1] = (float)(std::sin(a) * r) * std;
        }
    }
};

struct Chunk { std::vector<float> lat; int n = 0; };
}  // namespace

Engine::Engine(const std::string& path, const EngineOptions& o) {
    w_.reset(new Weights(path, o.mmap));
    lm_.reset(new LM(*w_, o.lm_threads, o.n_ctx, o.kv, o.poll));
    dec_.reset(new Decoder(*w_, o.dec_threads, o.poll));
    n_ctx_ = o.n_ctx;
}
Engine::~Engine() = default;

std::vector<int32_t> Engine::ids_from_phonemes(const std::string& s, int* dropped) const {
    static thread_local std::unordered_map<std::string, int> index;
    static thread_local const Weights* owner = nullptr;
    if (owner != w_.get()) {
        index.clear();
        const auto& v = hp().vocab;
        for (size_t i = 0; i < v.size(); i++) index[v[i]] = (int)i;
        owner = w_.get();
    }
    std::vector<int32_t> ids;
    int drop = 0;
    for (size_t i = 0; i < s.size();) {  // one UTF-8 code point at a time
        const unsigned char c = (unsigned char)s[i];
        const size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
        auto it = index.find(s.substr(i, n));
        if (it != index.end()) ids.push_back(it->second); else drop++;
        i += n;
    }
    if (dropped) *dropped = drop;
    return ids;
}

SynthStats Engine::stream(const int32_t* tokens, int nt, const float* voice, int nv, const SynthParams& p, const std::function<void(const float*, size_t)>& sink) {
    const HParams& hp = w_->hp();
    const int ld = hp.latent_dim, fs = hp.frame_size;
    const float temp = p.temp >= 0 ? p.temp : hp.temp;
    const float thr = std::isnan(p.eos_threshold) ? hp.eos_threshold : p.eos_threshold;
    const int countdown_len = p.eos_countdown >= 0 ? p.eos_countdown : std::min(hp.eos_countdown, 2);  // frames after the 2nd are decoder noise
    if (nt <= 0) throw std::invalid_argument("empty phoneme sequence");
    hp.check_voice(voice, nv);
    const int prefix_len = 1 + hp.voice_tokens(nv) + hp.text_tokens(nt) + 1;  // bos | voice | phonemes | the first latent
    if (prefix_len + 8 > n_ctx_) throw std::length_error("text too long for the KV cache: " + std::to_string(nt) + " phonemes + " + std::to_string(nv) + " voice frames need n_ctx > " + std::to_string(prefix_len + 8) + " (is " + std::to_string(n_ctx_) + ")");
    // frames that fit in the cache after the prefix (the utterance is cut there, like max_sec)
    const int max_frames = std::min((int)((p.max_sec >= 0 ? p.max_sec : hp.max_sec) * hp.frame_rate), n_ctx_ - prefix_len);
    const float stdv = std::sqrt(temp);
    const int hold = (int)(hp.sample_rate * hp.fade_out_ms / 1000.f), fade_in = (int)(hp.sample_rate * hp.fade_in_ms / 1000.f);
    SynthStats st;
    SynthParams pp = p;
    const bool overlap = pp.overlap;
    auto t_start = clk::now();
    bool first_out = true;
    std::vector<float> tail, buf;
    auto emit_piece = [&](std::vector<float>& y) {  // fades + hold-back, same as DongLaoTTS.stream
        if (p.apply_fades && first_out) {
            const int n = std::min<int>(fade_in, (int)y.size());
            for (int i = 0; i < n && n > 1; i++) y[i] *= 0.5f - 0.5f * std::cos(3.14159265358979f * i / n);
        }
        buf.assign(tail.begin(), tail.end());
        buf.insert(buf.end(), y.begin(), y.end());
        if ((int)buf.size() > hold) {
            if ((int)buf.size() > hold && buf.size() - hold > 0) {
                if (first_out) { st.first_audio_ms = msec(t_start, clk::now()); first_out = false; }
                sink(buf.data(), buf.size() - hold);
            }
            tail.assign(buf.end() - hold, buf.end());
        } else {
            tail = buf;
        }
    };

    // decoder worker
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Chunk> q;
    bool done = false;
    std::exception_ptr werr;
    dec_->reset();
    auto decode_chunk = [&](Chunk& c) {
        std::vector<float> y((size_t)c.n * fs);
        dec_->decode(c.lat.data(), c.n, y.data());
        emit_piece(y);
    };
    std::thread worker;
    if (overlap) {
        worker = std::thread([&] {
            try {
                for (;;) {
                    Chunk c;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return !q.empty() || done; });
                        if (q.empty()) return;
                        c = std::move(q.front());
                        q.pop_front();
                    }
                    decode_chunk(c);
                }
            } catch (...) { werr = std::current_exception(); }
        });
    }
    auto submit = [&](Chunk&& c) {
        if (overlap) { { std::lock_guard<std::mutex> lk(mu); q.push_back(std::move(c)); } cv.notify_one(); }
        else decode_chunk(c);
    };

    std::exception_ptr lerr;
    try {
        Rng rng(p.seed);
        std::vector<float> noise(ld), cur(ld), prev(hp.latent_dim), bos(ld), eos(1);
        std::memcpy(bos.data(), w_->get("bos_latent")->data, ld * sizeof(float));
        Chunk pending;
        int sent = 0, cd = -1;
        const int ramp[2] = {std::max(1, p.first_chunk), std::min(2, p.chunk_frames)};
        lm_->reset();
        auto t_gen = clk::now();
        for (int t = 0; t < max_frames; t++) {
            if (p.noises) { for (int i = 0; i < ld; i++) noise[i] = p.noises[(size_t)t * ld + i]; }  // already scaled, like the ONNX runtime's `noises`
            else rng.normal(noise.data(), ld, stdv);
            auto a = clk::now();
            if (t == 0) { lm_->prefill(tokens, nt, voice, nv, bos.data(), noise.data(), cur.data(), eos.data()); st.prefill_ms = msec(a, clk::now()); }
            else lm_->step(prev.data(), noise.data(), cur.data(), eos.data());
            if (eos[0] > thr && cd < 0) { cd = countdown_len; st.eos = true; }
            if (cd > 0) cd--;
            if (cd == 0) break;  // the frame on which the countdown expires is not emitted
            pending.lat.insert(pending.lat.end(), cur.begin(), cur.end());
            pending.n++;
            st.frames++;
            if (pending.n >= (sent < 2 ? ramp[sent] : p.chunk_frames)) { submit(std::move(pending)); pending = Chunk(); sent++; }
            prev = cur;
        }
        st.generate_ms = msec(t_gen, clk::now());
        if (pending.n) submit(std::move(pending));
    } catch (...) { lerr = std::current_exception(); }
    auto t_wait = clk::now();
    if (overlap) { { std::lock_guard<std::mutex> lk(mu); done = true; } cv.notify_one(); worker.join(); }
    st.wait_ms = msec(t_wait, clk::now());
    if (lerr) std::rethrow_exception(lerr);
    if (werr) std::rethrow_exception(werr);
    if (st.frames >= 2 && !tail.empty()) {  // final fade-out of the held-back tail
        const int n = (int)tail.size();
        if (p.apply_fades && n > 1 && n <= hold) for (int i = 0; i < n; i++) tail[i] *= 0.5f * (1.f + std::cos(3.14159265358979f * i / (n - 1)));
        if (first_out) { st.first_audio_ms = msec(t_start, clk::now()); first_out = false; }
        sink(tail.data(), tail.size());
    }
    st.total_ms = msec(t_start, clk::now());
    st.audio_sec = (double)st.frames * fs / hp.sample_rate;
    st.rtf = st.audio_sec > 0 ? st.total_ms / 1000.0 / st.audio_sec : 0;
    st.ms_per_frame = st.frames ? st.generate_ms / st.frames : 0;
    return st;
}

std::vector<float> Engine::synthesize(const int32_t* tokens, int nt, const float* voice, int nv, const SynthParams& p, SynthStats* stats) {
    std::vector<float> out;
    SynthStats s = stream(tokens, nt, voice, nv, p, [&](const float* y, size_t n) { out.insert(out.end(), y, y + n); });
    if (s.frames < 2) out.clear();
    if (stats) *stats = s;
    return out;
}

}  // namespace dtts
