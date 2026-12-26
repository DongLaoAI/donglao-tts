#include "dtts_c.h"

#include <cmath>
#include <cstring>
#include <exception>
#include <string>

#include "dtts.h"

struct dtts_engine {
    dtts::Engine eng;
    std::string err;
    dtts_engine(const std::string& p, const dtts::EngineOptions& o) : eng(p, o) {}
};

static thread_local std::string g_err;

extern "C" {

dtts_options dtts_default_options(void) { return dtts_options{2, 2, 0, 0, 1024, 1}; }
dtts_params dtts_default_params(void) { return dtts_params{-1.f, NAN, -1.f, -1, 0, 4, 1, 1}; }

dtts_engine* dtts_create(const char* path, const dtts_options* opt) {
    try {
        dtts_options o = opt ? *opt : dtts_default_options();
        dtts::EngineOptions eo;
        eo.lm_threads = o.lm_threads > 0 ? o.lm_threads : 2;
        eo.dec_threads = o.dec_threads > 0 ? o.dec_threads : 2;
        eo.kv = o.kv_f16 ? dtts::KvType::F16 : dtts::KvType::F32;
        eo.poll = o.poll;
        eo.n_ctx = o.n_ctx > 0 ? o.n_ctx : 1024;
        eo.mmap = o.use_mmap != 0;
        return new dtts_engine(path, eo);
    } catch (const std::exception& ex) { g_err = ex.what(); return nullptr; }
}
void dtts_free(dtts_engine* e) { delete e; }
const char* dtts_last_error(const dtts_engine* e) { return e ? e->err.c_str() : g_err.c_str(); }
int dtts_sample_rate(const dtts_engine* e) { return e->eng.hp().sample_rate; }
int dtts_frame_size(const dtts_engine* e) { return e->eng.hp().frame_size; }
int dtts_voice_dim(const dtts_engine* e) { return e->eng.hp().latent_dim; }
int dtts_max_voice_frames(const dtts_engine* e) { return e->eng.hp().max_voice_prompt_frames + e->eng.hp().speaker_rows(); }
int dtts_speaker_dim(const dtts_engine* e) { return e->eng.hp().speaker_dim; }

int dtts_ids_from_phonemes(const dtts_engine* e, const char* utf8, int32_t* out, int cap, int* dropped) {
    try {
        auto ids = e->eng.ids_from_phonemes(utf8 ? utf8 : "", dropped);
        const int n = (int)ids.size();
        if (out) std::memcpy(out, ids.data(), sizeof(int32_t) * (size_t)std::min(n, cap));
        return n;
    } catch (const std::exception& ex) { g_err = ex.what(); return -1; }
}

namespace {
struct Stop {};
}

int dtts_stream(dtts_engine* e, const int32_t* ids, int n_ids, const float* voice, int nv, const dtts_params* p, dtts_audio_cb cb, void* user, dtts_stats* stats) {
    try {
        dtts_params q = p ? *p : dtts_default_params();
        dtts::SynthParams sp;
        sp.temp = q.temp; sp.eos_threshold = q.eos_threshold; sp.max_sec = q.max_sec; sp.eos_countdown = q.eos_countdown;
        sp.seed = q.seed; sp.chunk_frames = q.chunk_frames > 0 ? q.chunk_frames : 4; sp.first_chunk = q.first_chunk > 0 ? q.first_chunk : 1; sp.overlap = q.overlap != 0;
        if (nv > dtts_max_voice_frames(e)) nv = dtts_max_voice_frames(e);
        bool stopped = false;
        dtts::SynthStats st = e->eng.stream(ids, n_ids, voice, nv, sp, [&](const float* y, size_t n) {
            if (!stopped && cb && cb(y, n, user) != 0) stopped = true;  // later pieces are dropped; the (short) generation still finishes
        });
        if (stats) *stats = dtts_stats{st.frames, st.eos ? 1 : 0, st.prefill_ms, st.generate_ms, st.wait_ms, st.total_ms, st.first_audio_ms, st.audio_sec, st.rtf};
        e->err.clear();
        return 0;
    } catch (const std::exception& ex) { e->err = ex.what(); g_err = e->err; return -1; }
}

}  // extern "C"
