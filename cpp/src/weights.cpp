#include "dtts.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace dtts {

static uint32_t kv_u32(const gguf_context* g, const char* k) {
    int64_t i = gguf_find_key(g, k);
    if (i < 0) throw std::runtime_error(std::string("missing GGUF key ") + k);
    return gguf_get_val_u32(g, i);
}
static float kv_f32(const gguf_context* g, const char* k) {
    int64_t i = gguf_find_key(g, k);
    if (i < 0) throw std::runtime_error(std::string("missing GGUF key ") + k);
    return gguf_get_val_f32(g, i);
}

static void quiet_log(enum ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);  // ggml's DEBUG/INFO chatter (graph re-planning, backend info) is dropped; DTTS_LOG=1 restores it
}

Weights::Weights(const std::string& path, bool use_mmap) {
    if (!getenv("DTTS_LOG")) ggml_log_set(quiet_log, nullptr);
    gguf_init_params ip{/*no_alloc=*/true, &ctx_};
    g_ = gguf_init_from_file(path.c_str(), ip);
    if (!g_) throw std::runtime_error("cannot read GGUF: " + path);
    const size_t data_off = gguf_get_data_offset(g_);
#if !defined(_WIN32)
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat st;
    fstat(fd, &st);
    map_size_ = (size_t)st.st_size;
    if (use_mmap) {
        void* m = mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m != MAP_FAILED) { map_ = m; mmapped_ = true; }
    }
    if (!map_) {  // fallback: read into an aligned buffer
        if (posix_memalign(&map_, 4096, map_size_)) throw std::runtime_error("out of memory");
        size_t got = 0;
        while (got < map_size_) { ssize_t r = pread(fd, (char*)map_ + got, map_size_ - got, got); if (r <= 0) throw std::runtime_error("read error"); got += (size_t)r; }
    }
    close(fd);
#else
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    fseek(f, 0, SEEK_END); map_size_ = (size_t)_ftelli64(f); fseek(f, 0, SEEK_SET);
    map_ = _aligned_malloc(map_size_, 4096);
    if (fread(map_, 1, map_size_, f) != map_size_) throw std::runtime_error("read error");
    fclose(f);
#endif
    buf_ = ggml_backend_cpu_buffer_from_ptr(map_, map_size_);
    ggml_backend_buffer_set_usage(buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const int64_t n = gguf_get_n_tensors(g_);
    for (int64_t i = 0; i < n; i++) {
        ggml_tensor* t = ggml_get_tensor(ctx_, gguf_get_tensor_name(g_, i));
        ggml_backend_tensor_alloc(buf_, t, (char*)map_ + data_off + gguf_get_tensor_offset(g_, i));
    }
    HParams& h = hp_;
    h.sample_rate = kv_u32(g_, "donglaotts.sample_rate");
    h.frame_size = kv_u32(g_, "donglaotts.frame_size");
    h.latent_dim = kv_u32(g_, "donglaotts.latent_dim");
    h.d_model = kv_u32(g_, "donglaotts.d_model");
    h.n_layers = kv_u32(g_, "donglaotts.n_layers");
    h.n_heads = kv_u32(g_, "donglaotts.n_heads");
    h.head_dim = kv_u32(g_, "donglaotts.head_dim");
    h.ffn_dim = kv_u32(g_, "donglaotts.ffn_dim");
    h.head_blocks = kv_u32(g_, "donglaotts.head_blocks");
    h.max_voice_prompt_frames = kv_u32(g_, "donglaotts.max_voice_prompt_frames");
    h.eos_countdown = kv_u32(g_, "donglaotts.eos_countdown");
    if (gguf_find_key(g_, "donglaotts.speaker_dim") >= 0) h.speaker_dim = kv_u32(g_, "donglaotts.speaker_dim");  // v2
    if (gguf_find_key(g_, "donglaotts.prev_latent") >= 0) h.prev_latent = kv_u32(g_, "donglaotts.prev_latent") != 0;
    h.frame_rate = kv_f32(g_, "donglaotts.frame_rate");
    h.temp = kv_f32(g_, "donglaotts.temp");
    h.eos_threshold = kv_f32(g_, "donglaotts.eos_threshold");
    h.max_sec = kv_f32(g_, "donglaotts.max_sec");
    h.fade_in_ms = kv_f32(g_, "donglaotts.fade_in_ms");
    h.fade_out_ms = kv_f32(g_, "donglaotts.fade_out_ms");
    h.rope_max_period = kv_f32(g_, "donglaotts.rope_max_period");
    int64_t kv = gguf_find_key(g_, "donglaotts.vocab");
    if (kv >= 0) for (size_t i = 0; i < gguf_get_arr_n(g_, kv); i++) h.vocab.emplace_back(gguf_get_arr_str(g_, kv, i));
    kv = gguf_find_key(g_, "donglaotts.decoder_states");
    if (kv >= 0) { const int32_t* a = (const int32_t*)gguf_get_arr_data(g_, kv); h.decoder_states.assign(a, a + gguf_get_arr_n(g_, kv)); }
}

Weights::~Weights() {
    if (buf_) ggml_backend_buffer_free(buf_);
    if (ctx_) ggml_free(ctx_);
    if (g_) gguf_free(g_);
#if !defined(_WIN32)
    if (mmapped_) munmap(map_, map_size_); else free(map_);
#else
    _aligned_free(map_);
#endif
}

ggml_tensor* Weights::find(const std::string& name) const { return ggml_get_tensor(ctx_, name.c_str()); }
ggml_tensor* Weights::get(const std::string& name) const {
    ggml_tensor* t = find(name);
    if (!t) throw std::runtime_error("missing tensor " + name);
    return t;
}

}  // namespace dtts
