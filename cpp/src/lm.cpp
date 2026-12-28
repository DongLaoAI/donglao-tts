// Backbone + 1-step LSD flow head + EOS head, ggml graphs. Same maths as donglaotts_onnx/export.py (LMStep / LMStepFast).
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "dtts.h"
#ifdef DTTS_PROFILE
#include <chrono>
#include <cstdio>
#endif

namespace dtts {

static constexpr int MASK_PAD = 64;  // GGML_KQ_MASK_PAD

#ifdef DTTS_PROFILE
struct LmProf { double build = 0, alloc = 0, set = 0, compute = 0, get = 0; long calls = 0; ~LmProf() { if (calls) fprintf(stderr, "[lm prof] %ld calls: build %.3f alloc %.3f set %.3f compute %.3f get %.3f ms/call\n", calls, build / calls, alloc / calls, set / calls, compute / calls, get / calls); } };
static LmProf g_lp;
static double nowms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define LP(var, expr) do { double _t = nowms(); expr; g_lp.var += nowms() - _t; } while (0)
#else
#define LP(var, expr) expr
#endif

struct LayerW { ggml_tensor *an_w, *an_b, *qkv, *out, *fn_w, *fn_b, *up, *down; };
struct HeadW { ggml_tensor *ln_w, *ln_b, *m0_w, *m0_b, *m1_w, *m1_b, *ada_w, *ada_b, *spk_w; };

struct LM::Impl {
    const Weights& w;
    // tensor pointers resolved once (a by-name lookup walks the whole tensor list: ~250 of them per step were 10-15 % of a quantised step)
    std::vector<LayerW> layers;
    std::vector<HeadW> heads;
    ggml_tensor *in_proj, *audio_cond, *bos_before_voice, *voice_proj, *tok_embd, *out_norm_w, *out_norm_b, *eos_w, *eos_b;
    ggml_tensor *h_cond_w, *h_cond_b, *h_tcond, *h_in_w, *h_in_b, *h_fada_w, *h_fada_b, *h_flin_w, *h_flin_b;
    const HParams& hp;
    ggml_tensor *speaker_proj = nullptr, *h_fspk_w = nullptr;  // v2 only
    std::vector<float> spk;                                      // speaker embedding of the current utterance (v2)
    ggml_tensor *spk_end = nullptr, *voice_end = nullptr, *text_end = nullptr;  // prev_latent only, as the next lines
    ggml_tensor *p_cond_w = nullptr, *p_cond_b = nullptr, *p_ln_w = nullptr, *p_ln_b = nullptr, *p_q = nullptr, *p_kv = nullptr, *p_out = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_threadpool_t pool = nullptr;
    ggml_gallocr_t galloc = nullptr;       // one-frame steps (same graph every time)
    ggml_gallocr_t galloc_pre = nullptr;   // prefill graphs (a different shape: sharing one allocator re-plans at every switch)
    ggml_context* kv_ctx = nullptr;
    ggml_backend_buffer_t kv_buf = nullptr;
    std::vector<ggml_tensor*> k_cache, v_cache;
    int n_ctx = 0;
    KvType kvt;
    std::vector<uint8_t> arena;  // memory of the per-call graph context (tensor structs only: no_alloc)
    int poll;

    Impl(const Weights& w_, int n_threads, int n_ctx_max, KvType kv, int poll_) : w(w_), hp(w_.hp()), n_ctx(n_ctx_max), kvt(kv), poll(poll_) {
        for (int il = 0; il < hp.n_layers; il++) {
            const std::string p = "blk." + std::to_string(il) + ".";
            layers.push_back({w.get(p + "attn_norm.weight"), w.get(p + "attn_norm.bias"), w.get(p + "attn_qkv.weight"), w.get(p + "attn_out.weight"),
                              w.get(p + "ffn_norm.weight"), w.get(p + "ffn_norm.bias"), w.get(p + "ffn_up.weight"), w.get(p + "ffn_down.weight")});
        }
        for (int b = 0; b < hp.head_blocks; b++) {
            const std::string p = "head.blk." + std::to_string(b) + ".";
            heads.push_back({w.get(p + "ln.weight"), w.get(p + "ln.bias"), w.get(p + "mlp0.weight"), w.get(p + "mlp0.bias"), w.get(p + "mlp1.weight"), w.get(p + "mlp1.bias"),
                             w.get(p + "ada.weight"), w.get(p + "ada.bias"), hp.speaker_dim ? w.get(p + "spk.weight") : nullptr});
        }
        in_proj = w.get("in_proj.weight"); audio_cond = w.get("audio_cond"); bos_before_voice = w.get("bos_before_voice"); voice_proj = w.get("voice_proj.weight");
        tok_embd = w.get("tok_embd.weight"); out_norm_w = w.get("out_norm.weight"); out_norm_b = w.get("out_norm.bias"); eos_w = w.get("eos.weight"); eos_b = w.get("eos.bias");
        h_cond_w = w.get("head.cond_embed.weight"); h_cond_b = w.get("head.cond_embed.bias"); h_tcond = w.get("head.tcond");
        h_in_w = w.get("head.in_proj.weight"); h_in_b = w.get("head.in_proj.bias");
        h_fada_w = w.get("head.final.ada.weight"); h_fada_b = w.get("head.final.ada.bias"); h_flin_w = w.get("head.final.linear.weight"); h_flin_b = w.get("head.final.linear.bias");
        if (hp.speaker_dim) {
            speaker_proj = w.get("speaker_proj.weight");
            h_fspk_w = w.get("head.final.spk.weight");
            spk.resize(hp.speaker_dim);
        }
        if (hp.prev_latent) {
            spk_end = w.get("sep.spk_end"); voice_end = w.get("sep.voice_end"); text_end = w.get("sep.text_end");
            p_cond_w = w.get("head.prev.cond.weight"); p_cond_b = w.get("head.prev.cond.bias");
            p_ln_w = w.get("head.prev.ln.weight"); p_ln_b = w.get("head.prev.ln.bias");
            p_q = w.get("head.prev.q.weight"); p_kv = w.get("head.prev.kv.weight"); p_out = w.get("head.prev.out.weight");
        }
        ggml_cpu_init();
        backend = ggml_backend_cpu_init();
        set_threads(n_threads);
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        galloc_pre = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        ggml_init_params ip{ggml_tensor_overhead() * 2 * hp.n_layers + 1024, nullptr, true};
        kv_ctx = ggml_init(ip);
        const ggml_type ty = kv == KvType::F32 ? GGML_TYPE_F32 : GGML_TYPE_F16;
        for (int i = 0; i < hp.n_layers; i++) {
            k_cache.push_back(ggml_new_tensor_3d(kv_ctx, ty, hp.head_dim, n_ctx, hp.n_heads));
            v_cache.push_back(ggml_new_tensor_3d(kv_ctx, ty, hp.head_dim, n_ctx, hp.n_heads));
        }
        kv_buf = ggml_backend_alloc_ctx_tensors(kv_ctx, backend);
        arena.resize(ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false) + (1 << 16));
    }
    ~Impl() {
        ggml_gallocr_free(galloc);
        ggml_gallocr_free(galloc_pre);
        ggml_backend_buffer_free(kv_buf);
        ggml_free(kv_ctx);
        if (pool) ggml_threadpool_free(pool);
        ggml_backend_free(backend);
    }
    void set_threads(int n) {
        if (pool) { ggml_threadpool_free(pool); pool = nullptr; }
        if (n > 1) {
            ggml_threadpool_params tp = ggml_threadpool_params_default(n);
            tp.poll = poll;
            pool = ggml_threadpool_new(&tp);
            ggml_backend_cpu_set_threadpool(backend, pool);
        } else {
            ggml_backend_cpu_set_threadpool(backend, nullptr);
        }
        ggml_backend_cpu_set_n_threads(backend, n);
    }

    // helpers ---------------------------------------------------------------------------------------------------------------------
    static ggml_tensor* layer_norm(ggml_context* c, ggml_tensor* x, ggml_tensor* g, ggml_tensor* b, float eps) {
        x = ggml_norm(c, x, eps);
        if (g) x = ggml_mul(c, x, g);
        if (b) x = ggml_add(c, x, b);
        return x;
    }
    // y = W x + b  (W: GGUF [in, out])
    static ggml_tensor* linear(ggml_context* c, ggml_tensor* W, ggml_tensor* b, ggml_tensor* x) {
        x = ggml_mul_mat(c, W, x);
        return b ? ggml_add(c, x, b) : x;
    }

    // One call: x = [prefix embeddings | latent embedding] (nt/nv > 0 only for the prefill) through the backbone, then head + EOS.
    void run(int pos0, const int32_t* tokens, int nt, const float* voice, int nv, const float* latent, const float* noise, float* latent_out, float* eos_out) {
        const int d = hp.d_model, H = hp.n_heads, D = hp.head_dim, L = hp.n_layers, ld = hp.latent_dim;
        const bool prefill = nt > 0 || nv > 0;
        const int n_spk = hp.speaker_dim ? 1 : 0;  // v2: one speaker token between bos and the prompt
        const int n_prefix = prefill ? 1 + n_spk * (hp.prev_latent ? 3 : 1) + nv + hp.text_tokens(nt) : 0;  // v5: + separators
        const int T = n_prefix + 1;  // + the latent token
        const int n_kv = pos0 + T;
        if (n_kv > n_ctx) throw std::runtime_error("context window exceeded");
#ifdef DTTS_PROFILE
        double _tb = nowms(); g_lp.calls++;
#endif
        ggml_init_params ip{arena.size(), arena.data(), true};
        ggml_context* c = ggml_init(ip);
        ggml_cgraph* gf = ggml_new_graph_custom(c, 4096, false);

        ggml_tensor* t_latent = ggml_new_tensor_2d(c, GGML_TYPE_F32, ld, 1); ggml_set_input(t_latent);
        ggml_tensor* t_noise = ggml_new_tensor_2d(c, GGML_TYPE_F32, ld, 1); ggml_set_input(t_noise);
        ggml_tensor* t_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, T); ggml_set_input(t_pos);
        ggml_tensor *t_tok = nullptr, *t_voice = nullptr, *t_mask = nullptr, *t_spk = nullptr;
        if (hp.speaker_dim) { t_spk = ggml_new_tensor_2d(c, GGML_TYPE_F32, hp.speaker_dim, 1); ggml_set_input(t_spk); }

        ggml_tensor* x = linear(c, in_proj, nullptr, t_latent);
        x = ggml_add(c, x, audio_cond);  // [d, 1]
        if (prefill) {
            ggml_tensor* bos = ggml_reshape_2d(c, bos_before_voice, d, 1);
            ggml_tensor* pre = bos;
            auto token = [&](ggml_tensor* e) { pre = ggml_concat(c, pre, ggml_reshape_2d(c, e, d, 1), 1); };
            if (t_spk) pre = ggml_concat(c, pre, ggml_mul_mat(c, speaker_proj, t_spk), 1);
            if (t_spk && spk_end) token(spk_end);
            if (nv > 0) {
                t_voice = ggml_new_tensor_2d(c, GGML_TYPE_F32, ld, nv); ggml_set_input(t_voice);
                pre = ggml_concat(c, pre, ggml_mul_mat(c, voice_proj, t_voice), 1);
            }
            if (t_spk && voice_end) token(voice_end);
            if (nt > 0) {
                t_tok = ggml_new_tensor_1d(c, GGML_TYPE_I32, nt); ggml_set_input(t_tok);
                pre = ggml_concat(c, pre, ggml_get_rows(c, tok_embd, t_tok), 1);
                if (text_end) token(text_end);
            }
            x = ggml_concat(c, pre, x, 1);  // [d, T]
        }
        if (T > 1) {
            t_mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_kv, GGML_PAD(T, MASK_PAD)); ggml_set_input(t_mask);
        }

        for (int il = 0; il < L; il++) {
            const LayerW& LW = layers[il];
            ggml_tensor* h = layer_norm(c, x, LW.an_w, LW.an_b, 1e-5f);
            ggml_tensor* qkv = ggml_mul_mat(c, LW.qkv, h);  // [3d, T]
            const size_t es = ggml_element_size(qkv);
            ggml_tensor* q = ggml_view_3d(c, qkv, D, H, T, D * es, qkv->nb[1], 0);
            ggml_tensor* k = ggml_view_3d(c, qkv, D, H, T, D * es, qkv->nb[1], d * es);
            ggml_tensor* v = ggml_view_3d(c, qkv, D, H, T, D * es, qkv->nb[1], 2 * d * es);
            q = ggml_rope_ext(c, q, t_pos, nullptr, D, GGML_ROPE_TYPE_NORMAL, 0, hp.rope_max_period, 1.f, 0.f, 1.f, 32.f, 1.f);
            k = ggml_rope_ext(c, k, t_pos, nullptr, D, GGML_ROPE_TYPE_NORMAL, 0, hp.rope_max_period, 1.f, 0.f, 1.f, 32.f, 1.f);
            ggml_tensor* kc = k_cache[il];
            ggml_tensor* vc = v_cache[il];
            const size_t ks = ggml_element_size(kc);
            ggml_tensor* k_dst = ggml_view_3d(c, kc, D, T, H, kc->nb[1], kc->nb[2], (size_t)pos0 * kc->nb[1]);
            ggml_tensor* v_dst = ggml_view_3d(c, vc, D, T, H, vc->nb[1], vc->nb[2], (size_t)pos0 * vc->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(c, ggml_permute(c, k, 0, 2, 1, 3), k_dst));
            ggml_build_forward_expand(gf, ggml_cpy(c, ggml_permute(c, v, 0, 2, 1, 3), v_dst));
            (void)ks;
            ggml_tensor* K = ggml_view_3d(c, kc, D, n_kv, H, kc->nb[1], kc->nb[2], 0);
            ggml_tensor* V = ggml_view_3d(c, vc, D, n_kv, H, vc->nb[1], vc->nb[2], 0);
            ggml_tensor* Q = ggml_permute(c, q, 0, 2, 1, 3);  // [D, T, H]
            ggml_tensor* att = ggml_flash_attn_ext(c, Q, K, V, t_mask, 1.0f, 0.0f, 0.0f);  // 1/sqrt(D) is folded into the q weights
            att = ggml_reshape_2d(c, att, d, T);
            x = ggml_add(c, x, ggml_mul_mat(c, LW.out, att));
            h = layer_norm(c, x, LW.fn_w, LW.fn_b, 1e-5f);
            h = ggml_mul_mat(c, LW.up, h);
            h = ggml_gelu_erf(c, h);
            x = ggml_add(c, x, ggml_mul_mat(c, LW.down, h));
        }
        ggml_tensor* last = T > 1 ? ggml_view_2d(c, x, d, 1, x->nb[1], (size_t)(T - 1) * x->nb[1]) : x;
        ggml_tensor* z = layer_norm(c, last, out_norm_w, out_norm_b, 1e-5f);  // [d, 1]
        ggml_tensor* eos = linear(c, ggml_reshape_2d(c, eos_w, d, 1), eos_b, z);  // [1, 1]
        // flow head, 1 LSD step: out = noise + v(0, 1, noise), the time condition is the constant head.tcond
        ggml_tensor* cnd = ggml_add(c, linear(c, h_cond_w, h_cond_b, z), h_tcond);
        ggml_tensor* y = ggml_silu(c, cnd);
        ggml_tensor* hh = linear(c, h_in_w, h_in_b, t_noise);  // [d, 1]
        ggml_tensor* t_prev = nullptr;
        if (hp.prev_latent) {  // self-attention over [condition, previous frame, noisy frame]; only the noisy frame's output
            t_prev = ggml_new_tensor_2d(c, GGML_TYPE_F32, ld, 1); ggml_set_input(t_prev);
            const int HN = d / 8;  // the head fusion always has 8 heads
            ggml_tensor* tok = ggml_concat(c, ggml_concat(c, cnd, linear(c, p_cond_w, p_cond_b, t_prev), 1), hh, 1);  // [d, 3]
            tok = ggml_cont(c, layer_norm(c, tok, p_ln_w, p_ln_b, 1e-6f));
            ggml_tensor* last_tok = ggml_view_2d(c, tok, d, 1, tok->nb[1], 2 * tok->nb[1]);
            ggml_tensor* q = ggml_mul_mat(c, p_q, last_tok);  // [d, 1]
            ggml_tensor* kv = ggml_mul_mat(c, p_kv, tok);     // [2d, 3]
            const size_t es = ggml_element_size(kv);
            ggml_tensor* k = ggml_cont(c, ggml_view_2d(c, kv, d, 3, kv->nb[1], 0));
            ggml_tensor* v = ggml_cont(c, ggml_view_2d(c, kv, d, 3, kv->nb[1], d * es));
            q = ggml_reshape_3d(c, q, HN, 1, 8);                                                        // [hd, 1, H]
            k = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, k, HN, 8, 3), 0, 2, 1, 3));             // [hd, 3, H]
            v = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, v, HN, 8, 3), 1, 2, 0, 3));             // [3, hd, H]
            ggml_tensor* att = ggml_soft_max(c, ggml_scale(c, ggml_mul_mat(c, k, q), 1.0f / std::sqrt((float)HN)));  // [3, 1, H]
            ggml_tensor* o = ggml_reshape_2d(c, ggml_cont(c, ggml_mul_mat(c, v, att)), d, 1);
            hh = ggml_add(c, hh, ggml_mul_mat(c, p_out, o));
        }
        const size_t fs = sizeof(float);
        for (int b = 0; b < hp.head_blocks; b++) {
            const HeadW& HW = heads[b];
            ggml_tensor* mod = linear(c, HW.ada_w, HW.ada_b, y);  // [3d, 1]
            if (t_spk) mod = ggml_add(c, mod, ggml_mul_mat(c, HW.spk_w, t_spk));
            ggml_tensor* shift = ggml_view_1d(c, mod, d, 0);
            ggml_tensor* scale = ggml_view_1d(c, mod, d, d * fs);
            ggml_tensor* gate = ggml_view_1d(c, mod, d, 2 * d * fs);
            ggml_tensor* n = layer_norm(c, hh, HW.ln_w, HW.ln_b, 1e-6f);
            n = ggml_add(c, ggml_add(c, n, ggml_mul(c, n, scale)), shift);  // x * (1 + scale) + shift
            n = linear(c, HW.m0_w, HW.m0_b, n);
            n = ggml_silu(c, n);
            n = linear(c, HW.m1_w, HW.m1_b, n);
            hh = ggml_add(c, hh, ggml_mul(c, gate, n));
        }
        ggml_tensor* mod = linear(c, h_fada_w, h_fada_b, y);  // [2d, 1]
        if (t_spk) mod = ggml_add(c, mod, ggml_mul_mat(c, h_fspk_w, t_spk));
        ggml_tensor* shift = ggml_view_1d(c, mod, d, 0);
        ggml_tensor* scale = ggml_view_1d(c, mod, d, d * fs);
        ggml_tensor* n = layer_norm(c, hh, nullptr, nullptr, 1e-6f);
        n = ggml_add(c, ggml_add(c, n, ggml_mul(c, n, scale)), shift);
        ggml_tensor* out = ggml_add(c, t_noise, linear(c, h_flin_w, h_flin_b, n));  // [ld, 1]
        ggml_set_output(out);
        ggml_set_output(eos);
        ggml_build_forward_expand(gf, out);
        ggml_build_forward_expand(gf, eos);

#ifdef DTTS_PROFILE
        g_lp.build += nowms() - _tb;
#endif
        bool ok_alloc = false;
        LP(alloc, ok_alloc = ggml_gallocr_alloc_graph(prefill ? galloc_pre : galloc, gf));
        if (!ok_alloc) throw std::runtime_error("graph allocation failed");
        ggml_backend_tensor_set(t_latent, latent, 0, ld * sizeof(float));
        ggml_backend_tensor_set(t_noise, noise, 0, ld * sizeof(float));
        if (t_prev) {  // the previous frame is the latent input; none before the first frame
            const std::vector<float> zero(ld, 0.f);
            ggml_backend_tensor_set(t_prev, prefill ? zero.data() : latent, 0, ld * sizeof(float));
        }
        std::vector<int32_t> pos(T);
        for (int i = 0; i < T; i++) pos[i] = pos0 + i;
        ggml_backend_tensor_set(t_pos, pos.data(), 0, T * sizeof(int32_t));
        if (t_tok) ggml_backend_tensor_set(t_tok, tokens, 0, nt * sizeof(int32_t));
        if (t_spk) ggml_backend_tensor_set(t_spk, spk.data(), 0, spk.size() * sizeof(float));
        if (t_voice) ggml_backend_tensor_set(t_voice, voice, 0, (size_t)nv * ld * sizeof(float));
        if (t_mask) {
            std::vector<ggml_fp16_t> m((size_t)n_kv * GGML_PAD(T, MASK_PAD), ggml_fp32_to_fp16(-INFINITY));
            const ggml_fp16_t zero = ggml_fp32_to_fp16(0.f);
            for (int i = 0; i < T; i++) for (int j = 0; j <= pos0 + i; j++) m[(size_t)i * n_kv + j] = zero;
            ggml_backend_tensor_set(t_mask, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
        }
        ggml_status stt = GGML_STATUS_SUCCESS;
        LP(compute, stt = ggml_backend_graph_compute(backend, gf));
        if (stt != GGML_STATUS_SUCCESS) throw std::runtime_error("graph compute failed");
        ggml_backend_tensor_get(out, latent_out, 0, ld * sizeof(float));
        ggml_backend_tensor_get(eos, eos_out, 0, sizeof(float));
        ggml_free(c);
    }
};

LM::LM(const Weights& w, int n_threads, int n_ctx_max, KvType kv, int poll) : p_(new Impl(w, n_threads, n_ctx_max, kv, poll)) {}
LM::~LM() = default;
void LM::set_threads(int n) { p_->set_threads(n); }
void LM::prefill(const int32_t* tokens, int nt, const float* voice, int nv, const float* latent, const float* noise, float* latent_out, float* eos_out) {
    if (nt <= 0 && nv <= 0) throw std::runtime_error("prefill needs tokens or a voice");
    const HParams& hp = p_->hp;
    const int tokens_voice = hp.voice_tokens(nv);
    if (hp.speaker_dim) {  // v2: split the voice into speaker embedding and prompt latents
        hp.check_voice(voice, nv);
        p_->spk.assign(voice, voice + hp.speaker_dim);
        voice += hp.speaker_dim;
        nv -= hp.speaker_rows();
    }
    p_->run(0, tokens, nt, voice, nv, latent, noise, latent_out, eos_out);
    pos_ = 1 + tokens_voice + hp.text_tokens(nt) + 1;
}
void LM::step(const float* latent, const float* noise, float* latent_out, float* eos_out) {
    if (pos_ == 0) throw std::runtime_error("step before prefill");
    p_->run(pos_, nullptr, 0, nullptr, 0, latent, noise, latent_out, eos_out);
    pos_ += 1;
}

}  // namespace dtts
