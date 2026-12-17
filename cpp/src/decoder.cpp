// Stateful causal streaming decoder (donglaodec): normalised latents [T,64] -> T*1920 samples, exact in chunks.
//   dw7(64) -> 1x1(64->768) -> 4 x [Snake, ConvT(k=2s, polyphase), 3 x ResUnit(Snake, dw7 dilated, Snake, 1x1)] -> Snake -> conv7(48->1) -> tanh
// Activations are [C, T] with the channel index fastest (ggml ne0 = C). GEMMs (1x1 convs, the two polyphase taps of every ConvT) are ggml
// mul_mat; Snake / depthwise / overlap-add are custom ops below that keep their causal state in persistent tensors.
// Threads: every custom op splits by CHANNEL (or row) range, so each thread reads and writes only its own slice of the state: no races.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <vector>

#include "dtts.h"
#include "fastmath.h"

#ifdef DTTS_PROFILE
#include <chrono>
#include <cstdio>
#endif

namespace dtts {
namespace {

#ifdef DTTS_PROFILE
struct Prof { double ms[8] = {0}; const char* names[8] = {"snake", "dw(+snakes)", "convt", "res/bias", "final", "", "", ""}; ~Prof() { for (int i = 0; i < 5; i++) fprintf(stderr, "[prof] %-12s %9.1f ms total (thread 0)\n", names[i], ms[i]); } };
static Prof g_prof;
struct Tm { int k; bool on; std::chrono::steady_clock::time_point t0; Tm(int k_, int ith) : k(k_), on(ith == 0), t0(std::chrono::steady_clock::now()) {} ~Tm() { if (on) g_prof.ms[k] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); } };
#define PROF(k) Tm _tm(k, ith)
#else
#define PROF(k)
#endif

struct Snk { const float* alpha; const float* inv; };  // x + inv * sin(alpha x)^2 , inv = 1/(alpha + 1e-9) (as in donglaodec.vae._snake)

DTTS_MULTIVERSION
static void snake_rows(float* __restrict y, const float* __restrict x, const float* __restrict a, const float* __restrict inv, int n) {
    int c = 0;
    for (; c + 16 <= n; c += 16) st16(y + c, snake16(ld16(x + c), ld16(a + c), ld16(inv + c)));
    for (; c < n; c++) { const float s = fast_sin(a[c] * x[c]); y[c] = x[c] + inv[c] * s * s; }
}

static inline void split(int total, int ith, int nth, int unit, int& b, int& e) {  // [b, e) of `total`, in multiples of `unit`
    const int blocks = (total + unit - 1) / unit;
    const int per = (blocks + nth - 1) / nth;
    b = std::min(total, ith * per * unit);
    e = std::min(total, (ith + 1) * per * unit);
}

// ---- Snake on [C, T]
struct SnakeP { Snk s; int C; };
static void op_snake(ggml_tensor* dst, int ith, int nth, void* ud) {
    PROF(0);
    const SnakeP* p = (const SnakeP*)ud;
    const ggml_tensor* x = dst->src[0];
    const int C = p->C, T = (int)x->ne[1];
    const float* xd = (const float*)x->data;
    float* yd = (float*)dst->data;
    for (int t = ith; t < T; t += nth) snake_rows(yd + (size_t)t * C, xd + (size_t)t * C, p->s.alpha, p->s.inv, C);
}

// ---- depthwise causal conv k=7 (dilation d), optionally wrapped by Snake before and after:  y = [Snake2]( dw( [Snake1](x) ) )
// state = the last 6d CONV INPUTS (post Snake1) of the previous call, [C, 6d].
struct DwP { int C, d; bool snake_in, snake_out, norm_in; Snk s1, s2; const float* w; /* [7][C] */ const float* bias; const float* mean; const float* stdv; };
DTTS_MULTIVERSION
static void dw_range(const DwP* p, const float* x, float* state, float* y, int T, int c0, int c1) {
    const int C = p->C, d = p->d, pad = 6 * d, cw = c1 - c0;
    if (C % 16 || cw % 16) throw std::runtime_error("depthwise op needs channel counts that are multiples of 16");
    thread_local std::vector<float> S;
    S.resize((size_t)(pad + T) * cw);
    for (int i = 0; i < pad; i++) std::memcpy(&S[(size_t)i * cw], state + (size_t)i * C + c0, cw * sizeof(float));
    for (int t = 0; t < T; t++) {
        float* row = &S[(size_t)(pad + t) * cw];
        const float* xr = x + (size_t)t * C + c0;
        if (p->norm_in) { for (int c = 0; c < cw; c++) row[c] = xr[c] * p->stdv[c0 + c] + p->mean[c0 + c]; }
        else if (p->snake_in) snake_rows(row, xr, p->s1.alpha + c0, p->s1.inv + c0, cw);
        else std::memcpy(row, xr, cw * sizeof(float));
    }
    // 16 channels at a time (C and the thread split are multiples of 16): accumulator and the 7 taps live in vector registers over the whole time loop
    for (int cb = 0; cb < cw; cb += 16) {
        v16f wk[7], bi = ld16(p->bias + c0 + cb), a2{}, i2{};
        for (int k = 0; k < 7; k++) wk[k] = ld16(p->w + (size_t)k * C + c0 + cb);
        if (p->snake_out) { a2 = ld16(p->s2.alpha + c0 + cb); i2 = ld16(p->s2.inv + c0 + cb); }
        for (int t = 0; t < T; t++) {
            v16f acc = bi;
            for (int k = 0; k < 7; k++) acc += wk[k] * ld16(&S[(size_t)(t + k * d) * cw + cb]);
            st16(y + (size_t)t * C + c0 + cb, p->snake_out ? snake16(acc, a2, i2) : acc);
        }
    }
    for (int i = 0; i < pad; i++) std::memcpy(state + (size_t)i * C + c0, &S[(size_t)(T + i) * cw], cw * sizeof(float));
}
static void op_dw(ggml_tensor* dst, int ith, int nth, void* ud) {
    PROF(1);
    const DwP* p = (const DwP*)ud;
    const ggml_tensor* x = dst->src[0];
    ggml_tensor* st = dst->src[1];
    int c0, c1;
    split(p->C, ith, nth, 16, c0, c1);
    if (c0 < c1) dw_range(p, (const float*)x->data, (float*)st->data, (float*)dst->data, (int)x->ne[1], c0, c1);
}

// ---- ConvTranspose overlap-add. Y = [2M, T] (rows [0,M): tap on x[t] that is emitted at t+1 -> state; rows [M,2M): tap emitted now), M = cout*s
// out[ch, t*s + r] = Y[M + ch*s + r, t] + prev[ch*s + r] + bias[ch],  prev = state (t = 0) or Y[ch*s + r, t-1]
struct ConvTP { int cout, s; const float* bias; };
static void op_convt(ggml_tensor* dst, int ith, int nth, void* ud) {
    PROF(2);
    const ConvTP* p = (const ConvTP*)ud;
    const ggml_tensor* Y = dst->src[0];
    ggml_tensor* st = dst->src[1];
    const int M = p->cout * p->s, T = (int)Y->ne[1], s = p->s, cout = p->cout;
    int j0, j1;
    split(M, ith, nth, 1, j0, j1);
    const float* yd = (const float*)Y->data;
    float* sd = (float*)st->data;
    float* od = (float*)dst->data;
    for (int j = j0; j < j1; j++) {
        const int ch = j / s, r = j % s;
        float prev = sd[j];
        const float b = p->bias[ch];
        for (int t = 0; t < T; t++) {
            const float* yr = yd + (size_t)t * 2 * M;
            od[((size_t)t * s + r) * cout + ch] = yr[M + j] + prev + b;
            prev = yr[j];
        }
        sd[j] = prev;
    }
}

// ---- out = x + (mm + bias)  (1x1 conv output with bias and the residual in one pass), rows split
struct ResP { int C; const float* bias; };
static void op_res(ggml_tensor* dst, int ith, int nth, void* ud) {
    PROF(3);
    const ResP* p = (const ResP*)ud;
    const ggml_tensor* x = dst->src[0];
    const ggml_tensor* mm = dst->src[1];
    const int C = p->C, T = (int)x->ne[1];
    for (int t = ith; t < T; t += nth) {
        const float* xr = (const float*)x->data + (size_t)t * C;
        const float* mr = (const float*)mm->data + (size_t)t * C;
        float* yr = (float*)dst->data + (size_t)t * C;
        for (int c = 0; c < C; c++) yr[c] = xr[c] + (mr[c] + p->bias[c]);
    }
}
// ---- out = mm + bias
static void op_bias(ggml_tensor* dst, int ith, int nth, void* ud) {
    PROF(3);
    const ResP* p = (const ResP*)ud;
    const ggml_tensor* mm = dst->src[0];
    const int C = p->C, T = (int)mm->ne[1];
    for (int t = ith; t < T; t += nth) {
        const float* mr = (const float*)mm->data + (size_t)t * C;
        float* yr = (float*)dst->data + (size_t)t * C;
        for (int c = 0; c < C; c++) yr[c] = mr[c] + p->bias[c];
    }
}

// ---- Snake(48) -> conv k=7 (48 -> 1, causal) -> tanh. state [48, 12]: two slots of 6 post-Snake rows, read slot `parity`, write the other.
struct FinalP { int C; Snk s; const float* w; /* [7][48] */ float bias; int parity; };
DTTS_MULTIVERSION
static void final_range(const FinalP* p, const float* x, const float* old_slot, float* new_slot, float* y, int T, int t0, int t1) {
    const int C = p->C;
    const int n = t1 - t0;
    thread_local std::vector<float> S;
    S.resize((size_t)(n + 6) * C);
    for (int i = 0; i < n + 6; i++) {  // row i = time t0 - 6 + i
        const int tau = t0 - 6 + i;
        float* row = &S[(size_t)i * C];
        if (tau < 0) std::memcpy(row, old_slot + (size_t)(tau + 6) * C, C * sizeof(float));
        else snake_rows(row, x + (size_t)tau * C, p->s.alpha, p->s.inv, C);
    }
    for (int t = 0; t < n; t++) {
        const float* sr = &S[(size_t)t * C];  // rows t .. t+6 contiguous = the 7 taps
        float acc = p->bias;
        for (int i = 0; i < 7 * C; i++) acc += p->w[i] * sr[i];
        y[t0 + t] = std::tanh(acc);
    }
}
static void op_final(ggml_tensor* dst, int ith, int nth, void* ud) {
    PROF(4);
    const FinalP* p = (const FinalP*)ud;
    const ggml_tensor* x = dst->src[0];
    ggml_tensor* st = dst->src[1];
    const int C = p->C, T = (int)x->ne[1];
    float* sd = (float*)st->data;
    const float* old_slot = sd + (size_t)p->parity * 6 * C;
    float* new_slot = sd + (size_t)(1 - p->parity) * 6 * C;
    int t0, t1;
    split(T, ith, nth, 1, t0, t1);
    if (t0 < t1) final_range(p, (const float*)x->data, old_slot, new_slot, (float*)dst->data, T, t0, t1);
    if (ith == 0) {  // new state: post-Snake rows of times T-6 .. T-1
        for (int i = 0; i < 6; i++) {
            const int tau = T - 6 + i;
            float* row = new_slot + (size_t)i * C;
            if (tau < 0) std::memcpy(row, old_slot + (size_t)(tau + 6) * C, C * sizeof(float));
            else snake_rows(row, (const float*)x->data + (size_t)tau * C, p->s.alpha, p->s.inv, C);
        }
    }
}

}  // namespace

struct Decoder::Impl {
    const Weights& w;
    const HParams& hp;
    ggml_backend_t backend = nullptr;
    ggml_threadpool_t pool = nullptr;
    ggml_gallocr_t galloc = nullptr;
    ggml_context* st_ctx = nullptr;
    ggml_backend_buffer_t st_buf = nullptr;
    std::vector<uint8_t> arena;
    int poll;
    // prepared parameters (stable addresses)
    std::deque<std::vector<float>> store;
    std::deque<SnakeP> snakes;
    std::deque<DwP> dws;
    std::deque<ConvTP> convts;
    std::deque<ResP> ress;
    FinalP fin{};
    ggml_tensor* state0 = nullptr;
    ggml_tensor* state_final = nullptr;
    struct Stage { int cin, cout, s; SnakeP snake_in; ConvTP convt; ggml_tensor* st_up; ggml_tensor* st_ru[3]; DwP* dw[3]; ResP* res[3]; ggml_tensor *w_up, *w_pw[3]; };
    std::vector<Stage> stages;
    DwP* dw0 = nullptr;
    ResP* res1 = nullptr;
    int parity = 0;

    const float* f32(const std::string& n, int64_t expect) {
        ggml_tensor* t = w.get(n);
        if (t->type != GGML_TYPE_F32 || ggml_nelements(t) != expect) throw std::runtime_error("decoder tensor " + n + " must be f32 with " + std::to_string(expect) + " values");
        return (const float*)t->data;
    }
    Snk make_snake(const std::string& name, int C) {
        const float* a = f32(name, C);
        store.emplace_back(C);
        store.emplace_back(C);
        auto& A = store[store.size() - 2];
        auto& I = store[store.size() - 1];
        for (int c = 0; c < C; c++) { A[c] = a[c]; I[c] = 1.0f / (a[c] + 1e-9f); }
        return Snk{A.data(), I.data()};
    }
    const float* tap_major(const std::string& name, int C, int K) {  // GGUF [C][K] (K fastest) -> [K][C]
        const float* g = f32(name, (int64_t)C * K);
        store.emplace_back((size_t)C * K);
        auto& v = store.back();
        for (int c = 0; c < C; c++) for (int k = 0; k < K; k++) v[(size_t)k * C + c] = g[(size_t)c * K + k];
        return v.data();
    }

    Impl(const Weights& w_, int n_threads, int poll_) : w(w_), hp(w_.hp()), poll(poll_) {
        ggml_cpu_init();
        backend = ggml_backend_cpu_init();
        set_threads(n_threads);
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        arena.resize(ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false) + (1 << 16));
        const int rates[4] = {16, 8, 5, 3};
        const int ch[5] = {768, 384, 192, 96, 48};
        ggml_init_params ip{ggml_tensor_overhead() * 64 + 1024, nullptr, true};
        st_ctx = ggml_init(ip);
        state0 = ggml_new_tensor_2d(st_ctx, GGML_TYPE_F32, 64, 6);
        stages.resize(4);
        for (int i = 0; i < 4; i++) {
            Stage& S = stages[i];
            S.cin = ch[i]; S.cout = ch[i + 1]; S.s = rates[i];
            S.st_up = ggml_new_tensor_1d(st_ctx, GGML_TYPE_F32, (int64_t)S.cout * S.s);
            for (int j = 0; j < 3; j++) S.st_ru[j] = ggml_new_tensor_2d(st_ctx, GGML_TYPE_F32, S.cout, 6 * (j == 0 ? 1 : j == 1 ? 3 : 9));
        }
        state_final = ggml_new_tensor_2d(st_ctx, GGML_TYPE_F32, 48, 12);
        st_buf = ggml_backend_alloc_ctx_tensors(st_ctx, backend);
        // parameters
        dws.push_back(DwP{64, 1, false, false, true, {}, {}, tap_major("dec.model.0.weight", 64, 7), f32("dec.model.0.bias", 64), f32("dec.mean", 64), f32("dec.std", 64)});
        dw0 = &dws.back();
        ress.push_back(ResP{768, f32("dec.model.1.bias", 768)});
        res1 = &ress.back();
        for (int i = 0; i < 4; i++) {
            Stage& S = stages[i];
            const std::string m = "dec.model." + std::to_string(2 + i) + ".";
            snakes.push_back(SnakeP{make_snake(m + "block.0.alpha", S.cin), S.cin});
            S.snake_in = snakes.back();
            S.w_up = w.get("dec.up" + std::to_string(i) + ".weight");
            convts.push_back(ConvTP{S.cout, S.s, f32("dec.up" + std::to_string(i) + ".bias", S.cout)});
            S.convt = convts.back();
            for (int j = 0; j < 3; j++) {
                const std::string r = m + "block." + std::to_string(2 + j) + ".block.";
                const int d = j == 0 ? 1 : j == 1 ? 3 : 9;
                Snk s1 = make_snake(r + "0.alpha", S.cout);
                Snk s2 = make_snake(r + "2.alpha", S.cout);
                dws.push_back(DwP{S.cout, d, true, true, false, s1, s2, tap_major(r + "1.weight", S.cout, 7), f32(r + "1.bias", S.cout), nullptr, nullptr});
                S.dw[j] = &dws.back();
                S.w_pw[j] = w.get(r + "3.weight");
                ress.push_back(ResP{S.cout, f32(r + "3.bias", S.cout)});
                S.res[j] = &ress.back();
            }
        }
        fin.C = 48;
        fin.s = make_snake("dec.model.6.alpha", 48);
        fin.w = f32("dec.model.7.weight", 7 * 48);  // already [tap][cin]
        fin.bias = f32("dec.model.7.bias", 1)[0];
        reset();
    }
    ~Impl() {
        ggml_gallocr_free(galloc);
        ggml_backend_buffer_free(st_buf);
        ggml_free(st_ctx);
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
    void reset() {
        for (ggml_tensor* t = ggml_get_first_tensor(st_ctx); t; t = ggml_get_next_tensor(st_ctx, t)) ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        parity = 0;
    }

    int decode(const float* latents, int T, float* wav) {
        ggml_init_params ip{arena.size(), arena.data(), true};
        ggml_context* c = ggml_init(ip);
        ggml_cgraph* gf = ggml_new_graph_custom(c, 4096, false);
        ggml_tensor* lat = ggml_new_tensor_2d(c, GGML_TYPE_F32, 64, T);
        ggml_set_input(lat);
        auto custom = [&](int64_t ne0, int64_t ne1, std::vector<ggml_tensor*> args, ggml_custom_op_t fn, void* ud) {
            return ggml_custom_4d(c, GGML_TYPE_F32, ne0, ne1, 1, 1, args.data(), (int)args.size(), fn, GGML_N_TASKS_MAX, ud);
        };
        ggml_tensor* x = custom(64, T, {lat, state0}, op_dw, dw0);
        x = ggml_mul_mat(c, w.get("dec.model.1.weight"), x);  // [768, T]
        x = custom(768, T, {x}, op_bias, res1);
        int64_t Tn = T;
        for (int i = 0; i < 4; i++) {
            Stage& S = stages[i];
            x = custom(S.cin, Tn, {x}, op_snake, &S.snake_in);
            ggml_tensor* Y = ggml_mul_mat(c, S.w_up, x);  // [2*cout*s, Tn]
            Tn *= S.s;
            x = custom(S.cout, Tn, {Y, S.st_up}, op_convt, &S.convt);
            for (int j = 0; j < 3; j++) {
                ggml_tensor* h = custom(S.cout, Tn, {x, S.st_ru[j]}, op_dw, S.dw[j]);
                h = ggml_mul_mat(c, S.w_pw[j], h);
                x = custom(S.cout, Tn, {x, h}, op_res, S.res[j]);
            }
        }
        fin.parity = parity;
        ggml_tensor* out = custom(1, Tn, {x, state_final}, op_final, &fin);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
        if (!ggml_gallocr_alloc_graph(galloc, gf)) throw std::runtime_error("decoder graph allocation failed");
        ggml_backend_tensor_set(lat, latents, 0, (size_t)T * 64 * sizeof(float));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) throw std::runtime_error("decoder compute failed");
        ggml_backend_tensor_get(out, wav, 0, (size_t)Tn * sizeof(float));
        parity = 1 - parity;
        ggml_free(c);
        return (int)Tn;
    }
};

Decoder::Decoder(const Weights& w, int n_threads, int poll) : p_(new Impl(w, n_threads, poll)) {}
Decoder::~Decoder() = default;
void Decoder::reset() { p_->reset(); }
void Decoder::set_threads(int n) { p_->set_threads(n); }
int Decoder::decode(const float* latents, int T, float* wav) { return p_->decode(latents, T, wav); }

}  // namespace dtts
