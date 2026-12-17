// LM parity / speed against the ONNX reference:  test_lm model.gguf ref.gguf [threads=4] [kv=f32|f16] [repeat=3]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "dtts.h"

using namespace dtts;
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

struct Ref {
    gguf_context* g = nullptr;
    ggml_context* ctx = nullptr;
    explicit Ref(const char* path) {
        gguf_init_params ip{false, &ctx};
        g = gguf_init_from_file(path, ip);
        if (!g) { fprintf(stderr, "cannot read %s\n", path); exit(2); }
    }
    ggml_tensor* t(const std::string& n) const { ggml_tensor* x = ggml_get_tensor(ctx, n.c_str()); if (!x) { fprintf(stderr, "missing %s\n", n.c_str()); exit(2); } return x; }
    uint32_t u32(const std::string& k) const { return gguf_get_val_u32(g, gguf_find_key(g, k.c_str())); }
    float f32(const std::string& k) const { return gguf_get_val_f32(g, gguf_find_key(g, k.c_str())); }
};

struct Err { double max = 0, sum2 = 0, ref2 = 0; void add(const float* a, const float* r, int n) { for (int i = 0; i < n; i++) { double e = a[i] - r[i]; max = std::max(max, std::fabs(e)); sum2 += e * e; ref2 += (double)r[i] * r[i]; } } double rel() const { return std::sqrt(sum2 / std::max(ref2, 1e-30)); } };

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.gguf ref.gguf [threads] [f32|f16] [repeat]\n", argv[0]); return 2; }
    const int threads = argc > 3 ? atoi(argv[3]) : 4;
    const KvType kv = (argc > 4 && !strcmp(argv[4], "f16")) ? KvType::F16 : KvType::F32;
    const int repeat = argc > 5 ? atoi(argv[5]) : 3;
    Weights w(argv[1]);
    const HParams& hp = w.hp();
    Ref ref(argv[2]);
    const int ncases = ref.u32("ref.cases");
    const float thr = ref.f32("ref.eos_threshold");
    const int cd = ref.u32("ref.eos_countdown");
    ggml_tensor* voice = ref.t("voice");
    const int nv = (int)voice->ne[1], ld = hp.latent_dim;
    LM lm(w, threads, 1024, kv);
    ggml_tensor* bos = w.get("bos_latent");
    std::vector<float> bosv(ld);
    memcpy(bosv.data(), bos->data, ld * sizeof(float));
    printf("model %s  (%.1f MiB)  threads %d  kv %s\n", argv[1], w.file_bytes() / 1048576.0, threads, kv == KvType::F32 ? "f32" : "f16");
    Err free_lat, free_eos, tf_lat, tf_eos;
    double eos_gap_max = 0;
    std::vector<double> t_pre, t_step;
    int frame_mismatch = 0;
    for (int ci = 0; ci < ncases; ci++) {
        const std::string c = "c" + std::to_string(ci) + ".";
        ggml_tensor *tok = ref.t(c + "tokens"), *noise = ref.t(c + "noise"), *rlat = ref.t(c + "latent"), *reos = ref.t(c + "eos");
        const int nt = (int)tok->ne[0], nf = (int)rlat->ne[1], n_emit = ref.u32(c + "n_emit");
        const float* N = (const float*)noise->data; const float* RL = (const float*)rlat->data; const float* RE = (const float*)reos->data;
        std::vector<float> lat(ld), prev(ld), eos(1);
        for (int mode = 0; mode < 2; mode++) {  // 0: free running (own latents fed back), 1: teacher forced (reference latents fed)
            for (int rep = 0; rep < (mode == 0 ? repeat : 1); rep++) {
                lm.reset();
                auto t0 = clk::now();
                lm.prefill((const int32_t*)tok->data, nt, (const float*)voice->data, nv, bosv.data(), N, lat.data(), eos.data());
                auto t1 = clk::now();
                if (mode == 0 && rep > 0) t_pre.push_back(ms(t0, t1)); 
                int cdn = -1, emit = -1;
                for (int t = 0; t < nf; t++) {
                    if (t > 0) {
                        const float* in = mode == 0 ? prev.data() : RL + (size_t)(t - 1) * ld;
                        auto s0 = clk::now();
                        lm.step(in, N + (size_t)t * ld, lat.data(), eos.data());
                        auto s1 = clk::now();
                        if (mode == 0 && rep > 0) t_step.push_back(ms(s0, s1));
                    }
                    if (rep == 0 || mode == 1) {
                        Err& el = mode == 0 ? free_lat : tf_lat; Err& ee = mode == 0 ? free_eos : tf_eos;
                        if (rep == 0) { el.add(lat.data(), RL + (size_t)t * ld, ld); ee.add(eos.data(), RE + t, 1); }
                    }
                    if (mode == 0) {
                        if (eos[0] > thr && cdn < 0) cdn = cd;
                        if (cdn > 0) cdn--;
                        if (cdn == 0 && emit < 0) emit = t;
                    }
                    prev = lat;
                }
                if (mode == 0 && rep == 0 && emit != n_emit) frame_mismatch++;
            }
        }
    }
    auto med = [](std::vector<double> v) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    printf("free-running  latent: max|err| %.3e  rel L2 %.3e | eos: max|err| %.3e rel %.3e\n", free_lat.max, free_lat.rel(), free_eos.max, free_eos.rel());
    printf("teacher-forced latent: max|err| %.3e  rel L2 %.3e | eos: max|err| %.3e rel %.3e\n", tf_lat.max, tf_lat.rel(), tf_eos.max, tf_eos.rel());
    printf("EOS frame (countdown rule) differs from ORT in %d / %d cases\n", frame_mismatch, ncases);
    printf("speed: prefill median %.2f ms | step median %.3f ms/frame (n=%zu)\n", med(t_pre), med(t_step), t_step.size());
    (void)eos_gap_max;
    const double tol = argc > 6 ? atof(argv[6]) : 0;  // optional pass/fail: teacher-forced max |err| of latents
    if (tol > 0 && (tf_lat.max > tol || frame_mismatch)) { printf("FAIL: teacher-forced max err %.3e > tol %.3e (or EOS frame mismatch)\n", tf_lat.max, tol); return 1; }
    return 0;
}
