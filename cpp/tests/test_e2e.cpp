// End-to-end parity against the ONNX reference with the SAME noise: test_e2e model.gguf ref.gguf [threads] [overlap=1]
// apply_fades=false: compares the raw decoded waveform. Free running, so small latent drift is expected (see test_lm).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "dtts.h"
using namespace dtts;
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const int th = argc > 3 ? atoi(argv[3]) : 4;
    EngineOptions eo; eo.lm_threads = eo.dec_threads = th;
    Engine eng(argv[1], eo);
    ggml_context* rc = nullptr;
    gguf_init_params ip{false, &rc};
    gguf_context* rg = gguf_init_from_file(argv[2], ip);
    const int nc = gguf_get_val_u32(rg, gguf_find_key(rg, "ref.cases"));
    ggml_tensor* voice = ggml_get_tensor(rc, "voice");
    for (int ci = 0; ci < nc; ci++) {
        const std::string c = "c" + std::to_string(ci) + ".";
        ggml_tensor *tok = ggml_get_tensor(rc, (c + "tokens").c_str()), *noise = ggml_get_tensor(rc, (c + "noise").c_str()), *rw = ggml_get_tensor(rc, (c + "wav").c_str());
        SynthParams sp; sp.noises = (const float*)noise->data; sp.apply_fades = false; sp.overlap = argc > 4 ? atoi(argv[4]) != 0 : true;
        SynthStats st;
        auto wav = eng.synthesize((const int32_t*)tok->data, (int)tok->ne[0], (const float*)voice->data, (int)voice->ne[1], sp, &st);
        const size_t n = std::min<size_t>(wav.size(), rw->ne[0]);
        double se = 0, sr = 0, mx = 0;
        for (size_t i = 0; i < n; i++) { double e = wav[i] - ((const float*)rw->data)[i]; se += e * e; sr += (double)((const float*)rw->data)[i] * ((const float*)rw->data)[i]; mx = std::max(mx, std::fabs(e)); }
        printf("case %d: frames %d (ref %d), samples %zu (ref %lld), max|err| %.3e, SNR %.1f dB, RTF %.4f, first audio %.1f ms\n", ci, st.frames, (int)(rw->ne[0] / 1920), wav.size(), (long long)rw->ne[0], mx, 10 * std::log10(sr / std::max(se, 1e-30)), st.rtf, st.first_audio_ms);
    }
    return 0;
}
