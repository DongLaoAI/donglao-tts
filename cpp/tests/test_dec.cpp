// Decoder parity / speed against the ONNX reference:  test_dec model.gguf ref.gguf [threads=4] [chunk=4] [repeat=5]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "dtts.h"

using namespace dtts;
using clk = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.gguf ref.gguf [threads] [chunk] [repeat]\n", argv[0]); return 2; }
    const int threads = argc > 3 ? atoi(argv[3]) : 4, chunk = argc > 4 ? atoi(argv[4]) : 4, repeat = argc > 5 ? atoi(argv[5]) : 5;
    Weights w(argv[1]);
    ggml_context* rc = nullptr;
    gguf_init_params ip{false, &rc};
    gguf_context* rg = gguf_init_from_file(argv[2], ip);
    if (!rg) return 2;
    const int ncases = gguf_get_val_u32(rg, gguf_find_key(rg, "ref.cases"));
    Decoder dec(w, threads);
    double worst_max = 0, worst_snr = 1e9;
    std::vector<double> per_frame;
    for (int ci = 0; ci < ncases; ci++) {
        const std::string c = "c" + std::to_string(ci) + ".";
        const int n_emit = gguf_get_val_u32(rg, gguf_find_key(rg, (c + "n_emit").c_str()));
        ggml_tensor* lat = ggml_get_tensor(rc, (c + "latent").c_str());
        ggml_tensor* rw = ggml_get_tensor(rc, (c + "wav_chunk4").c_str());
        ggml_tensor* rw1 = ggml_get_tensor(rc, (c + "wav").c_str());
        const float* L = (const float*)lat->data;
        std::vector<float> out((size_t)n_emit * w.hp().frame_size);
        for (int rep = 0; rep < repeat; rep++) {
            dec.reset();
            size_t pos = 0;
            for (int t = 0; t < n_emit; t += chunk) {
                const int T = std::min(chunk, n_emit - t);
                auto t0 = clk::now();
                int n = dec.decode(L + (size_t)t * 64, T, out.data() + pos);
                auto t1 = clk::now();
                pos += n;
                if (rep > 0 && T == chunk) per_frame.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / T);
            }
        }
        const float* R = (const float*)rw->data;
        const float* R1 = (const float*)rw1->data;
        double mx = 0, se = 0, sr = 0, mx1 = 0;
        for (size_t i = 0; i < out.size(); i++) { double e = out[i] - R[i]; mx = std::max(mx, std::fabs(e)); se += e * e; sr += (double)R[i] * R[i]; mx1 = std::max(mx1, (double)std::fabs(out[i] - R1[i])); }
        const double snr = 10 * std::log10(sr / std::max(se, 1e-30));
        printf("case %d: %zu samples  max|err| vs ORT(chunked) %.3e  vs ORT(one-shot) %.3e  SNR %.1f dB\n", ci, out.size(), mx, mx1, snr);
        worst_max = std::max(worst_max, mx); worst_snr = std::min(worst_snr, snr);
    }
    std::sort(per_frame.begin(), per_frame.end());
    printf("worst max|err| %.3e, worst SNR %.1f dB | decode median %.3f ms/frame (chunk %d, threads %d, n=%zu)\n", worst_max, worst_snr, per_frame.empty() ? 0 : per_frame[per_frame.size() / 2], chunk, threads, per_frame.size());
    const double tol = argc > 6 ? atof(argv[6]) : 0;
    if (tol > 0 && worst_max > tol) { printf("FAIL: max err %.3e > tol %.3e\n", worst_max, tol); return 1; }
    return 0;
}
