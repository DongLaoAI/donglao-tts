// dtts_cli: synthesise from phoneme strings (text -> phonemes is the frontend's job: tools/phonemize.py or any g2p producing the same symbols).
//   dtts_cli --model m.gguf --voice voice.npy --phonemes "sin0 caːw2" --out out.wav
//   dtts_cli --model m.gguf --voice voice.npy --phonemes-file lines.txt --out-dir wavs/ [--repeat 3] [--threads 4] [--json]
// lines.txt: one utterance per line = phoneme string, optionally followed by TAB and a seed. Prints per utterance: audio s, wall ms, RTF, first-audio ms.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "dtts.h"
#include "frontend.h"

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

using namespace dtts;

static bool read_npy_f32(const std::string& path, std::vector<float>& data, int& rows, int& cols) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[6];
    f.read(magic, 6);
    unsigned char ver[2];
    f.read((char*)ver, 2);
    uint32_t hl = 0;
    if (ver[0] == 1) { uint16_t h; f.read((char*)&h, 2); hl = h; } else { f.read((char*)&hl, 4); }
    std::string hdr(hl, ' ');
    f.read(&hdr[0], hl);
    if (hdr.find("<f4") == std::string::npos || hdr.find("False") == std::string::npos) { fprintf(stderr, "npy must be little-endian float32, C order\n"); return false; }
    const size_t sp = hdr.find("shape");
    const size_t lp = hdr.find('(', sp), rp = hdr.find(')', sp);
    std::vector<long> dims;
    std::stringstream ss(hdr.substr(lp + 1, rp - lp - 1));
    std::string tok;
    while (std::getline(ss, tok, ',')) { if (tok.find_first_of("0123456789") != std::string::npos) dims.push_back(atol(tok.c_str())); }
    if (dims.size() < 2) return false;
    cols = (int)dims.back();
    rows = (int)(dims[dims.size() - 2]);
    const size_t n = (size_t)rows * cols;
    data.resize(n);
    f.read((char*)data.data(), n * 4);
    return (size_t)f.gcount() == n * 4;
}

static void write_wav(const std::string& path, const std::vector<float>& w, int sr) {
    std::ofstream f(path, std::ios::binary);
    const uint32_t n = (uint32_t)w.size() * 2, rate = (uint32_t)sr, br = rate * 2, fmt = 16, riff = 36 + n;
    const uint16_t pcm = 1, ch = 1, ba = 2, bits = 16;
    f.write("RIFF", 4); f.write((const char*)&riff, 4); f.write("WAVEfmt ", 8); f.write((const char*)&fmt, 4);
    f.write((const char*)&pcm, 2); f.write((const char*)&ch, 2); f.write((const char*)&rate, 4); f.write((const char*)&br, 4);
    f.write((const char*)&ba, 2); f.write((const char*)&bits, 2); f.write("data", 4); f.write((const char*)&n, 4);
    std::vector<int16_t> s(w.size());
    for (size_t i = 0; i < w.size(); i++) { float v = std::max(-1.f, std::min(1.f, w[i])); s[i] = (int16_t)std::lrintf(v * 32767.f); }
    f.write((const char*)s.data(), s.size() * 2);
}

static void rss_mib(double& cur, double& peak) {
    cur = peak = 0;
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) cur = atof(line.c_str() + 6) / 1024.0;
        if (line.rfind("VmHWM:", 0) == 0) peak = atof(line.c_str() + 6) / 1024.0;
    }
#if defined(__APPLE__)
    struct rusage ru; getrusage(RUSAGE_SELF, &ru); peak = ru.ru_maxrss / 1048576.0;
#endif
}

static int run(int argc, char** argv) {
    std::string model, voice_path, phon, phon_file, out, out_dir, text, text_file, g2p_lib, g2p_dict;
    bool print_phonemes = false;
    EngineOptions eo;
    SynthParams sp;
    int repeat = 1, warmup = 1, threads = 0;
    bool json = false, quiet = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); } return argv[++i]; };
        if (a == "--model") model = next();
        else if (a == "--voice") voice_path = next();
        else if (a == "--phonemes") phon = next();
        else if (a == "--phonemes-file") phon_file = next();
        else if (a == "--text") text = next();
        else if (a == "--text-file") text_file = next();
        else if (a == "--g2p-lib") g2p_lib = next();
        else if (a == "--g2p-dict") g2p_dict = next();
        else if (a == "--print-phonemes") print_phonemes = true;
        else if (a == "--out") out = next();
        else if (a == "--out-dir") out_dir = next();
        else if (a == "--seed") sp.seed = strtoull(next().c_str(), nullptr, 10);
        else if (a == "--threads") threads = atoi(next().c_str());
        else if (a == "--lm-threads") eo.lm_threads = atoi(next().c_str());
        else if (a == "--dec-threads") eo.dec_threads = atoi(next().c_str());
        else if (a == "--kv") eo.kv = next() == "f16" ? KvType::F16 : KvType::F32;
        else if (a == "--poll") eo.poll = atoi(next().c_str());
        else if (a == "--no-mmap") eo.mmap = false;
        else if (a == "--no-overlap") sp.overlap = false;
        else if (a == "--chunk") sp.chunk_frames = atoi(next().c_str());
        else if (a == "--first-chunk") sp.first_chunk = atoi(next().c_str());
        else if (a == "--temp") sp.temp = (float)atof(next().c_str());
        else if (a == "--eos-threshold") sp.eos_threshold = (float)atof(next().c_str());
        else if (a == "--repeat") repeat = atoi(next().c_str());
        else if (a == "--warmup") warmup = atoi(next().c_str());
        else if (a == "--json") json = true;
        else if (a == "--quiet") quiet = true;
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (!text.empty() || !text_file.empty()) {  // text -> phonemes with the sea-g2p C library (optional dependency)
        if (g2p_lib.empty() || g2p_dict.empty()) { fprintf(stderr, "--text needs --g2p-lib libsea_g2p_rs.so and --g2p-dict sea_g2p.bin\n"); return 2; }
        Frontend fe(g2p_lib, g2p_dict);
        std::string joined;
        auto add = [&](const std::string& t, size_t n) { const std::string ph = fe.phonemize(t); if (print_phonemes) printf("%s\n", ph.c_str()); joined += ph + "\t" + std::to_string(sp.seed + n) + "\n"; };
        if (!text.empty()) add(text, 0);
        else { std::ifstream f(text_file); std::string line; for (size_t n = 0; std::getline(f, line); n++) if (!line.empty()) add(line, n); }
        if (print_phonemes) return 0;
        phon_file = out_dir.empty() ? "/tmp/dtts_phonemes.tmp" : out_dir + "/.phonemes.tmp";
        { std::ofstream o(phon_file); o << joined; }
    }
    if (model.empty() || voice_path.empty() || (phon.empty() && phon_file.empty())) {
        fprintf(stderr, "usage: %s --model m.gguf --voice voice.npy (--phonemes STR | --phonemes-file FILE) [--out f.wav | --out-dir DIR] [--threads N] [--repeat N] [--json]\n", argv[0]);
        return 2;
    }
    if (threads) eo.lm_threads = eo.dec_threads = threads;
    std::vector<float> voice;
    int nv = 0, vc = 0;
    if (!read_npy_f32(voice_path, voice, nv, vc) || vc != 64) { fprintf(stderr, "cannot read voice %s ([frames, 64] float32 .npy)\n", voice_path.c_str()); return 2; }
    double rss0, peak0;
    Engine eng(model, eo);
    rss_mib(rss0, peak0);
    struct Item { std::string ph; uint64_t seed; };
    std::vector<Item> items;
    if (!phon.empty()) items.push_back({phon, sp.seed});
    else {
        std::ifstream f(phon_file);
        std::string line;
        for (size_t n = 0; std::getline(f, line); n++) {
            if (line.empty()) continue;
            const size_t tab = line.find('\t');
            items.push_back({line.substr(0, tab), tab == std::string::npos ? sp.seed + n : strtoull(line.c_str() + tab + 1, nullptr, 10)});
        }
    }
    if (nv > eng.hp().max_voice_prompt_frames + eng.hp().speaker_rows()) nv = eng.hp().max_voice_prompt_frames + eng.hp().speaker_rows();
    std::vector<double> rtfs, firsts, totals;
    double sum_audio = 0, sum_total = 0;
    for (int w = 0; w < warmup && !items.empty(); w++) { auto ids = eng.ids_from_phonemes(items[0].ph); SynthParams q = sp; q.seed = items[0].seed; eng.synthesize(ids.data(), (int)ids.size(), voice.data(), nv, q); }
    for (size_t k = 0; k < items.size(); k++) {
        auto ids = eng.ids_from_phonemes(items[k].ph);
        std::vector<float> wav;
        for (int r = 0; r < repeat; r++) {
            SynthStats st;
            SynthParams q = sp;
            q.seed = items[k].seed;
            wav = eng.synthesize(ids.data(), (int)ids.size(), voice.data(), nv, q, &st);
            rtfs.push_back(st.rtf); firsts.push_back(st.first_audio_ms); totals.push_back(st.total_ms);
            sum_audio += st.audio_sec; sum_total += st.total_ms / 1000.0;
            if (!quiet && r == 0) {
                if (json) printf("{\"i\":%zu,\"tokens\":%zu,\"frames\":%d,\"eos\":%s,\"audio_sec\":%.3f,\"total_ms\":%.2f,\"rtf\":%.4f,\"first_audio_ms\":%.2f,\"prefill_ms\":%.2f,\"gen_ms_per_frame\":%.3f,\"wait_ms\":%.2f}\n", k, ids.size(), st.frames, st.eos ? "true" : "false", st.audio_sec, st.total_ms, st.rtf, st.first_audio_ms, st.prefill_ms, st.ms_per_frame, st.wait_ms);
                else printf("[%zu] %zu tokens, %d frames (%.2f s)%s  total %.1f ms  RTF %.4f  first audio %.1f ms  prefill %.1f ms  LM %.3f ms/frame  decode wait %.1f ms\n", k, ids.size(), st.frames, st.audio_sec, st.eos ? "" : " [no EOS]", st.total_ms, st.rtf, st.first_audio_ms, st.prefill_ms, st.ms_per_frame, st.wait_ms);
            }
        }
        if (!out_dir.empty()) { char nm[64]; snprintf(nm, sizeof nm, "/utt%04zu.wav", k); write_wav(out_dir + nm, wav, eng.hp().sample_rate); }
        else if (!out.empty() && k == 0) write_wav(out, wav, eng.hp().sample_rate);
    }
    auto med = [](std::vector<double> v) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    double cur, peak;
    rss_mib(cur, peak);
    if (!json) printf("summary: %zu runs, median RTF %.4f, aggregate RTF %.4f, median first audio %.1f ms | RSS after load %.0f MiB, now %.0f MiB, peak %.0f MiB\n", rtfs.size(), med(rtfs), sum_audio > 0 ? sum_total / sum_audio : 0.0, med(firsts), rss0, cur, peak);
    else printf("{\"summary\":{\"runs\":%zu,\"rtf_median\":%.4f,\"rtf_aggregate\":%.4f,\"first_audio_ms_median\":%.2f,\"rss_after_load_mib\":%.1f,\"rss_now_mib\":%.1f,\"rss_peak_mib\":%.1f}}\n", rtfs.size(), med(rtfs), sum_audio > 0 ? sum_total / sum_audio : 0.0, med(firsts), rss0, cur, peak);
    return 0;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& ex) {  // e.g. a v1 voice on a v2 model: print it, no core dump
        fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
