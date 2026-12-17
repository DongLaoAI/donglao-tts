#include "frontend.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "../third_party/sea_g2p/sea_g2p.h"
#include "vi_chars.inc"

namespace dtts {
namespace {

std::vector<uint32_t> decode_utf8(const std::string& s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char)s[i];
        int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        uint32_t cp = n == 1 ? c : c & (0xFF >> (n + 1));
        for (int k = 1; k < n && i + k < s.size(); k++) cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
        out.push_back(cp);
        i += n;
    }
    return out;
}
bool is_space(uint32_t c) { return c == ' ' || (c >= 9 && c <= 13) || c == 0x1C || c == 0x1D || c == 0x1E || c == 0x1F || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000; }
// Python's str.split() / str.strip() on whitespace
std::vector<std::string> split_ws(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char)s[i];
        const size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
        const auto cps = decode_utf8(s.substr(i, n));
        if (!cps.empty() && is_space(cps[0])) { if (!cur.empty()) { out.push_back(cur); cur.clear(); } }
        else cur.append(s, i, n);
        i += n;
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}
std::string join(const std::vector<std::string>& v) { std::string r; for (size_t i = 0; i < v.size(); i++) { if (i) r += ' '; r += v[i]; } return r; }
}  // namespace

struct Frontend::Impl {
    void* lib = nullptr;
    sea_g2p* h = nullptr;
    int (*abi)(void);
    const char* (*last_error)(void);
    sea_g2p* (*open)(const char*);
    void (*close)(sea_g2p*);
    void (*str_free)(char*);
    char* (*phon)(const sea_g2p*, const char*, int);
    char* (*norm)(const sea_g2p*, const char*, int);
    char* (*phon_raw)(const sea_g2p*, const char*) = nullptr;  // optional (patched library): phonemize without normalising
    template <class F> void sym(F& f, const char* name) {
#if defined(_WIN32)
        f = (F)GetProcAddress((HMODULE)lib, name);
#else
        f = (F)dlsym(lib, name);
#endif
        if (!f) throw std::runtime_error(std::string("sea-g2p library lacks ") + name);
    }
    std::string call(char* (*fn)(const sea_g2p*, const char*, int), const std::string& t) {
        char* r = fn(h, t.c_str(), 0);
        if (!r) throw std::runtime_error(std::string("sea-g2p: ") + (last_error() ? last_error() : "error"));
        std::string s(r);
        str_free(r);
        return s;
    }
};

Frontend::Frontend(const std::string& lib_path, const std::string& dict_path) : p_(new Impl) {
#if defined(_WIN32)
    p_->lib = (void*)LoadLibraryA(lib_path.c_str());
#else
    p_->lib = dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
    if (!p_->lib) throw std::runtime_error("cannot load sea-g2p library " + lib_path);
    p_->sym(p_->abi, "sea_g2p_abi_version");
    p_->sym(p_->last_error, "sea_g2p_last_error");
    p_->sym(p_->open, "sea_g2p_open");
    p_->sym(p_->close, "sea_g2p_close");
    p_->sym(p_->str_free, "sea_g2p_string_free");
    p_->sym(p_->phon, "sea_g2p_phonemize");
    p_->sym(p_->norm, "sea_g2p_normalize");
#if defined(_WIN32)
    p_->phon_raw = (char* (*)(const sea_g2p*, const char*))GetProcAddress((HMODULE)p_->lib, "sea_g2p_phonemize_raw");
#else
    p_->phon_raw = (char* (*)(const sea_g2p*, const char*))dlsym(p_->lib, "sea_g2p_phonemize_raw");
#endif
    if (!p_->phon_raw) fprintf(stderr, "[dtts] warning: libsea_g2p_rs has no sea_g2p_phonemize_raw (see third_party/sea_g2p/README.md): English-only text will lose punctuation phonemes and differ from the Python frontend\n");
    if (p_->abi() != SEA_G2P_ABI_VERSION) throw std::runtime_error("sea-g2p ABI version mismatch");
    p_->h = p_->open(dict_path.c_str());
    if (!p_->h) throw std::runtime_error("sea-g2p cannot open dictionary " + dict_path + ": " + (p_->last_error() ? p_->last_error() : ""));
}

Frontend::~Frontend() {
    if (p_->h) p_->close(p_->h);
    delete p_;  // the library stays loaded (a handle may still be in use elsewhere): process exit unloads it
}

bool Frontend::has_vietnamese(const std::string& utf8) {
    for (uint32_t c : decode_utf8(utf8))
        for (size_t i = 0; i < sizeof(kViLower) / sizeof(uint32_t); i++)
            if (c == kViLower[i] || c == kViUpper[i]) return true;
    return false;
}

std::string Frontend::prepare(const std::string& text) {
    auto cps = decode_utf8(text);
    size_t b = 0, e = cps.size();
    while (b < e && is_space(cps[b])) b++;
    while (e > b && is_space(cps[e - 1])) e--;
    // re-encode the stripped range by byte offsets
    std::string out;
    size_t cp_i = 0;
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = (unsigned char)text[i];
        const size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
        if (cp_i >= b && cp_i < e) out.append(text, i, n);
        cp_i++;
        i += n;
    }
    if (out.empty()) return out;
    const uint32_t last = cps[e - 1];
    if (last != '.' && last != '!' && last != '?' && last != 0x2026 && last != '"' && last != '\'') out += '.';
    return out;
}

std::string Frontend::phonemize_raw(const std::string& text) {
    if (has_vietnamese(text)) return join(split_ws(p_->call(p_->phon, p_->call(p_->norm, text))));
    std::vector<std::string> res;
    for (const std::string& w : split_ws(text)) {
        auto it = cache_.find(w);
        if (it == cache_.end()) {
            std::string r;
            if (p_->phon_raw) {
                char* o = p_->phon_raw(p_->h, w.c_str());
                if (!o) throw std::runtime_error(std::string("sea-g2p: ") + (p_->last_error() ? p_->last_error() : "error"));
                r = o;
                p_->str_free(o);
            } else r = p_->call(p_->phon, w);
            const size_t b = r.find_first_not_of(" \t\n\r\v\f"), e = r.find_last_not_of(" \t\n\r\v\f");  // Python: r.strip()
            it = cache_.emplace(w, b == std::string::npos ? std::string() : r.substr(b, e - b + 1)).first;
        }
        if (!it->second.empty()) res.push_back(it->second);
    }
    return join(res);
}

std::string Frontend::phonemize(const std::string& text) { return phonemize_raw(prepare(text)); }

}  // namespace dtts
