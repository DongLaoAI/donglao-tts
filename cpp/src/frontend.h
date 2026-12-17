// Optional text frontend: text -> phoneme string with the sea-g2p C library (libsea_g2p_rs, Apache-2.0), loaded at run time (dlopen / LoadLibrary).
// Same decision logic as donglaotts_onnx.frontend.PhonemeFrontend: text with a Vietnamese-only letter is normalised and read as a whole sentence
// (English words inside it get English phonemes); text without one is read word by word as English and must already be in spoken form.
#pragma once
#include <string>
#include <unordered_map>

namespace dtts {

class Frontend {
public:
    // lib_path: libsea_g2p_rs.so / .dylib / sea_g2p_rs.dll built with `cargo build --release --no-default-features --features capi` (tag v0.10.0);
    // dict_path: sea_g2p.bin (the dictionary that ships with the wheel / release, ~63 MB, memory-mapped by the library).
    Frontend(const std::string& lib_path, const std::string& dict_path);
    ~Frontend();
    Frontend(const Frontend&) = delete;
    Frontend& operator=(const Frontend&) = delete;
    static bool has_vietnamese(const std::string& utf8);
    static std::string prepare(const std::string& text);   // trims; appends '.' when the text does not end with . ! ? … " '
    std::string phonemize(const std::string& text);        // prepared text -> phoneme string
    std::string phonemize_raw(const std::string& text);    // as given (no prepare)
private:
    struct Impl;
    Impl* p_;
    std::unordered_map<std::string, std::string> cache_;
};

}  // namespace dtts
