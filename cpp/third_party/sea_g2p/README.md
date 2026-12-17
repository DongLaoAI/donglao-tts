# sea-g2p C library (text -> phonemes) for devices without Python

`sea-g2p` (Apache-2.0, https://github.com/pnnbao97/sea-g2p) is the text frontend the model was trained with (pinned `0.10.0`). Its core is Rust and
ships a C ABI (`--features capi`, header `sea_g2p.h` copied here, licence in `LICENSE`).

Build (tag v0.10.0 + one extra function, see patches/capi_phonemize_raw.patch):

    git clone https://github.com/pnnbao97/sea-g2p && cd sea-g2p && git checkout v0.10.0
    git apply <donglaotts_cpp>/third_party/sea_g2p/patches/capi_phonemize_raw.patch
    cargo build --release --no-default-features --features capi          # -> target/release/libsea_g2p_rs.so (6.3 MB)
    # dictionary: python/sea_g2p/sea_g2p.bin (63 MB, identical to the one inside the pip wheel, memory-mapped)

Why the patch: Python's `G2P.convert` calls `engine.phonemize` without normalising; English-only text is read word by word that way (punctuation
kept). The stock `sea_g2p_phonemize` always normalises first and would drop e.g. the comma of "Oh,". Without the patch the frontend still works,
but English-only input loses punctuation phonemes (a warning is printed once) and is no longer identical to the Python frontend.
Cross-compiling for Android/iOS/ARM: `cargo build --target aarch64-linux-android ...` (needs the target installed via rustup).
