## Introduction

**DongLao-TTS v2** reads text aloud in **the voice of a reference recording**, without retraining. It supports **Vietnamese,
English and mixed Vietnamese-English sentences**.

v2 is v1 plus a **speaker embedding** (256-d, CuteTTS) of the whole reference clip, used by the backbone and by the flow head. Codec,
phonemes and model sizes are those of v1: a 6-layer *student* (default) and a 24-layer *teacher* (PyTorch only).

On the English Seed-TTS-Eval benchmark, v2 has **better speaker similarity than v1**.

| | v1 | v2 |
|---|---|---|
| Voice array | `[frames, 64]` | `[4 + frames, 64]`: speaker embedding, then prompt latents |
| Reference clip | first 5 s | prompt from the first 5 s, speaker embedding from the whole clip (up to 30 s) |
| Default temperature / seed | 0.5 (student) / random | 0.5 / 42 |

Voice files saved with v1 do not work with v2: encode the recording again. Built-in voice ids work with both.
Needs `donglaotts` 1.1.0 or newer.
