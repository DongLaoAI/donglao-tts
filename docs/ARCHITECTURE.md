**English** | [Tiếng Việt](vi/ARCHITECTURE.md)

# Architecture

```
reference clip ──codec.encode──► voice latents [T,64] ─┐
text ──sea-g2p──► phoneme ids ─────────────────────────┼─► causal transformer ─► hidden ─► flow head (LSD) ─► next latent
                                                       │        (KV-cached, streaming)          └► EOS head
latents [N,64] @12.5 Hz ──codec.decode──► 24 kHz waveform
```

- **Codec** (`src/donglaotts/codec`): frozen. CuteTTS VAE encoder → 64-d latents at 12.5 Hz; distilled 768-channel decoder → 24 kHz.
- **Backbone** (`models/flow_lm.py`, `modules/`): causal transformer, d_model 512 (24 layers teacher, 6 student). Input = voice latents, phoneme embeddings, then the latents generated so far.
- **Flow head**: AdaLN-MLP (512 × 6) trained with Lagrangian Self Distillation; samples a latent in a few steps; `temperature` scales the noise.
- **EOS head**: BCE; generation stops `eos_countdown` frames after the logit passes `eos_threshold` (the runtimes keep 2: the 3 frames after the speech hold only decoder noise, an audible hiss, even though the released configs say 4).
- **Text**: phonemes from sea-g2p (73 symbols, Vietnamese + English per word). No speaker embedding: the voice is only ≤ 5 s of the reference (ended at a pause).
- **Classifier-free guidance**: the teacher is trained with 20% text/voice dropout and sampled at CFG 2.0; the student is distilled onto the guided teacher and samples at CFG 1.0 (half the compute).

Layout:

```
src/donglaotts/
  inference.py  cli.py  export.py  text.py  audio.py  phoneme.py   user-facing API
  codec/  models/  modules/                                        the networks
  data/        align, pack, phonemize                              dataset building
  training/    train loop, loader, optimizer, distillation         training
  onnx/        ONNX export + CPU runtime (no PyTorch at run time)
  serve/       FastAPI app + web UI (static/index.html)
  config/      built-in teacher.yaml / student.yaml
configs/train/ training recipes        scripts/ helpers        examples/ runnable demos        cpp/ ggml runtime (GGUF)
```

Extending: a new model generation = new `config/*.yaml` (+ model code under `models/`) and a new release folder; the
codec, data pipeline and server are model-agnostic as long as the model exposes `generate(...)`.

## References
Pocket TTS (Kyutai, https://github.com/kyutai-labs/pocket-tts, MIT): backbone/flow-head/streaming design and the teacher-student recipe.
CuteTTS (OPPO, https://huggingface.co/OPPOer/CuteTTS, Apache-2.0): the 64-d VAE encoder. Lagrangian Self Distillation: arXiv 2505.18825.
