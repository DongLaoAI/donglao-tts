**English** | [Tiếng Việt](vi/RELEASE.md)

# Releasing (maintainers)

## Weights → Hugging Face (one repository per format)
```bash
scripts/export_formats.sh weights/v1                  # adds onnx/ and gguf/ next to pytorch/ (student only)
python scripts/prepare_hf.py --owner MY_HF_NAME       # stages hf_release/<repo>/ with README.md (Vietnamese, the default card) + README.en.md (English) each
```
Review the cards in `hf_release/*/README*.md` (license wording, links), then:
```bash
pip install -U huggingface_hub && huggingface-cli login
PRIVATE=1 hf_release/upload.sh          # first as private repositories; unset PRIVATE to make them public
```
Repositories (naming `<base>-<suffix>`, see `src/donglaotts/hub.py`):

| repository | folder content |
|---|---|
| `DongLao-TTS-v1` | `student/` `teacher/` (`model.safetensors`, `model.bf16.safetensors`, `config.yaml`, `checkpoint.pt`), `codec/`, `phonemes.json`, `release.json` |
| `DongLao-TTS-v1-onnx` | the `.onnx` + `.weights` files, `constants.npz`, `vocab.json`, `config.json` |
| `DongLao-TTS-v1-f32-gguf`, `-f16-gguf`, `-q8_0-gguf` | `student-<precision>.gguf`, `phonemes.json` |

The model cards come from `hf/*.md` and `hf/partials/*.md` (shared speed, quality, license sections). Edit them there, not in `hf_release/`.
The audio samples (`hf/samples/`, played in the cards) come from `python scripts/make_samples.py` (reference clips from the training sets, scored with UTMOS, Whisper and ReDimNet2); the speed tables from `scripts/bench.py` (raw results in `docs/bench/`). Re-run both and update `hf/partials/speed.*.md` when the model changes.
`prepare_hf.py` hard-links the files (no extra disk space) and uploads nothing. The staged folders are loadable as they are
(`DongLaoTTS.from_pretrained("hf_release/DongLao-TTS-v1")`).
Rebuild everything whenever a checkpoint changes. The speed and quality numbers in `hf/partials/` are measurements of this release (`scripts/bench.py`,
`cpp/tools/eval_quality.py`): re-measure and update them for a new model.

## Package → PyPI
```bash
make build                                  # dist/*.whl + dist/*.tar.gz, twine check
uv publish --token $PYPI_TOKEN              # or: twine upload dist/*
```
Bump `version` in `pyproject.toml` and `src/donglaotts/__init__.py`, update `CHANGELOG.md`, tag `vX.Y.Z`.
The GitHub workflow `.github/workflows/release.yml` publishes on a tag with PyPI Trusted Publishing (configure it once on pypi.org).

## Before publishing: decisions only the owners can make
1. Copyright holder line in `LICENSE` (still "DongLao-TTS contributors"). Weights license (MIT) and GitHub owner (DongLao) are decided.
2. Confirm the package name `donglaotts` is still free on PyPI.
