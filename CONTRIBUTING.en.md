[Tiếng Việt](CONTRIBUTING.md) | **English**

# Contributing

```bash
git clone https://github.com/DongLaoAI/donglao-tts && cd donglao-tts
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
make check        # ruff + pytest
```

- Keep the code small and typed; run `make fmt` before committing.
- Tests live in `tests/`; the release-parity test is skipped unless `weights/v1` exists.
- Large changes (new architecture, new data format): open an issue first. New model generations get their own
  `configs/` and release folder (`weights/v2`...) instead of changing v1 behaviour.
- README and docs exist in English (default) and Vietnamese: when you change one, update the other.
- Do not commit weights, audio, or datasets.
