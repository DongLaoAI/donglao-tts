**English** | [Tiếng Việt](vi/API.md)

# REST API

```bash
pip install "donglaotts[serve]"
donglaotts serve --weights weights/v1 [--variants student,teacher] [--host 0.0.0.0] [--port 8000] [--api-key KEY]
```

- Web UI: `http://HOST:PORT/` · interactive OpenAPI docs: `/docs`.
- Auth is off by default. With `--api-key KEY` (or env `DONGLAOTTS_API_KEY`) every `/api/*` and `/v1/*` call needs
  `Authorization: Bearer KEY`; `/health` and the web page stay open (the UI asks for the key).
- Output audio is 24 kHz mono (wav or flac). Requests are limited to `--max-chars` characters (default 2000).
- Binding to `0.0.0.0` exposes the server: set an API key and put it behind HTTPS (reverse proxy).

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness |
| GET | `/api/info` | version, loaded models and their default sampling parameters |
| GET | `/api/voices` | names of saved voices |
| POST | `/api/voices` | form `name`, file `file`: save a voice (reference clip) |
| GET | `/api/voices/{name}/audio` | the saved reference clip |
| POST | `/api/voices/{name}/rename` | form `new_name` renames a saved voice. An existing name returns 409. |
| DELETE | `/api/voices/{name}` | delete a saved voice |
| POST | `/api/tts` | synthesise (form fields below) |
| POST | `/v1/audio/speech` | OpenAI-style: JSON `{model, input, voice, response_format, speed, seed}` |
| GET · PUT | `/api/lexicon` | the pronunciation dictionary `{"entries": {"zalo": "da lô", "OTP": "/phonemes/"}}`; PUT replaces it (file `--lexicon`, default `lexicon.json`) and applies to the next request |
| GET | `/api/outputs` | audio the server generated, newest first (`limit`, `offset`): id, text, voice, model, seconds, settings |
| GET | `/api/outputs/{id}` · `/api/outputs/{id}/audio` | one item's metadata · the audio file exactly as it was returned |
| DELETE | `/api/outputs/{id}` · `/api/outputs` | delete one · delete all |

`/api/tts` form fields: `text` (required); `voice` (saved name) **or** `reference` (clip upload, this request only);
`variant` (`student`|`teacher`), `temperature` (0.05–1.5), `cfg` (1–4), `seed`, `eos_threshold`, `max_seconds` (1–30),
`format` (`wav`|`flac`|`mp3`; MP3 is variable bitrate, small, lossy), `lang` (`auto`|`vi`|`en`, the phonemizer language; `auto` = Vietnamese if the text has Vietnamese letters),
`sample_rate` (`24000` default = the model's own output, or `48000` = bandwidth extension with DongLao-AudioSR, needs `pip install "donglaotts[sr]"`; the response header `X-Sample-Rate` tells which; 501 if the extra is missing, 503 if the model cannot be loaded), `speed` (0.5–2.0), `pitch` (−12…12 semitones), `volume` (0–2, peak-limited). Speed, pitch and volume act on the audio after synthesis
(WSOLA time stretching + resampling, numpy only); the model has no such control of its own, so large changes sound processed. Response headers: `X-Audio-Seconds`, `X-EOS-Fired`, `X-Chunks`, `X-Output-Id` (the id under which the audio was kept, see below).

**Pauses in long text.** A long text is read one sentence at a time and silence is put between them, by what ended the sentence:
`pause_sentence_ms` (after `. ! ? …`, default 400), `pause_paragraph_ms` (after a line break, default 700), `pause_clause_ms` (where a sentence
longer than the chunk limit is cut at a comma, default 220). Each is 0–5000 ms; leave it out for the default, `0` for no silence. The
defaults are in `GET /api/info` (`pauses_ms`). Python: `tts.synthesize(text, voice, pauses={"sentence": 500, "paragraph": 900})`,
ONNX `tts.synthesize_long(..., pauses=...)`, CLI `donglaotts say --pause-sentence 500 --pause-paragraph 900`.

**What the server keeps.** Every generated audio is written to `--outputs-dir` (default `outputs/`) with its settings, so the history
survives a restart and the file can be fetched again by id (`GET /api/outputs/{id}/audio`); `--max-outputs` (default 1000) deletes the oldest,
`--outputs-dir ""` keeps nothing. Saved voices live in `--voices-dir` (`voices/`); the encoded prompt of each saved voice is cached
in `voices/_latents/` so it is not re-encoded on every request (it is encoded again when you upload the voice again). The web UI history
reads from these files, so it also survives a browser or machine change.
Defaults when omitted: student temperature 0.5 / cfg 1.0, teacher 0.7 / cfg 2.0.
Errors are JSON `{"detail": ...}` with 400 (bad input), 401 (key), 413 (upload too large), 422 (validation).

## Built-in voices

`GET /api/library` lists the 655 built-in voices (`id`, `name`, `gender`, `lang`, `region`, `desc`) and the `default` voice id. Pass just the `id` as `voice=<id>` in `/api/tts` (and as `voice` of `/v1/audio/speech`); the server does not let you save a voice under such an id, and the old form `preset:<id>` still works.
`GET /api/library/{id}/audio` returns the preview clip (MP3, about 20 KB). `POST /api/library/{id}/region` with `region=bac|trung|nam|` (empty clears) stores a regional label for a voice that has none, in the voices folder. (`/api/presets*` are the old names of these routes.)
```bash
curl -s localhost:8000/api/library | head -c 300
curl -s -X POST localhost:8000/api/tts -F "text=Xin chào các bạn." -F voice=bich-tinh -o hello.wav
```

## Fixing pronunciation over REST

`POST /api/phonemize` (form: `text`, optional `lang` = auto | vi | en) returns `{"phonemes": "..."}`: the reading the model would use (sea-g2p). Correct it, then call
`POST /api/tts` with `text=<corrected phonemes>` and `phonemes=true`: the string is spoken as it is (no normalisation, no sentence splitting; one utterance, about 20 s at most).
```bash
curl -s -X POST localhost:8000/api/phonemize -F "text=Xin chào, đây là DongLao-TTS."
curl -s -X POST localhost:8000/api/tts -F "text=<corrected phonemes>" -F phonemes=true -F voice=me -o fixed.wav
```

## curl

```bash
curl -F name=me -F file=@my_voice.wav http://localhost:8000/api/voices
curl -F text="Xin chào các bạn" -F voice=me -o out.wav http://localhost:8000/api/tts
curl -F text="Hello" -F reference=@my_voice.wav -F seed=0 -o out.wav http://localhost:8000/api/tts
curl -H "Authorization: Bearer KEY" http://localhost:8000/api/voices
curl http://localhost:8000/v1/audio/speech -H "Content-Type: application/json" \
     -d '{"model":"student","input":"Xin chào","voice":"me"}' -o out.wav
```

## Python (requests)

```python
import requests
r = requests.post("http://localhost:8000/api/tts",
                  data={"text": "Xin chào, let's start.", "voice": "me", "seed": 0},
                  headers={"Authorization": "Bearer KEY"}, timeout=120)
r.raise_for_status()
open("out.wav", "wb").write(r.content)
```

Production notes: calls are synthesised one at a time per model (GPU); scale by running several processes behind a
load balancer. Add client-side timeouts and retries on 5xx; do not log reference audio.
