## Fixing pronunciation (JSON dictionary)

Text is turned into phonemes by [sea-g2p](https://github.com/pnnbao97/sea-g2p) before it reaches the model. When a word is read wrongly (a name, an abbreviation, a foreign word), write the right reading into `lexicon.json`; it is applied on **every run** (Python, command line, server, web UI) without changing any code.

```json
{
  "zalo": "da lô",
  "signal": "sig nal",
  "OTP": "/ˈoʊ tˈiː pˈiː/"
}
```

- A value **without slashes** is replacement text: `zalo` is read like `da lô`.
- A value **between two slashes** is the phoneme string used for exactly that word (get the original with `donglaotts phonemes "OTP"` and edit it).
- A key is a word or phrase, matched as whole words, ignoring case. An edit to the file applies to the next sentence.
- The file is `lexicon.json` in the folder you run from, or the path in the `DONGLAOTTS_LEXICON` environment variable, or `set_lexicon("path.json")` in code (`set_lexicon({...})` works too), or `--lexicon` of `donglaotts say` / `serve`.

```python
from donglaotts import DongLaoTTS

tts = DongLaoTTS.from_pretrained("{{BASE}}", device="cuda")
voice = DongLaoTTS.load_voice("giong_cua_toi.npy")

# lexicon.json is picked up automatically; the words in it are read the way you wrote them
tts.synthesize("Mã OTP của bạn là 123456, vui lòng tải ứng dụng Zalo.", voice, seed=0).save("fixed.wav")
```

Command line: `donglaotts say "Mã OTP ..." --voice me.wav --lexicon lexicon.json`. Web UI: **Settings → Pronunciation dictionary** (add, delete, save into this same file). REST: `GET` / `PUT /api/lexicon`.
