## Fix pronunciation (when text-to-phoneme gets a word wrong)

Text is turned into phonemes by [sea-g2p](https://github.com/pnnbao97/sea-g2p) before it reaches the model. If a word is read wrongly (a name, an abbreviation, a foreign word), look at the phonemes, correct them, and feed the corrected phonemes straight to the model; everything else works as usual.

1. Look at the phonemes of the sentence: `phonemize(...)` returns the phoneme string.
2. Edit the string (type it, or take the correct reading from sea-g2p: `G2P(lang="vi").convert("...")`).
3. Wrap it in `Phonemes(...)` and pass it to `synthesize` / `stream` instead of text. A `Phonemes` value is read as it is: no normalisation, no sentence splitting, no added full stop. One value is one utterance (about 20 s at most), so end it with `.`.

```python
from donglaotts import DongLaoTTS, Phonemes, phonemize

tts = DongLaoTTS.from_pretrained("{{BASE}}", device="cuda")
voice = DongLaoTTS.load_voice("my_voice.npy")

ph = phonemize("Xin chào, đây là DongLao-TTS.")
print(ph)                                               # look at it, find the wrong word
ph = ph.replace("old", "new")                            # fix the wrong part (this replace is just an example)

out = tts.synthesize(Phonemes(ph), voice, seed=0)        # also works inside synthesize_batch([Phonemes(...), ...])
out.save("fixed.wav")
```

Command line: `donglaotts say "Xin chào" --voice me.wav --show-phonemes` prints the reading; `donglaotts say "<corrected phonemes>" --voice me.wav --phonemes` speaks the corrected string. Over REST: `POST /api/phonemize`, then `POST /api/tts` with `phonemes=true`.
