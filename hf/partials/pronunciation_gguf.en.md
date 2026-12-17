## Fix pronunciation (when text-to-phoneme gets a word wrong)

Text is turned into phonemes by [sea-g2p](https://github.com/pnnbao97/sea-g2p) before it reaches the model. If a word is read wrongly (a name, an abbreviation, a foreign word), look at the phonemes, correct them, and feed the corrected phonemes straight to the model; everything else works as usual.

1. Look at the phonemes of the sentence: `phonemize(...)` returns the phoneme string.
2. Edit the string (type it, or take the correct reading from sea-g2p: `G2P(lang="vi").convert("...")`).
3. Wrap it in `Phonemes(...)` and pass it to `synthesize` / `stream` instead of text. A `Phonemes` value is read as it is: no normalisation, no sentence splitting, no added full stop. One value is one utterance (about 20 s at most), so end it with `.`.

```python
from donglaotts import phonemize          # chỉ để lấy phoneme; needs sea-g2p

ph = phonemize("Xin chào, đây là DongLao-TTS.")
print(ph)
ph = ph.replace("old", "new")              # fix the wrong part (this replace is just an example)

wav, info = tts.synthesize_phonemes(ph, voice, seed=0)     # tts, voice, sf: as in the Python API section; there is also tts.stream_phonemes(...)
sf.write("fixed.wav", wav, tts.sample_rate)
```
