**English** | [Tiếng Việt](vi/DATA.md)

# Data pipeline

Training needs (speech, transcript) pairs with word timestamps, encoded to latents once.

```
my.jsonl --align--> my_aligned.jsonl --pack--> data/my/{pack/, train_packed.jsonl, valid_aligned.jsonl}
                                       --phonemize--> data/my/phones_{train,valid}.*
```

## 1. Manifest
One JSON per line:
```json
{"path": "/abs/clip.wav", "duration": 7.2, "transcript": "xin chào các bạn", "lang": "vi", "speaker": "spk01"}
```
`lang` (`vi`|`en`) is optional: without it a row counts as Vietnamese when its transcript has a Vietnamese letter.
`speaker` is optional; with ≥ 4 speakers the validation rows are held out by speaker.
Write the transcript the way it is spoken (numbers, units and abbreviations spelled out): the model reads text literally.

## 2. Align (word timestamps)
```bash
donglaotts align data/my.jsonl data/my_aligned.jsonl --model <hf-wav2vec2-ctc-model> --device cuda
```
CTC forced alignment. The default `facebook/wav2vec2-base-960h` is English only: pick a char-level `Wav2Vec2ForCTC`
model for your language (the tool aborts with a hint when almost nothing aligns). `--resume` continues an interrupted run.
Needs `pip install "donglaotts[data]"`.

## 3. Pack (encode to latents)
```bash
donglaotts pack data/my_aligned.jsonl --out data/my --num-valid 200
```
Encodes every clip with the frozen codec into `pack/*.lat.bin` (float32 [frames, 64]), measures the stitch length for
this encoder, and writes `train_packed.jsonl` and `valid_aligned.jsonl`. Encoding is the slow step: run it once.

## 4. Phonemize
```bash
donglaotts phonemize --train data/my/train_packed.jsonl --out-train data/my/phones_train \
                     --valid data/my/valid_aligned.jsonl --out-valid data/my/phones_valid \
                     --vocab weights/v1/pytorch/phonemes.json
```
Reuses the released 73-symbol vocabulary (required to fine-tune the released checkpoints; a new vocabulary is built if the
file is missing). The result is checked against the live sea-g2p reading.

The paths `data/my/...` are what `configs/train/*.yaml` expect.
