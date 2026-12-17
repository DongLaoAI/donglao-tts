[English](../DATA.md) | **Tiếng Việt**

# Quy trình dữ liệu

Huấn luyện cần các cặp (giọng nói, transcript) có mốc thời gian theo từ, được mã hóa thành latent một lần.

```
my.jsonl --align--> my_aligned.jsonl --pack--> data/my/{pack/, train_packed.jsonl, valid_aligned.jsonl}
                                       --phonemize--> data/my/phones_{train,valid}.*
```

## 1. Manifest
Mỗi dòng một JSON:
```json
{"path": "/abs/clip.wav", "duration": 7.2, "transcript": "xin chào các bạn", "lang": "vi", "speaker": "spk01"}
```
`lang` (`vi`|`en`) là tùy chọn: nếu thiếu, dòng được coi là tiếng Việt khi transcript có chữ cái tiếng Việt.
`speaker` là tùy chọn; có từ 4 người nói trở lên thì tập validation được tách theo người nói.
Hãy viết transcript đúng như được đọc (số, đơn vị, viết tắt viết thành chữ): mô hình đọc văn bản theo nghĩa đen.

## 2. Align (mốc thời gian theo từ)
```bash
donglaotts align data/my.jsonl data/my_aligned.jsonl --model <hf-wav2vec2-ctc-model> --device cuda
```
Căn chỉnh cưỡng bức bằng CTC. Mặc định `facebook/wav2vec2-base-960h` chỉ dùng cho tiếng Anh: hãy chọn một model `Wav2Vec2ForCTC` mức ký tự
cho ngôn ngữ của bạn (công cụ sẽ dừng kèm gợi ý khi hầu như không căn chỉnh được câu nào). `--resume` để tiếp tục lần chạy bị ngắt.
Cần `pip install "donglaotts[data]"`.

## 3. Pack (mã hóa thành latent)
```bash
donglaotts pack data/my_aligned.jsonl --out data/my --num-valid 200
```
Mã hóa mọi đoạn bằng codec đóng băng vào `pack/*.lat.bin` (float32 [frames, 64]), đo độ dài nối (stitch) cho encoder này và ghi
`train_packed.jsonl` cùng `valid_aligned.jsonl`. Mã hóa là bước chậm nhất: chỉ chạy một lần.

## 4. Phonemize
```bash
donglaotts phonemize --train data/my/train_packed.jsonl --out-train data/my/phones_train \
                     --valid data/my/valid_aligned.jsonl --out-valid data/my/phones_valid \
                     --vocab weights/v1/pytorch/phonemes.json
```
Dùng lại bảng 73 ký hiệu đã phát hành (bắt buộc nếu muốn fine-tune checkpoint đã phát hành; nếu file không tồn tại thì bảng mới được tạo).
Kết quả được đối chiếu với kết quả sea-g2p chạy trực tiếp.

Các đường dẫn `data/my/...` là những gì `configs/train/*.yaml` mong đợi.
