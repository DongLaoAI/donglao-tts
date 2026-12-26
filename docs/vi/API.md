[English](../API.md) | **Tiếng Việt**

# REST API

```bash
pip install "donglaotts[serve]"
donglaotts serve --weights weights/v1 [--variants student,teacher] [--host 0.0.0.0] [--port 8000] [--api-key KEY]
```

- Giao diện web: `http://HOST:PORT/` · tài liệu OpenAPI tương tác: `/docs`.
- Mặc định không bật xác thực. Với `--api-key KEY` (hoặc biến môi trường `DONGLAOTTS_API_KEY`), mọi lệnh gọi `/api/*` và `/v1/*` cần
  `Authorization: Bearer KEY`; `/health` và trang web vẫn mở (trang web sẽ hỏi key).
- Audio trả về là mono 24 kHz (wav hoặc flac). Mỗi yêu cầu bị giới hạn `--max-chars` ký tự (mặc định 2000).
- Bind `0.0.0.0` là mở server ra ngoài: hãy đặt API key và đặt sau HTTPS (reverse proxy).

| Method | Đường dẫn | Mục đích |
|---|---|---|
| GET | `/health` | kiểm tra sống |
| GET | `/api/info` | phiên bản, các mô hình đã nạp và tham số lấy mẫu mặc định |
| GET | `/api/voices` | tên các giọng đã lưu |
| POST | `/api/voices` | form `name`, file `file`: lưu một giọng (đoạn giọng mẫu) |
| GET | `/api/voices/{name}/audio` | đoạn giọng mẫu đã lưu |
| POST | `/api/voices/{name}/rename` | Đổi tên giọng đã lưu bằng trường `new_name`. Trả về 409 nếu tên đã tồn tại. |
| DELETE | `/api/voices/{name}` | xóa giọng đã lưu |
| POST | `/api/tts` | tổng hợp (các trường form bên dưới) |
| POST | `/v1/audio/speech` | kiểu OpenAI: JSON `{model, input, voice, response_format, speed, seed}` |
| GET · PUT | `/api/lexicon` | từ điển phát âm `{"entries": {"zalo": "da lô", "OTP": "/phoneme/"}}`; PUT thay toàn bộ (file `--lexicon`, mặc định `lexicon.json`) và áp dụng từ yêu cầu kế tiếp |
| GET | `/api/outputs` | các audio server đã tạo, mới nhất trước (`limit`, `offset`): id, văn bản, giọng, model, thời lượng, cấu hình |
| GET | `/api/outputs/{id}` · `/api/outputs/{id}/audio` | thông tin một mục · file audio đúng như đã trả về |
| DELETE | `/api/outputs/{id}` · `/api/outputs` | xóa một mục · xóa tất cả |

Các trường form của `/api/tts`: `text` (bắt buộc); `voice` (tên giọng đã lưu) **hoặc** `reference` (tải lên đoạn giọng mẫu, chỉ dùng cho yêu cầu này);
`variant` (`student`|`teacher`), `temperature` (0,05–1,5), `cfg` (1–4), `seed`, `eos_threshold`, `max_seconds` (1–30),
`format` (`wav`|`flac`|`mp3`; MP3 bitrate thay đổi, nhẹ, có nén mất dữ liệu), `lang` (`auto`|`vi`|`en`, ngôn ngữ cho bước chuyển phoneme; `auto` = tiếng Việt nếu văn bản có chữ tiếng Việt),
`sample_rate` (`24000` mặc định = đầu ra gốc của mô hình, hoặc `48000` = mở rộng băng thông bằng DongLao-AudioSR, cần `pip install "donglaotts[sr]"`; header `X-Sample-Rate` cho biết tần số thực; 501 nếu chưa cài gói, 503 nếu không tải được mô hình), `speed` (0,5–2,0), `pitch` (−12…12 bán cung), `volume` (0–2, có giới hạn đỉnh). Tốc độ, cao độ, âm lượng được xử lý trên âm thanh sau khi tạo
(WSOLA kéo giãn thời gian + resample, chỉ numpy); bản thân mô hình không điều khiển được các đại lượng này, nên thay đổi lớn sẽ nghe kém tự nhiên. Header phản hồi: `X-Audio-Seconds`, `X-EOS-Fired`, `X-Chunks`, `X-Output-Id` (id của audio đã được lưu, xem bên dưới).

**Khoảng nghỉ trong văn bản dài.** Văn bản dài được đọc từng câu và giữa các câu có khoảng lặng theo dấu kết thúc câu:
`pause_sentence_ms` (sau `. ! ? …`, mặc định 400), `pause_paragraph_ms` (sau dấu xuống dòng, mặc định 700), `pause_clause_ms` (chỗ cắt
tại dấu phẩy khi một câu dài hơn giới hạn đoạn, mặc định 220). Mỗi giá trị từ 0 đến 5000 ms; bỏ trống để dùng mặc định, `0` là không nghỉ.
Giá trị mặc định có trong `GET /api/info` (`pauses_ms`). Python: `tts.synthesize(text, voice, pauses={"sentence": 500, "paragraph": 900})`,
ONNX `tts.synthesize_long(..., pauses=...)`, CLI `donglaotts say --pause-sentence 500 --pause-paragraph 900`.

**Server lưu gì.** Mỗi audio được tạo đều được ghi vào `--outputs-dir` (mặc định `outputs/`) cùng cấu hình, nên lịch sử còn nguyên sau khi
khởi động lại và có thể lấy lại file theo id (`GET /api/outputs/{id}/audio`); `--max-outputs` (mặc định 1000) xóa các mục cũ nhất,
`--outputs-dir ""` là không lưu. Giọng đã lưu nằm trong `--voices-dir` (`voices/`); prompt đã mã hóa của từng giọng được cache ở
`voices/_latents/` để không phải mã hóa lại ở mỗi yêu cầu (mã hóa lại khi bạn tải giọng đó lên lần nữa). Lịch sử trên giao diện web đọc từ
các file này nên không mất khi đổi trình duyệt hay máy.
Giá trị mặc định khi bỏ trống: student temperature 0,5 / cfg 1,0; teacher 0,7 / cfg 2,0.
Lỗi trả JSON `{"detail": ...}` với mã 400 (đầu vào sai), 401 (key), 413 (tải lên quá lớn), 422 (không hợp lệ).

## Giọng có sẵn

`GET /api/library` liệt kê 655 giọng có sẵn (`id`, `name`, `gender`, `lang`, `region`, `desc`) và `default` là id giọng mặc định. Chỉ cần truyền `id`: `voice=<id>` trong `/api/tts` (và `voice` của `/v1/audio/speech`); server không cho lưu giọng riêng trùng id đó, dạng cũ `preset:<id>` vẫn dùng được.
`GET /api/library/{id}/audio` trả về đoạn nghe thử (MP3, khoảng 20 KB). `POST /api/library/{id}/region` với `region=bac|trung|nam|` (để trống là xóa) gán vùng miền cho giọng chưa có nhãn, lưu trong thư mục voices. (`/api/presets*` là tên cũ của các đường dẫn này.)
```bash
curl -s localhost:8000/api/library | head -c 300
curl -s -X POST localhost:8000/api/tts -F "text=Xin chào các bạn." -F voice=bich-tinh -o hello.wav
```

## Sửa phát âm qua REST

`POST /api/phonemize` (form: `text`, tùy chọn `lang` = auto | vi | en) trả `{"phonemes": "..."}`: cách đọc mô hình sẽ dùng (sea-g2p). Sửa lại rồi gọi
`POST /api/tts` với `text=<phoneme đã sửa>` và `phonemes=true`: chuỗi được đọc nguyên văn (không chuẩn hóa, không tách câu; một phát ngôn, tối đa khoảng 20 s).
```bash
curl -s -X POST localhost:8000/api/phonemize -F "text=Xin chào, đây là DongLao-TTS."
curl -s -X POST localhost:8000/api/tts -F "text=<phoneme đã sửa>" -F phonemes=true -F voice=me -o fixed.wav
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

Lưu ý khi chạy thật: mỗi mô hình tổng hợp từng yêu cầu một (GPU); để mở rộng hãy chạy nhiều tiến trình sau một load balancer.
Đặt timeout phía client và thử lại khi gặp 5xx; không ghi log audio giọng mẫu.
