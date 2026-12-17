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
| DELETE | `/api/voices/{name}` | xóa giọng đã lưu |
| POST | `/api/tts` | tổng hợp (các trường form bên dưới) |
| POST | `/v1/audio/speech` | kiểu OpenAI: JSON `{model, input, voice, response_format, speed, seed}` |

Các trường form của `/api/tts`: `text` (bắt buộc); `voice` (tên giọng đã lưu) **hoặc** `reference` (tải lên đoạn giọng mẫu, chỉ dùng cho yêu cầu này);
`variant` (`student`|`teacher`), `temperature` (0,05–1,5), `cfg` (1–4), `seed`, `eos_threshold`, `max_seconds` (1–30),
`format` (`wav`|`flac`), `lang` (`auto`|`vi`|`en`, ngôn ngữ cho bước chuyển phoneme; `auto` = tiếng Việt nếu văn bản có chữ tiếng Việt),
`speed` (0,5–2,0), `pitch` (−12…12 bán cung), `volume` (0–2, có giới hạn đỉnh). Tốc độ, cao độ, âm lượng được xử lý trên âm thanh sau khi tạo
(WSOLA kéo giãn thời gian + resample, chỉ numpy); bản thân mô hình không điều khiển được các đại lượng này, nên thay đổi lớn sẽ nghe kém tự nhiên. Header phản hồi: `X-Audio-Seconds`, `X-EOS-Fired`, `X-Chunks`.
Giá trị mặc định khi bỏ trống: student temperature 0,5 / cfg 1,0; teacher 0,7 / cfg 2,0.
Lỗi trả JSON `{"detail": ...}` với mã 400 (đầu vào sai), 401 (key), 413 (tải lên quá lớn), 422 (không hợp lệ).

## Giọng có sẵn

`GET /api/presets` liệt kê các giọng đã đặt tên (`id`, `name`, `gender`, `age`, `pitch`, `region`); dùng bằng `voice=preset:<id>` trong `/api/tts` (và `voice` của `/v1/audio/speech`).
`GET /api/presets/{id}/audio` trả về đoạn gốc (flac). `POST /api/presets/{id}/region` với `region=bac|nam|` (để trống là xóa) lưu nhãn vùng miền trong thư mục voices.
```bash
curl -s localhost:8000/api/presets | head -c 300
curl -s -X POST localhost:8000/api/tts -F "text=Xin chào các bạn." -F voice=preset:hoang-nam -o hello.wav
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
