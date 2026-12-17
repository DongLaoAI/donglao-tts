## Giới thiệu

**DongLao-TTS** đọc văn bản thành giọng nói theo **giọng của bất kỳ ai** chỉ từ một đoạn ghi âm mẫu khoảng 5 giây, không cần huấn luyện lại.
Hỗ trợ **tiếng Việt, tiếng Anh và câu trộn hai thứ tiếng** (ví dụ "Xin chào, let's start the meeting at nine").

- **Hai mô hình:** *student* (nhẹ, nhanh, dùng mặc định) và *teacher* (chất lượng cao nhất).
- **Chạy ở nhiều nơi:** GPU hoặc CPU; có bản không cần PyTorch (ONNX, C++/GGUF), hỗ trợ streaming.
- **Mã nguồn đầy đủ** (huấn luyện, suy luận, REST API, giao diện web): https://github.com/DongLaoAI/donglao-tts
