# Chính sách bảo mật / Security policy

**Tiếng Việt** · [English](#english)

## Báo lỗi bảo mật

Nếu bạn phát hiện lỗ hổng trong DongLao-TTS (mã nguồn, server `donglaotts serve`, giao diện web, runtime C++, gói pip), vui lòng
**không mở issue công khai**. Hãy gửi email tới **nguyenyhop1999@gmail.com** với tiêu đề bắt đầu bằng `[DongLao-TTS security]` và nêu:

- phiên bản (`pip show donglaotts`) và hệ điều hành;
- mô tả lỗ hổng và tác động có thể xảy ra;
- các bước tái hiện (lệnh, request, file mẫu nếu có);
- gợi ý cách sửa, nếu bạn có.

Chúng tôi sẽ xác nhận đã nhận báo cáo, trao đổi cách xử lý với bạn và công bố bản vá trước khi công khai chi tiết. Xin vui lòng
chưa công khai lỗ hổng cho đến khi bản vá được phát hành.

## Phiên bản được hỗ trợ

| Phiên bản | Hỗ trợ bản vá bảo mật |
|---|---|
| 1.x (bản mới nhất) | có |
| nhỏ hơn 1.0 | không |

## Phạm vi

Trong phạm vi: server REST và giao diện web, xử lý file âm thanh tải lên, tải weight từ Hugging Face, runtime ONNX và C++,
workflow CI/CD của repo.
Ngoài phạm vi: lỗi của thư viện bên thứ ba (hãy báo cho dự án đó), việc dùng giọng nói của người khác khi chưa được đồng ý
(xem mục Giới hạn trong README), và các cấu hình triển khai không theo khuyến nghị bên dưới.

## Khuyến nghị khi triển khai server

- Mặc định server chỉ nghe `127.0.0.1`. Nếu mở ra mạng (`--host 0.0.0.0`) thì **luôn đặt khóa API** và đặt sau HTTPS (reverse proxy).
- Truyền khóa qua biến môi trường `DONGLAOTTS_API_KEY` thay vì `--api-key` (tham số dòng lệnh hiện trong danh sách tiến trình).
- Server từ chối request chéo nguồn (header `Origin` khác `Host`); reverse proxy phải giữ nguyên header `Host`.
- Khi không đặt `--api-key`, header `Host` phải là địa chỉ IP, tên không có dấu chấm (`localhost`) hoặc nằm trong `DONGLAOTTS_ALLOWED_HOSTS` (chống DNS rebinding).
- Chỉ tải weight từ nguồn bạn tin cậy (repo Hugging Face chính thức của dự án).

---

## English

### Reporting a vulnerability

If you find a vulnerability in DongLao-TTS (source code, the `donglaotts serve` server, the web UI, the C++ runtime, the pip package),
please **do not open a public issue**. Email **nguyenyhop1999@gmail.com** with a subject starting with `[DongLao-TTS security]` and include:

- the version (`pip show donglaotts`) and your operating system;
- a description of the issue and its possible impact;
- steps to reproduce (commands, requests, sample files if any);
- a suggested fix, if you have one.

We will acknowledge the report, work out the fix with you and release a patch before details are made public. Please keep the
issue private until a fix is released.

### Supported versions

| Version | Security fixes |
|---|---|
| 1.x (latest) | yes |
| below 1.0 | no |

### Scope

In scope: the REST server and web UI, handling of uploaded audio, downloading weights from Hugging Face, the ONNX and C++ runtimes,
the repository's CI/CD workflows.
Out of scope: bugs in third-party libraries (report them to those projects), use of someone's voice without their consent
(see Limitations in the README), and deployments that ignore the recommendations below.

### Deployment recommendations

- The server listens on `127.0.0.1` by default. If you expose it (`--host 0.0.0.0`), **always set an API key** and put it behind HTTPS (reverse proxy).
- Pass the key with the `DONGLAOTTS_API_KEY` environment variable rather than `--api-key` (command-line arguments show up in the process list).
- The server refuses cross-origin requests (an `Origin` that differs from `Host`); a reverse proxy must keep the original `Host` header.
- Without `--api-key` the `Host` header must be an IP address, a name without a dot (`localhost`) or a name listed in `DONGLAOTTS_ALLOWED_HOSTS` (against DNS rebinding).
- Only download weights from sources you trust (the project's official Hugging Face repositories).
