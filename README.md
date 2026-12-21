# Morse Hand

Nhập mã Morse bằng cách chạm các đầu ngón tay trước webcam. Morse Hand dùng MediaPipe để theo dõi một bàn tay và OpenCV để hiển thị hình ảnh, bảng Morse và văn bản đã giải mã. Ứng dụng xử lý khung hình tại máy, không ghi hình và không gửi nội dung nhập ra mạng.

## Thử ngay, không cần webcam

```powershell
py -3.12 main.py --demo
```

Kết quả: `SOS`. Chế độ demo và kiểm thử logic chỉ dùng thư viện chuẩn của Python.

## Cài đặt trên Windows

Cần Python 3.12 (64-bit) và webcam. Từ thư mục repo, mở PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "hand_landmarker.task"
.\.venv\Scripts\python.exe main.py
```

`hand_landmarker.task` là [model Hand Landmarker của Google](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python), tải riêng và không commit vào repo. Nếu đã có file model từ bản cũ, có thể giữ file đó hoặc chỉ đường dẫn bằng `--model`.

## Điều khiển

Chạm ngón cái vào một ngón khác, rồi tách ra trước lần nhập tiếp theo. Chỉ dùng một bàn tay trong khung hình.

| Cử chỉ | Phím | Hành động |
| --- | --- | --- |
| Ngón trỏ | `.` | Thêm dấu chấm |
| Ngón giữa | `-` | Thêm dấu gạch |
| Ngón áp út, chạm một lần | Enter | Xác nhận ký tự |
| Ngón áp út, chạm hai lần nhanh | Space | Thêm khoảng trắng |
| Ngón út, chạm rồi thả | Backspace | Xóa dấu cuối hoặc ký tự cuối |
| Ngón út, giữ ít nhất một giây | `X` (phím thường) | Xóa tất cả |
| | `Q` hoặc Esc | Thoát |

Ví dụ: để nhập **HI**, nhập `....`, xác nhận, rồi nhập `..` và xác nhận.

- Nếu mở nhầm webcam, thử `--camera 1`.
- Mặc định nhận tay trái hoặc phải. Có thể chọn `--hand Right` hoặc `--hand Left`.
- Ứng dụng giảm ảnh nhận diện xuống tối đa 640 px chiều ngang, giữ riêng kích thước khung hiển thị. Nếu muốn giữ thêm chi tiết, thử `--inference-width 960` hoặc dùng `0` để không thu nhỏ.
- `--pinch-threshold` tính theo kích thước lòng bàn tay, không theo số pixel cố định. Tăng nhẹ nếu khó chạm, giảm nếu hay nhập nhầm.

## Kiểm thử

```powershell
py -3.12 -m unittest discover -s tests -v
```

`gestures.py` xử lý chạm/nhả và thời gian độc lập với webcam; `hand_detector.py` chuyển khung hình sang MediaPipe VIDEO; `morse_engine.py` và `morse_dict.py` giải mã; `ui_renderer.py` vẽ lớp hiển thị; `main.py` kết nối các phần.
