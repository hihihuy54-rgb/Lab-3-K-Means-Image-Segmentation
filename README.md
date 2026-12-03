# Bài tập thực hành 3: Phân đoạn ảnh bằng thuật toán K-Means (Tự cài đặt From Scratch)

Dự án Python tách module rõ ràng cho bài toán **K-Means Image Segmentation (tự viết thuật toán từ đầu)**, có thể gửi thư mục và chạy trực tiếp trên nhiều thiết bị khác nhau (Windows, macOS, Linux, Google Colab và môi trường không có giao diện đồ họa).

## Cấu trúc thư mục

- `config.py` — Cấu hình tham số mặc định và đường dẫn tương đối độc lập hệ điều hành (`SegmentationConfig`).
- `image_loader.py` — **Bước 1 & 2**: Đọc ảnh bằng Pillow (`PIL`) hoặc OpenCV (`cv2`), chuyển đổi không gian màu (`RGB`, `HSV`, `LAB`), thay đổi kích thước (resize) và trải phẳng thành mảng 2D các vector đặc trưng pixel.
- `kmeans.py` — **Bước 3 & 4**: Cài đặt thuật toán K-Means từ đầu (`KMeansSegmenter`): khởi tạo `K` tâm cụm ngẫu nhiên, gán cụm theo khoảng cách Euclidean, cập nhật tâm cụm bằng giá trị trung bình cho đến khi hội tụ, thay thế màu pixel bằng tâm cụm và reshape lại kích thước `(H, W, 3)`.
- `visualizer.py` — **Bước 5**: Hiển thị song song ảnh gốc và ảnh đã phân đoạn, đồng thời lưu kết quả vào thư mục `outputs/`.
- `main.py` — File chạy chính kết nối toàn bộ 5 bước.
- `assets/sample_landscape.png` — Ảnh phong cảnh mẫu đi kèm sẵn để chạy ngay mà không cần tải ảnh ngoài (tự động tạo lại nếu bị xóa).
- `tests/test_segmentation.py` — Bộ kiểm thử đơn vị và kiểm thử toàn luồng dùng thư viện `unittest` có sẵn của Python.

## Cài đặt trên máy khác

Yêu cầu Python 3.8 trở lên (đã kiểm tra trên Python 3.13).

```bash
pip install -r requirements.txt
```

*(Lưu ý: Trên macOS/Linux có thể dùng `python3` và `pip3`. OpenCV là tùy chọn — nếu máy có cài `opencv-python` thì có thể truyền `--backend cv2`, nếu không chương trình sẽ tự dùng Pillow.)*

## Hướng dẫn chạy

### 1. Chạy ngay với ảnh mẫu mặc định (`K=5`, `RGB`)

```bash
python main.py
```

### 2. Chạy với ảnh riêng và tùy chỉnh tham số

```bash
python main.py --image duong_dan/toi/anh_cua_ban.jpg --clusters 6 --color-space LAB --max-size 300
```

### 3. Danh sách các tham số hỗ trợ

| Tham số | Mặc định | Mô tả |
| --- | --- | --- |
| `-i, --image` | `assets/sample_landscape.png` | Đường dẫn tới ảnh đầu vào |
| `-k, --clusters` | `5` | Số lượng cụm màu `K` |
| `-c, --color-space` | `RGB` | Không gian màu phân cụm: `RGB`, `HSV` hoặc `LAB` |
| `-s, --max-size` | `256` | Kích thước tối đa của cạnh dài nhất sau khi resize |
| `--max-iter` | `100` | Số vòng lặp K-Means tối đa |
| `--tol` | `1e-4` | Ngưỡng dịch chuyển tâm cụm để xác định hội tụ |
| `--seed` | `42` | Seed ngẫu nhiên giúp kết quả tái lập giống nhau |
| `--backend` | `auto` | Thư viện đọc ảnh: `auto`, `pil` hoặc `cv2` |
| `-o, --output-dir` | `outputs` | Thư mục lưu ảnh kết quả |
| `--no-show` | `False` | Chỉ lưu ảnh ra file, không mở cửa sổ hiển thị |
| `--no-save` | `False` | Chỉ hiển thị, không lưu file kết quả ra đĩa |

### 4. Chạy bộ kiểm thử (Tests)

```bash
python -m unittest discover -s tests -v
```
