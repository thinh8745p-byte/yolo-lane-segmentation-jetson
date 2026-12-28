# Phân đoạn làn đường bằng YOLO11s-seg và điều khiển xe trên Jetson Nano

Dự án phân đoạn làn đường, vạch giữa, ngã tư, biển báo và vật cản trên sa bàn mô hình bằng YOLO11s-seg, kết hợp thuật toán hậu xử lý nối liền vạch kẻ đứt khúc và triển khai vòng lặp điều khiển xe thực tế trên NVIDIA Jetson Nano.

## Kết quả chạy thực tế

Ảnh động minh họa chạy trên đoạn video di chuyển thực tế (`demo/sample_video.mp4`), kết hợp suy luận YOLO11s-seg ở độ phân giải 800px, hậu xử lý nối liền `vachgiua` và làm mượt độ tin cậy giữa các khung hình (tốc độ trung bình 14.5 FPS trên RTX 3050 Ti):

![Demo phân đoạn làn đường trên video](demo/demo_segment.gif)

Tải hoặc xem video độ phân giải đầy đủ tại [demo/demo_segment.mp4](demo/demo_segment.mp4).

Kết quả phân đoạn trên 4 bối cảnh mẫu (toàn cảnh sa bàn đủ 7 lớp, đường vòng có biển chỉ dẫn, đoạn đường có biển phân làn, đoạn đường có vật cản):

![Kết quả phân đoạn trên ảnh mẫu](demo/demo_grid.jpg)

## Các lớp phân đoạn và dữ liệu

Bộ dữ liệu gồm 1.294 ảnh huấn luyện và 153 ảnh kiểm định (validation), gán nhãn đa giác (polygon) theo chuẩn YOLO Segmentation với 9 lớp:

| ID | Tên nhãn | Ý nghĩa trên sa bàn |
| :-: | :--- | :--- |
| 0 | `Segment` | Nhãn nền/khung kế thừa từ tập dữ liệu gốc |
| 1 | `banlane` | Biển báo phân làn |
| 2 | `chidan` | Biển chỉ dẫn hướng rẽ |
| 3 | `dung` | Biển báo dừng / đèn dừng |
| 4 | `matduong` | Vùng mặt đường |
| 5 | `mepduong` | Hai bên mép đường |
| 6 | `ngatu` | Vùng giao lộ / ngã tư |
| 7 | `vachgiua` | Vạch kẻ tim đường nét đứt |
| 8 | `vatcan` | Vật cản trên làn chạy |

## Hậu xử lý nối vạch giữa và triển khai Jetson Nano

### Nối liền vạch giữa (`src/lane_postprocess.py`)

Trên thực tế, vạch tim đường là nét đứt nên mặt nạ đầu ra thường tách thành nhiều mảnh rời. Module `lane_postprocess.py` xử lý trực tiếp mặt nạ nhị phân của lớp `vachgiua`:
- Tìm các thành phần liên thông, dùng PCA ước lượng trục chính và vector tiếp tuyến tại hai đầu mút từng mảnh, kết hợp `distanceTransform` để ước lượng bề rộng vạch.
- Ghép nối các cặp đầu mút có khoảng cách nằm trong ngưỡng và góc lệch tiếp tuyến nhỏ hơn 58 độ (ưu tiên nối gần nhất bằng Union-Find để tránh tạo vòng).
- Điền dải nối theo đúng bề rộng vạch và làm mịn bằng phép đóng hình thái (`MORPH_CLOSE`).

### Điều khiển xe trên Jetson Nano (`src/jetson_controller.py`)

Để chạy ổn định trên GPU Maxwell của Jetson Nano, luồng triển khai tách biệt với chế độ hiển thị trên PC:
- Đưa kích thước suy luận về `416px`, tắt vẽ mặt nạ và `imshow`, dùng trực tiếp tọa độ bounding box thay vì giải mã polygon `masks.xy`.
- Ưu tiên nạp `weights/best.engine` (TensorRT xuất trực tiếp trên Jetson) nếu có, nếu chưa sẽ dùng `weights/best.pt`.
- Đọc camera trên luồng nền (`CameraNgam`), bỏ qua khung hình cũ bằng `grab()` để giảm độ trễ.
- Bộ quyết định theo thứ tự ưu tiên: dừng tại ngã tư có biển dừng, né vật cản, cua theo biển chỉ dẫn, bám tâm làn (`vachgiua` hoặc trung điểm hai `mepduong`), rồi mới đi thẳng. Góc lái làm tròn theo bước 6 độ và xác nhận qua 2 khung hình liên tiếp để tránh rung servo.
- Giao tiếp phần cứng: servo lái qua UART `/dev/ttyTHS1` (`#1P<xung>T<ms>`), 2 động cơ DC qua cầu H L298N, 4 LED trạng thái (GPIO BCM) và màn hình LCD 16x2 I2C (`0x27`). Sơ đồ nối chân đầy đủ nằm tại [docs/jetson_pinout.md](docs/jetson_pinout.md).

## Kết quả huấn luyện

Mô hình YOLO11s-seg được fine-tune ở kích thước `imgsz=800`, bộ tối ưu `Adam` (`lr0=0.0004`, `cos_lr=True`, `freeze=10`), tắt `fliplr` và `mosaic` để giữ nguyên bố cục làn đường.

Các chỉ số tốt nhất trên tập validation (run `vach_xe`, 16 epochs):

| Chỉ số | Box (B) | Mask (M) |
| :--- | :---: | :---: |
| Precision | 0.9862 | - |
| Recall | 0.9936 | - |
| mAP@0.50 | 0.9897 | 0.9853 |
| mAP@0.50:0.95 | 0.9273 | 0.8418 |

Đồ thị huấn luyện Box và Mask:

![Đồ thị huấn luyện](results/results.png)

Ma trận nhầm lẫn chuẩn hóa và đường cong Precision-Recall:

| Ma trận nhầm lẫn | Box PR Curve | Mask PR Curve |
| :---: | :---: | :---: |
| ![Confusion Matrix](results/confusion_matrix.png) | ![Box PR](results/box_pr_curve.png) | ![Mask PR](results/mask_pr_curve.png) |

## Cấu trúc thư mục

```text
yolo-lane-segmentation-jetson/
├── configs/
│   └── dataset.yaml            # Khai báo đường dẫn và 9 lớp phân đoạn
├── demo/
│   ├── sample_images/          # 4 ảnh test mẫu theo từng tình huống
│   ├── sample_video.mp4        # Đoạn video gốc 10 giây để chạy thử
│   ├── demo_grid.jpg           # Ảnh tổng hợp kết quả phân đoạn & nối vạch
│   ├── demo_segment.gif        # Ảnh động xem nhanh kết quả video
│   └── demo_segment.mp4        # Video kết quả phân đoạn có hiển thị FPS
├── docs/
│   └── jetson_pinout.md        # Bảng nối chân Header J41 cho Jetson Nano
├── results/
│   ├── results.png             # Đồ thị huấn luyện Box & Mask
│   ├── confusion_matrix.png    # Ma trận nhầm lẫn chuẩn hóa
│   ├── box_pr_curve.png        # Đường cong PR cho Box
│   └── mask_pr_curve.png       # Đường cong PR cho Mask
├── src/
│   ├── lane_postprocess.py     # Thuật toán nối vạch giữa đứt khúc (PCA + Morphology)
│   ├── train.py                # Script huấn luyện / fine-tune YOLO11s-seg
│   ├── infer_image.py          # Phân đoạn trên ảnh hoặc thư mục ảnh
│   ├── infer_video.py          # Phân đoạn trên video, làm mượt confidence, xuất MP4
│   ├── infer_camera.py         # Phân đoạn trực tiếp từ camera USB
│   └── jetson_controller.py    # Vòng lặp điều khiển xe thực tế trên Jetson Nano
├── weights/
│   └── best.pt                 # Trọng số đã huấn luyện sẵn
├── requirements.txt
└── requirements-jetson.txt
```

## Cài đặt và cách chạy

### Trên máy tính (PC / Laptop)

```bash
pip install -r requirements.txt
```

Chạy phân đoạn trên 4 ảnh mẫu (lưu vào `outputs/images/`):

```bash
python src/infer_image.py
```

Chạy phân đoạn trên video mẫu và xuất ra `outputs/segment_result.mp4` (thêm `--show` để mở cửa sổ xem trực tiếp):

```bash
python src/infer_video.py --show
```

Chạy trực tiếp qua camera USB:

```bash
python src/infer_camera.py --camera 0
```

Huấn luyện hoặc fine-tune lại trên bộ dữ liệu của bạn:

```bash
python src/train.py --data configs/dataset.yaml --weights yolo11s-seg.pt --epochs 16 --imgsz 800
```

### Triển khai trên NVIDIA Jetson Nano

Cài thêm các thư viện giao tiếp phần cứng và cấp quyền cổng UART cho servo:

```bash
pip install -r requirements.txt -r requirements-jetson.txt
sudo systemctl disable --now nvgetty
sudo chmod 666 /dev/ttyTHS1
```

Khởi chạy vòng lặp điều khiển xe (nhấn `Ctrl+C` để dừng động cơ và đưa servo về góc thẳng 95 độ):

```bash
python3 src/jetson_controller.py
```
