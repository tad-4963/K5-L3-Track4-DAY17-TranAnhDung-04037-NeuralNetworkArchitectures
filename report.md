# Báo cáo Day 17 · Neural Network Architectures (MNIST)

- **Thiết lập chung**: `n_train = 55,000`, `epochs = 2`, PyTorch `2.5.1+cu121`, phân loại trên CPU (đo `p95_ms` với batch 1), Diffusion bonus trên CUDA GPU.
- **Model & Config đề xuất**: `cnn` với cấu hình `w8-flatten-aug2` (`--augment 2`).

---

## 1. So sánh MLP và CNN · Vai trò của dùng chung kernel (Weight Sharing)

| Model | Config | Params | `val_acc` (3 seeds) | `val_shift4` (3 seeds) | `train_s` | `p95_ms` |
|---|---|---:|---:|---:|---:|---:|
| `raw_mlp` | `default` | 50,890 | 95.23 ± 0.41% | 27.96 ± 1.01% | 2.6 s | 0.089 ms |
| `cnn` | `w8-flatten` | 9,098 | 98.09 ± 0.12% | 60.33 ± 1.40% | 28.3 s | 0.616 ms |

- `cnn` dùng **9,098 tham số** — ít hơn **5.59 lần** so với `raw_mlp` (50,890 tham số), nhưng đạt `val_acc` cao hơn **+2.86 điểm phần trăm** (`98.09%` so với `95.23%`) và phương sai giữa các seed nhỏ hơn rõ rệt (`±0.12%` so với `±0.41%`).
- **Vai trò của weight sharing**: Thay vì học trọng số riêng cho từng tọa độ pixel như MLP (`784 × 64` ở lớp đầu), lớp `conv2d` dùng **cùng một bộ kernel 3×3** trượt qua mọi vị trí của ảnh (qua `F.unfold` + nhân ma trận). Nhờ đó, bộ lọc phát hiện cạnh/nét cong học được ở một vị trí có thể tái sử dụng trên toàn ảnh, giúp giảm mạnh số tham số, tăng hiệu quả mẫu (sample efficiency) và mang lại tính bất biến tịnh tiến một phần (kết hợp `MaxPool2d`, `val_shift4` tăng từ `27.96%` lên `60.33%`). Đánh đổi là chi phí tính toán theo từng cửa sổ lớn hơn (`train_s` 28.3 s vs 2.6 s; `p95_ms` 0.616 ms vs 0.089 ms).

---

## 2. Shuffle Test (`--permute`, seed 0) · Ảnh hưởng của vị trí tương đối giữa các pixel

| Model | Config | `val_acc` gốc | `val_acc` (`--permute`) | Chênh lệch | `test_acc` gốc → `--permute` |
|---|---|---:|---:|---:|---:|
| `raw_mlp` | `default` | 94.82% | 95.28% | +0.46 pp | 95.52% → 95.86% |
| `cnn` | `w8-flatten` | 98.18% | 94.56% | **-3.62 pp** | 98.48% → 94.92% |

- **`raw_mlp` gần như bất biến với hoán vị cố định**: MLP duỗi ảnh thành vector 784 chiều và nối đầy đủ mọi pixel tới mọi nơ-ron ẩn nên không hề giả định tính lân cận không gian; việc xáo pixel theo một hoán vị cố định chỉ đổi thứ tự cột của ma trận trọng số `W1` (mức lệch nhỏ +0.46 pp nằm trong dao động khởi tạo ngẫu nhiên).
- **`cnn` giảm mạnh 3.62 điểm phần trăm** (`98.18%` → `94.56%`, thậm chí thấp hơn cả `raw_mlp` khi bị xáo): CNN phụ thuộc trực tiếp vào **inductive bias không gian** — các pixel kề nhau trong ô 3×3 tạo nên nét, góc và đường cong. Khi xáo pixel, các ô 3×3 chứa các pixel không liên quan nhau, phá vỡ cấu trúc cục bộ khiến kernel tích chập mất lợi thế.

---

## 3. Thử nghiệm cải tiến ở Bước 3 (seed 0) và so sánh kiến trúc

Ngưỡng chọn từ CNN gốc tại seed 0 (`val_acc = 98.18%`, `val_shift4 = 61.40%`): giữ các cấu hình có `val_acc >= 97.68%` (giảm tối đa 0.5 điểm phần trăm), sau đó chọn `val_shift4` cao nhất.

| Model | Config | Thay đổi | Params | `val_acc` | Đạt ngưỡng? | `val_shift4` | `p95_ms` | `train_s` |
|---|---|---|---:|---:|:---:|---:|---:|---:|
| `cnn` | `w8-flatten` | Baseline | 9,098 | 98.18% | Mốc | 61.40% | 0.616 ms | 29.7 s |
| `cnn` | `w8-flatten-aug2` | `--augment 2` | 9,098 | 98.02% | **Có** | **90.94%** | 0.610 ms | 31.2 s |
| `cnn` | `w8-flatten-bn` | `--bn` | 9,146 | 98.16% | **Có** | 64.16% | 0.658 ms | 33.6 s |
| `cnn` | `w8-gap` | `--head gap` | 1,418 | 66.14% | Không | 64.86% | 0.992 ms | 29.4 s |
| `lstm` | `default` | Đổi kiến trúc | 24,714 | 96.98% | Không | 49.82% | 0.500 ms | 10.0 s |

- **Phân tích các thay đổi CNN**:
  - `--augment 2` (`random_shift` từng ảnh trong `[-2, 2]` pixel với màu nền chuẩn hóa `BG`): tăng vọt `val_shift4` từ `61.40%` lên `90.94%` (+29.54 pp) trong khi `val_acc` chỉ giảm 0.16 pp (`98.02%`), không tăng tham số hay độ trễ suy luận.
  - `--bn` giữ `val_acc` cao (`98.16%`) và nhích nhẹ `val_shift4` (+2.76 pp), nhưng không đủ để chống lệch vị trí lớn.
  - `--head gap` giảm tham số xuống 1,418 và gần như giữ nguyên độ chính xác khi dịch ảnh (`66.14%` → `64.86%`), nhưng làm sập `val_acc` vì 16 kênh đặc trưng nông sau trung bình hóa mất hết thông tin vị trí tương đối giữa các nét (dễ nhầm giữa các chữ số có nét giống nhau ở vị trí khác nhau).
- **So sánh `lstm` với `cnn` gốc**: `lstm` đọc tuần tự 28 hàng (mỗi hàng 28 pixel) dùng **24,714 tham số** (gấp 2.72 lần CNN), đạt `val_acc = 96.98%` (-1.20 pp) và `val_shift4 = 49.82%` (-11.58 pp). Ưu điểm của `lstm` là thời gian huấn luyện nhanh hơn đáng kể (`10.0 s` vs `29.7 s`) và `p95_ms` thấp hơn (`0.500 ms` vs `0.616 ms`) do gọi kernel tối ưu sẵn của PyTorch, còn `cnn` dùng `F.unfold` tự viết; tuy nhiên về hiệu quả tham số và chất lượng học đặc trưng ảnh 2D, CNN vượt trội hơn.

---

## 4. Cấu hình đề xuất, kết quả 3 seed và rủi ro thực tế

- **Cấu hình đã chọn**: `cnn` · `w8-flatten-aug2` (`--augment 2`).
- **Lý do chọn**: Trong các cấu hình vượt ngưỡng `val_acc >= 97.68%` ở seed 0 (`w8-flatten-aug2` và `w8-flatten-bn`), `w8-flatten-aug2` đạt `val_shift4` cao nhất (`90.94%` so với `64.16%`), không tăng số tham số (`9,098`) và không làm chậm suy luận (`p95_ms`: `0.638 ms` so với `0.616 ms`).

| Model & Config (3 seeds: 0, 1, 2) | `val_acc` | `val_shift4` | `test_acc` | `shift2_acc` | `shift4_acc` | `p95_ms` | `train_s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cnn` `w8-flatten` (gốc) | 98.09 ± 0.12% | 60.33 ± 1.40% | 98.47 ± 0.11% | 95.29 ± 0.66% | 62.82 ± 1.45% | 0.616 ms | 28.3 s |
| `cnn` `w8-flatten-aug2` (chọn) | 97.91 ± 0.10% | **90.11 ± 0.74%** | **98.50 ± 0.08%** | **97.73 ± 0.09%** | **91.05 ± 0.60%** | 0.638 ms | 31.5 s |

Qua 3 seed, `w8-flatten-aug2` tăng `shift4_acc` trên tập test thêm **+28.23 điểm phần trăm** (`62.82%` → `91.05%`) và `shift2_acc` thêm **+2.44 điểm phần trăm** (`95.29%` → `97.73%`), đồng thời giữ `test_acc` ảnh gốc ở mức `98.50 ± 0.08%` (tương đương và thậm chí nhỉnh hơn CNN gốc `98.47%`).

- **Một rủi ro khi dùng thực tế**: Dữ liệu tăng cường mới chỉ bao phủ phép dịch nhỏ `±2` pixel trên nền sạch chuẩn MNIST; ngoài thực tế chữ số viết tay có thể bị **dịch lớn hơn 4 pixel, xoay nghiêng, co giãn kích thước, thay đổi độ đậm nét hoặc nhiễu nền/ánh sáng** — khi đó lớp `flatten` phía sau vẫn nhạy cảm với các biến dạng ngoài phân phối huấn luyện (OOD) và độ chính xác có thể giảm mạnh.

---

## 5. Bonus · Diffusion (`TinyUNet` trên MNIST)

Huấn luyện `TinyUNet` (`349,633` tham số, `T = 200`, `3` epochs, `n_train = 55,000` trên CUDA mất `131.3 s`, loss giảm `0.1325` → `0.0423` → `0.0369`), lấy mẫu 64 ảnh bằng DDIM (`eta = 1.0`) với cùng seed `0`:

| Số lần gọi mạng (`network_calls`) | Thời gian sinh 64 ảnh (`seconds_for_64`) | Trung bình mỗi lần gọi (`ms_per_call`) | Ảnh mẫu & nhận xét chất lượng |
|---:|---:|---:|---|
| 200 | 3.30 s | 16.5 ms | `samples_200.png`: nét chữ sắc, nền sạch, nhiều chữ số nhận diện rõ ràng (0, 1, 2, 5, 6, 7, 8, 9). |
| 20 | 0.32 s | 16.2 ms | `samples_20.png`: nhanh hơn **~10.3×**; nét vẫn rõ và nhiều chữ số đọc được, nhưng tỷ lệ nét đứt/biến dạng cao hơn 200 bước. |
| 5 | 0.08 s | 16.4 ms | `samples_5.png`: nhanh hơn **~41.3×**; ảnh mờ, còn quầng nhiễu quanh nét và đa số chữ số bị méo khó nhận diện. |

- **Kết luận**: Chi phí mỗi lần gọi `TinyUNet` gần như cố định (`16.2–16.5 ms` cho batch 64), nên tổng thời gian sinh ảnh **tỉ lệ tuyến tính** với số bước lấy mẫu. Giảm từ 200 xuống 20 bước mang lại mức đánh đổi tốt giữa tốc độ (nhanh hơn 10 lần) và chất lượng, trong khi xuống 5 bước khiến sai số xấp xỉ bước nhảy lớn làm suy giảm rõ rệt độ sắc nét.
