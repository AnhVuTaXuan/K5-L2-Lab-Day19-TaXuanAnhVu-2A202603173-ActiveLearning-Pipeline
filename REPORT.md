# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (trọng số COCO pretrained; cấu hình train cố định các vòng: `epochs = 50`, `imgsz = 640`, `batch = 8`, `freeze = 23`, `optimizer = AdamW`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): `30` ảnh test (lấy từ 3 đoạn ghi `R04`, `R05`, `R06`, mỗi đoạn `10` ảnh) với tổng cộng **`104` box**: `car`: **`82`**, `truck`: **`7`**, `pedestrian`: **`15`**.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng lệnh `python3 tools/al.py init --seed 42` để chọn ngẫu nhiên có phân bổ đều trên cả 7 đoạn ghi trong pool (`R01`: 3, `R02`: 3, `R03`: 3, `R07`: 3, `R08`: 3, `R09`: 3, `R10`: 2) và giữ khoảng cách tối thiểu 3 giây giữa các ảnh cùng đoạn ghi. Cách này giúp tập train ban đầu đa dạng về bối cảnh, góc nhìn và mật độ phương tiện, tránh lặp các khung hình liên tiếp gần giống nhau.
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ chặt chẽ [docs/GUIDELINE.md](docs/GUIDELINE.md) (chỉ gán box cao ≥ 16 px trên ảnh 480 × 300; bỏ qua xe buýt, xe máy, xe đạp, rơ-moóc và bóng phản chiếu; pickup thùng thấp gán `car`, pickup lắp thùng chuyên dụng/hộp cao hơn cabin gán `truck`). Không phát sinh quy ước ngoại lệ nào ngoài bảng hướng dẫn.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.595 | 0.827 | 0.779 | 0.802 | 0.896 | 0.308 | 0.582 |
| round0 | 20 | 0.630 | 0.911 | 0.788 | 0.845 | 0.949 | 0.415 | 0.527 |
| round1 | 35 | 0.697 | 0.894 | 0.808 | 0.848 | 0.924 | 0.551 | 0.614 |
| round2 | 50 | 0.688 | 0.871 | 0.846 | 0.859 | 0.953 | 0.494 | 0.617 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 40 / 16 / 0 / 13 / 9 | `d19_288.jpg` (uncertainty `0.9547`, 8 box), `d19_097.jpg` (uncertainty `0.9429`, 6 box): cảnh có nhiều xe đỗ/chạy nối đuôi, bị che khuất một phần hoặc ở xa nên nhiều dự đoán có độ tin cậy dao động quanh ngưỡng 0,5. |
| round2 | 15 / 15 | 27 / 12 / 1 / 4 / 8 | `d19_012.jpg` (uncertainty `0.8931`, 5 box), `d19_207.jpg` (uncertainty `0.8041`, 5 box), và 2 ảnh 0-box là `d19_061.jpg`, `d19_057.jpg` (điểm `0.5000`): model phân vân ở xe cắt mép/ranh giới `car`–`truck` và bỏ sót vật thể ở 2 ảnh 0-box. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  So với `baseline` (`mAP50 = 0.595`, `Precision = 0.827`, `Recall = 0.779`, `F1 = 0.802`), mô hình ở `round2` (50 ảnh train) cải thiện rõ rệt trên hầu hết các chỉ số: `mAP50` tăng lên **`0.688`** (+0,093), `Precision` tăng lên **`0.871`** (+0,044), `Recall` tăng lên **`0.846`** (+0,067) và `F1` tăng lên **`0.859`** (+0,057). Theo từng lớp (so `round2` với `baseline`): `car` tăng từ `0.896` lên `0.953` (+0,057), `truck` tăng từ `0.308` lên `0.494` (+0,186, đạt đỉnh `0.551` ở `round1`), và `pedestrian` tăng từ `0.582` lên `0.617` (+0,035).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** `truck` (+0,186 ở `round2` và +0,243 ở `round1` so với `baseline`). Ở `baseline`, model COCO pretrained tạo rất nhiều dự đoán sai (`FP = 11` trên chỉ `7` nhãn thật, `Precision = 0.267`) do khác biệt quy ước gán nhãn với xe buýt/pickup/van. Sau khi được fine-tune bằng nhãn chuẩn guideline, số FP của `truck` giảm mạnh còn `2` (ở `round1`) và `3` (ở `round2`).
  - **Cải thiện ít nhất / kém nhất:** `pedestrian` (chỉ tăng +0,035 từ `0.582` lên `0.617`; ở `round2`, `Recall` mới đạt `0.400` với `FN = 9 / 15`). Nguyên nhân là người đi bộ trên vỉa hè hoặc ở xa có kích thước nhỏ, hẹp ngang (nhiều box cao sát ngưỡng 16–20 px) và dễ bị che khuất, trong khi model chỉ train đầu phát hiện (`freeze = 23`) ở độ phân giải `640` với 50 ảnh nên khó cải thiện mạnh khả năng bắt vật thể nhỏ.
- **Lỗi theo ID ảnh** (trên `results/round2/test_predictions.csv` và `results/round2/preview.jpg`):
  - **Bỏ sót (FN):** `d19_084.jpg` — model bỏ sót 1 `pedestrian` ở tọa độ `[398.0, 141.0, 405.0, 159.0]` (kích thước chỉ 7 × 18 px). *Giả thuyết:* đối tượng quá mảnh và sát ngưỡng chiều cao tối thiểu 16 px nên tín hiệu đặc trưng bị mờ khi qua backbone đóng băng ở kích thước ảnh 640.
  - **Nhận nhầm (FP):** `d19_070.jpg` — model dự đoán `car` (`conf = 0.620`, `[322.7, 127.9, 480.0, 191.7]`) đè lên nhãn thật `truck` (`[327.0, 121.0, 480.0, 199.0]`) ở sát mép phải ảnh, gây ra đồng thời 1 FP cho `car` và 1 FN cho `truck`. *Giả thuyết:* xe bị cắt một phần ở mép ảnh làm mất đặc trưng phần thùng sau, khiến model nhầm sang lớp `car` (vốn chiếm đa số trong tập train). Ngoài ra còn có FP `car` ở `d19_115.jpg` (`conf = 0.392`, `[452.1, 143.4, 472.7, 165.0]`).
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  Ở vòng 0, 20 ảnh được chia đều cho cả 7 đoạn ghi để bao quát tổng thể. Ngược lại, ở vòng 1 và vòng 2, cơ chế active learning chủ động dồn ngân sách nhãn vào các đoạn ghi và khung hình mà model còn yếu (vòng 1 lấy `6/15` ảnh từ `R07` và `4/15` từ `R08`; vòng 2 lấy `5/15` từ `R08` và `4/15` từ `R03`, kèm 2 ảnh `0-box` ở `R07`). Nhờ tập trung đúng vùng bất định, lượng chỉnh sửa thủ công giảm dần qua các vòng (tổng box phải chỉnh/đổi lớp/thêm/xóa giảm từ `38` ở vòng 1 xuống `25` ở vòng 2), đồng thời `Recall` chung tăng đều từ `0.788` → `0.808` → `0.846`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  Tập test nhỏ (`30` ảnh từ `R04`, `R05`, `R06`), đặc biệt số mẫu dương của `truck` (`7` box) và `pedestrian` (`15` box) rất ít, nên chỉ số AP50 dao động mạnh chỉ vì 1–2 box thay đổi (ví dụ `truck` giảm từ `0.551` ở `round1` xuống `0.494` ở `round2` khiến `mAP50` giảm nhẹ từ `0.697` xuống `0.688` dù `Recall` và `F1` đều tăng). Do đó không thể kết luận model vòng 2 kém hơn vòng 1 chỉ dựa trên chênh lệch `0.009` mAP50, và kết quả trên 3 đoạn ghi này cũng chưa phản ánh hết mọi điều kiện ánh sáng hay góc đường khác.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  Tôi dừng ở **round2** (50 ảnh train) vì đã hoàn tất đủ 2 vòng active learning chính của bài lab, các chỉ số `Recall` (`0.846`) và `F1` (`0.859`) đạt mức tốt nhất và ổn định hơn so với baseline. Nếu có thêm 2 giờ, tôi sẽ: (1) chạy tiếp **round3** ưu tiên kiểm và bổ sung các ảnh chứa `pedestrian` nhỏ và `truck`; (2) rà soát lại các ca nhầm `car`/`truck` khi xe bị cắt mép; (3) thử nghiệm tách một phần dữ liệu pool làm tập validation riêng để đánh giá việc tăng `imgsz` hoặc mở khóa thêm layer backbone mà không làm lộ bộ test.
