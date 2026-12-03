# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định cho `baseline` và toàn bộ các vòng `round0`, `round1`, `round2`; huấn luyện 50 epochs, `imgsz=640`, `batch=8`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** `30` ảnh test cố định (mã SHA-256 `cfbeb4d39e49...`), tổng cộng `106` box gồm: `car` `81` box, `truck` `15` box, `pedestrian` `10` box.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Đầu tiên chạy `al.py init --seed 42` để lấy mẫu phân tầng trải đều qua tất cả 7 đoạn ghi trong `pool` (`R01`, `R02`, `R03`, `R07`, `R08`, `R09`, `R10`) với khoảng cách tối thiểu 3 giây giữa các frame cùng đoạn ghi. Khi rà soát trực quan danh sách gợi ý, tôi phát hiện `d19_047.jpg` (`R07`, `40.00s`) gần như trùng bối cảnh dừng đèn đỏ sau rơ-moóc khung lưới với `d19_007.jpg` (`R07`, `36.75s`), nên đã thay `d19_047.jpg` bằng `d19_093.jpg` (`R10`). Cách chọn này giúp 20 ảnh đầu bao phủ đa dạng điều kiện ánh sáng (nắng gắt, bóng râm, chói kính lái), có đủ cả 3 lớp (`43 car`, `4 truck`, `5 pedestrian`), có 4 ảnh âm (`0` box) và có các vật gây nhiễu quan trọng (xe buýt ở `d19_093.jpg`, `d19_156.jpg`; rơ-moóc ở `d19_007.jpg`) để mô hình sớm học cách không nhận nhầm.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - Xe công trình gắn bảng đèn mũi tên cảnh báo cố định trên thùng xe (`d19_137.jpg`): gán lớp `truck` và kéo cạnh trên của box bao trọn phần bảng mũi tên gắn liền thân xe.
  - Xe con hoặc pickup đứng sau cọc tiêu giao thông hoặc bị thân cây mảnh chia đôi (`d19_012.jpg`, `d19_016.jpg`, `d19_180.jpg`, `d19_249.jpg`): gán 1 box duy nhất bao phần nhìn thấy hai bên vật chắn, không cắt nhỏ thành hai box và không gộp cọc tiêu ở rìa ngoài vào box.
  - Rơ-moóc khung lưới tối màu che khuất gần hết xe kéo phía trước (`d19_007.jpg`, `d19_029.jpg`, `d19_113.jpg`, `d19_157.jpg`, `d19_167.jpg`, `d19_286.jpg`): bỏ hoàn toàn cả rơ-moóc lẫn phần đầu xe kéo mờ sau lưới vì không đủ chi tiết độc lập để xác định lớp.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.725 | 0.806 | 0.745 | 0.775 | 0.810 | 0.651 | 0.714 |
| round0 | 20 | 0.633 | 0.827 | 0.764 | 0.794 | 0.822 | 0.469 | 0.608 |
| round1 | 35 | 0.722 | 0.816 | 0.755 | 0.784 | 0.817 | 0.672 | 0.678 |
| round2 | 50 | 0.728 | 0.788 | 0.774 | 0.781 | 0.825 | 0.652 | 0.706 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 57 / 8 / 2 / 9 / 15 | `d19_029.jpg` (`uncertainty = 0.9479`) và `d19_286.jpg` (`0.9416`): mô hình sinh chồng cả hai lớp `car` và `truck` với độ tin cậy quanh `0.5` trên xe tải bị che khuất một phần và trên khung lưới rơ-moóc; `d19_133.jpg`: xe tải thùng kín đỗ trong bóng râm ngược sáng khiến confidence tụt dưới `0.25`. |
| round2 | 15 / 15 | 34 / 0 / 2 / 9 / 6 | `d19_008.jpg` (`uncertainty = 0.7686`) và `d19_019.jpg` (`0.7318`): giao lộ đông xe che khuất nhiều lớp và đoàn xe chờ tàu hỏa có van chở hàng thân kín không cửa kính bên kéo rơ-moóc khiến mô hình phân vân giữa `car` và `truck`; `d19_057.jpg`, `d19_061.jpg` (`0.5000`): ảnh vắng xe hợp lệ (`0` box) được chọn để kiểm sót vật. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - Sau 2 vòng Active Learning (`round2`, 50 ảnh train), **mAP50 tổng thể đạt `0.728`**, vượt qua `baseline` COCO (`0.725`); đồng thời **Recall tổng tăng từ `0.745` lên `0.774`** và **F1 tăng từ `0.775` lên `0.781`** (ở `round0` và `round1` F1 đạt `0.794` và `0.784`).
  - Xét theo từng lớp giữa `baseline` và `round2`:
    - Lớp **`car`**: `AP50` tăng từ `0.810` lên **`0.825`** (`+0.015`), `Recall` tăng mạnh từ `0.778` (`63/81` TP) lên **`0.840`** (`68/81` TP), `F1` tăng từ `0.808` lên **`0.824`**.
    - Lớp **`truck`**: Ở `round0` (chỉ có 4 mẫu `truck`), `AP50` sụt sâu xuống `0.469` (`Recall = 0.333`). Nhờ Active Learning ưu tiên chọn các cảnh có xe tải/van thân kín bất định, `AP50` bật tăng mạnh lên **`0.672`** ở `round1` và giữ mức **`0.652`** ở `round2` — đều vượt `baseline` COCO (`0.651`).
    - Lớp **`pedestrian`**: `AP50` phục hồi đều đặn qua từng vòng từ `0.608` (`round0`, 5 mẫu) lên `0.678` (`round1`, 9 mẫu) và đạt **`0.706`** ở `round2` (11 mẫu), tiệm cận sát `baseline` (`0.714`), trong khi `Precision` tăng từ `0.750` (baseline, `FP = 2`) lên **`0.833`** (`round2`, `FP = 1`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện ổn định nhất so với baseline là `car`** (`AP50` `+0.015`, `Recall` `+0.062`), còn **cải thiện mạnh nhất qua chu trình Active Learning (`round0` -> `round1`/`round2`) là `truck`** (`AP50` tăng từ `0.469` lên `0.672`/`0.652`, tức `+0.203` ở vòng 1). Lý do là `car` có số lượng mẫu dồi dào nhất trong tập train (`141` box sau 3 vòng) giúp đầu phát hiện nhanh chóng thích nghi góc máy camera hành trình và quy ước ngưỡng `16 px`; trong khi `truck` ban đầu thiếu mẫu trầm trọng (`4` box ở `round0`) nhưng được hàm đo bất định tập trung bổ sung thêm `17` box (gồm cả pickup thùng chuyên dụng và van thân kín không kính bên) ở `round1` và `round2`.
  - **Lớp khó cải thiện vượt baseline nhất là `pedestrian`** (`AP50 = 0.706` so với `0.714` của COCO, `Recall = 0.500` với `5/10` TP). Nguyên nhân là người đi bộ chiếm tỷ lệ rất hiếm trong cả tập `pool` (chỉ có tổng cộng `11` box `pedestrian` trên 50 ảnh train) và kích thước đối tượng rất hẹp ngang (thường chỉ rộng `10–15 px`), trong khi trọng số gốc COCO được huấn luyện trên hàng trăm nghìn mẫu `person`. Khi fine-tune đầu phân loại (`freeze=23`) trên tập dữ liệu nhỏ lệch lớp mạnh về `car`, ngưỡng kích hoạt cho các dáng người nhỏ/bị che khuất trở nên thận trọng hơn (`Precision` tăng lên `0.833` nhưng `Recall` giữ ở `0.500`).
- **Lỗi theo ID ảnh (trên kết quả `round2`):**
  - **Ví dụ bỏ sót (`FN`):** Ảnh **`d19_084.jpg`** bỏ sót `pedestrian` tại `[388, 139, 398, 164]` (kích thước chỉ `10 × 25 px`, không có dự đoán nào đạt `conf >= 0.25` trong `test_predictions.csv`), và ảnh **`d19_139.jpg`** bỏ sót `car` tại `[185, 148, 202, 164]` (chiều cao đúng `16 px`). **Giả thuyết:** Ở `d19_084.jpg`, người đi bộ vừa rất mảnh (`10 px` chiều ngang) vừa đứng lọt vào khe tối sát đuôi xe buýt/xe khách lớn và đè nền lên xe van trắng phía sau, khiến đặc trưng ở stride đầu phát hiện bị hòa lẫn với nền xe; còn ở `d19_139.jpg`, xe nằm ngay sát biên kích thước tối thiểu `16 px` nên độ tin cậy dự đoán rơi xuống dưới ngưỡng lọc `0.25`.
  - **Ví dụ nhận nhầm (`FP`):** Ảnh **`d19_253.jpg`** nhận nhầm `pedestrian` tại `[439.9, 123.3, 465.6, 177.8]` (`conf = 0.6160`) trên một **người đang ngồi đạp xe đạp** dưới bóng râm bên phải đường; ngoài ra ở **`d19_037.jpg`**, mô hình dự đoán `car` `[154.7, 126.3, 420.4, 209.6]` (`conf = 0.5850`) lên chiếc xe pickup lắp khung chuyên dụng cao được nhãn test gán là `truck`. **Giả thuyết:** Với `d19_253.jpg`, backbone cố định (`freeze=23`) kế thừa đặc trưng lớp `person` của COCO vốn bao gồm cả người đi xe đạp, lại thiếu mẫu âm người đạp xe trong 50 ảnh train cộng thêm bóng râm che mờ khung xe đạp bên dưới nên đầu phân loại phát hiện nhầm thành `pedestrian`. Với `d19_037.jpg`, phần khung giá kim loại phía trên thùng pickup có các thanh mảnh nhìn xuyên qua tán cây nên đặc trưng thị giác rất giống pickup tiêu chuẩn (`car`).
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ở `round0`, danh sách 20 ảnh chọn theo phân tầng thời gian dàn trải đều các đoạn ghi nên phần lớn là các cảnh đường thông thoáng, ánh sáng rõ hoặc đường trống (`4/20` ảnh không có vật), giúp mô hình nắm bố cục chung nhưng chứa nhiều box `car` "dễ" mà mô hình vốn đã tự tin cao.
  - Ngược lại, ở `round1` và `round2`, cơ chế lấy mẫu bất định (`1 - |2c - 1|`) tự động lọc ra đúng các **trường hợp biên giàu thông tin**: cảnh giao lộ chật kín xe chồng lấn nhiều lớp (`d19_008.jpg`, `d19_085.jpg`, `d19_153.jpg`), ranh giới nhập nhằng giữa `car` và `truck` như van chở hàng thân kín hoặc pickup gắn thùng đồ nghề (`d19_019.jpg`, `d19_119.jpg`, `d19_167.jpg`), xe tải ẩn trong bóng râm gắt (`d19_133.jpg`, `d19_193.jpg`), và vật gây nhiễu rơ-moóc khung lưới (`d19_029.jpg`, `d19_286.jpg`). Điểm bất định cực đại cũng giảm rõ rệt từ `0.9479` (cuối `round0`) xuống `0.7686` (cuối `round1`), phản ánh biên quyết định của mô hình ngày càng sắc nét hơn.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Toàn bộ 30 ảnh test chỉ lấy từ đúng 3 đoạn ghi (`R04`, `R05`, `R06` — mỗi đoạn 10 ảnh), hoàn toàn tách biệt với 7 đoạn ghi của `pool` nhưng quy mô mẫu rất nhỏ, đặc biệt ở hai lớp thiểu số chỉ có **`15` box `truck`** và **`10` box `pedestrian`**. Chỉ cần thêm hoặc bớt **1 box** đúng/sai ở lớp `pedestrian` đã làm `Recall` biến động `10%` và kéo `mAP50` dịch chuyển đáng kể, nên chênh lệch vài phần nghìn `mAP50` (ví dụ `0.725` so với `0.728`) mang tính định hướng xu thế hơn là khẳng định ý nghĩa thống kê tuyệt đối.
  - Hơn nữa, các ảnh trích xuất từ cùng 3 tuyến đường ban ngày ở vùng ngoại ô có sự tương quan cao về góc đặt camera, kiểu dáng phương tiện (nhiều pickup/SUV kiểu Mỹ, xe buýt nội đô) và điều kiện thời tiết nắng ráo; do đó kết quả trên bộ test này **chưa đại diện** cho khả năng tổng quát hóa sang cảnh ban đêm, trời mưa, góc camera giám sát trên cao hay giao thông nhiều xe máy.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng sau **`round2`** (tổng cộng 50 ảnh train, đã lưu sẵn `selections/round3.txt` và `prelabels/round3.xml`) vì đã hoàn thành đầy đủ chu trình 2 vòng Active Learning theo yêu cầu cốt lõi của bài, `mAP50` (`0.728`) và `Recall` (`0.774`) đã vượt qua `baseline` COCO, đồng thời tốc độ tăng `mAP50` từ `round1` sang `round2` đã bắt đầu bão hòa (`0.722 -> 0.728`).
  - **Nếu có thêm hai giờ**, tôi sẽ: (1) thực hiện tiếp `round3` trên 15 ảnh bất định tiếp theo để bổ sung thêm mẫu `pedestrian` và các cảnh có người đi xe đạp / xe buýt làm mẫu âm khó; (2) tách riêng một tập validation nhỏ từ `pool` (không đụng tới bộ test đã khóa) để thử nghiệm mở khóa thêm 1–2 khối cuối của neck (`freeze=16` hoặc `freeze=19`) và so sánh với `yolo26s.pt` ở độ phân giải cao hơn nhằm cải thiện khả năng phát hiện các vật nhỏ sát ngưỡng `16 px` như `pedestrian` ở xa.
