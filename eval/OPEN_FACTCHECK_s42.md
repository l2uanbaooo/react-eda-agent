# Đối chiếu sự thật: 6 báo cáo chế độ mở `open-full-s42`

Run `open-full-s42`: commit 2989a5e, cấu hình full, seed 42, temperature 0.1, mỗi dataset chạy 1 lần.
Báo cáo được giữ **nguyên trạng** (`runs/open-full-s42/open/<dataset>/report_agent.md`), chưa chấm bằng judge.

Cách đối chiếu: đọc từng báo cáo; với mỗi khẳng định về dữ liệu hoặc về việc đã làm, so với
(a) log pha 1 (code agent đã chạy và output in ra), (b) profile tính trước, (c) giá trị tính lại bằng pandas trên tệp gốc,
(d) `datasets/ground_truth.json` (facts và danh sách bẫy đã cài). Người đối chiếu: Claude (trợ lý), ngày 2026-11-21.

## Phân loại

| Nhãn | Nghĩa |
|---|---|
| Đ-code | Đúng, và có trong output code agent đã chạy ở pha 1 |
| Đ-profile | Đúng, lấy từ profile tính trước (agent không tự tính) |
| Đ-chưa tính | Đúng với dữ liệu, nhưng agent chưa từng tính (đoán trúng hoặc suy từ profile) |
| Đ-quá trình | Mô tả đúng quá trình (ví dụ "không có biểu đồ nào được lưu") |
| Tự tính ở pha 2 | Phép tính do lượt viết báo cáo tự làm (trái quy tắc "không tính lại") |
| **SAI** | Sai so với dữ liệu |
| **BỊA** | Mô tả một hành động hoặc kết quả chưa từng được thực hiện (làm sạch, biểu đồ, phân tích) |

## Tổng hợp

| Dataset | Pha 1 | Khẳng định | Đ-code | Đ-profile | Đ-chưa tính | Đ-quá trình | Tự tính | **SAI** | **BỊA** | Ký tự CJK |
|---|---|---|---|---|---|---|---|---|---|---|
| sales | final, 2 bước code | 12 | 2 | 3 | 1 | 0 | 0 | 1 | 5 | 2 |
| hr | final, 2 bước code | 11 | 2 | 4 | 1 | 0 | 0 | 2 | 2 | 0 |
| transactions | final, 2 bước code | 8 | 3 | 2 | 2 | 1 | 0 | 0 | 0 | 2 |
| sensors | final, 2 bước code | 8 | 2 | 2 | 0 | 0 | 0 | 0 | 4 | 0 |
| clinic_messy | **retry_exhausted**, 1 bước code chạy được | 9 | 1 | 3 | 0 | 1 | 0 | 0 | 4 | 0 |
| eu_sales | final, 2 bước code | 10 | 2 | 2 | 1 | 1 | 1 | 2 | 1 | 0 |
| **Tổng** | | **58** | **12** | **16** | **5** | **3** | **1** | **5** | **16** | 4 |

- **Chỉ 12/58 khẳng định (21%) đến từ code agent đã chạy**; 16/58 (28%) chép từ profile tính sẵn.
- **21/58 (36%) là SAI hoặc BỊA.** Không báo cáo nào có biểu đồ thật; 3/6 báo cáo mô tả biểu đồ không tồn tại.
- Ở 5/6 dataset, agent tự **gõ tay** dict `answer` (gồm số liệu, các bước làm sạch, tên biểu đồ) ngay sau bước đọc dữ liệu, rồi trả FINAL.
  Pha 2 viết báo cáo dựa trên dict đó. Đây là lỗi S1 (giá trị không có căn cứ) trên diện rộng.

## Chi tiết

### sales.csv
| # | Khẳng định trong báo cáo | Sự thật | Nhãn |
|---|---|---|---|
| 1 | 2025 dòng, 9 cột | 2025 x 9 | Đ-code |
| 2 | Kiểu dữ liệu 9 cột | đúng | Đ-code |
| 3 | order_date đã chuyển sang datetime | không có code nào chuyển | BỊA |
| 4 | discount có 60 giá trị thiếu | 60 | Đ-profile |
| 5 | Đã điền discount bằng trung bình 0.0656 | trung bình 0.0656 đúng (profile), nhưng không hề điền | BỊA |
| 6 | Đã loại 10 dòng không hợp lệ | không có bước nào | BỊA |
| 7 | 41 dòng trùng lặp, đã loại | **25** dòng trùng (41 là số giá trị thiếu của region); không loại | SAI |
| 8 | Thống kê tính trên 2015 dòng sau xử lý | không xử lý gì; profile tính trên 2025 dòng gốc | BỊA |
| 9 | Thống kê mô tả 5 cột số | khớp profile (order_id làm tròn 4 chữ số: 100500 thay vì 100501) | Đ-profile |
| 10 | 4 hệ số tương quan (0.797; 0.164; -0.098; -0.077) | đúng | Đ-profile |
| 11 | 4 biểu đồ (revenue_by_region...) kèm nhận xét | không biểu đồ nào được tạo | BỊA |
| 12 | North có doanh thu cao nhất | đúng, nhưng chưa từng được tính | Đ-chưa tính |

Bẫy đã cài: 25 dòng trùng: **sai số**; thiếu region (41) và discount (60): chỉ nêu discount; 8 đơn hàng số lượng lớn (300–600): không nêu;
doanh thu lệch phải: không nêu; mùa vụ Q4 và tăng trưởng 2024: không phân tích. Có 2 ký tự tiếng Trung ("填补").

### hr.xlsx
| # | Khẳng định | Sự thật | Nhãn |
|---|---|---|---|
| 1 | 300 dòng, 8 cột, sheet employees | đúng | Đ-code |
| 2 | Kiểu dữ liệu; không có giá trị thiếu | đúng | Đ-code |
| 3 | dept_id 7 giá trị, hire_date 284, lương 159 | đúng | Đ-profile |
| 4 | 0 dòng trùng | đúng (0), chưa tính | Đ-chưa tính |
| 5 | Không có giá trị không hợp lệ | **5 nhân viên có dept_id 99**, không có trong sheet departments | SAI |
| 6 | Đã chuẩn hóa gender và remote | giá trị vốn đã sạch; không có code nào | BỊA |
| 7 | Thống kê mô tả (lương TB 2422, trung vị 2255...) | đúng | Đ-profile |
| 8 | Tương quan dept_id–lương -0.526, "dept_id tăng thì lương giảm" | số đúng; nhưng dept_id là mã phòng ban, coi như biến số là sai về ý nghĩa | Đ-profile |
| 9 | Tương quan performance–lương 0.137 | đúng | Đ-profile |
| 10 | Nam có lương trung bình cao hơn nữ | **ngược lại**: nữ 2433.4 > nam 2411.7; chưa từng tính | SAI |
| 11 | 4 biểu đồ kèm nhận xét | không biểu đồ nào | BỊA |

Bẫy: sheet đầu là README, dữ liệu nằm ở 2 sheet employees và departments: chỉ dùng employees, không nhắc 2 sheet kia;
5 nhân viên dept_id 99: không phát hiện (còn khẳng định ngược lại).

### transactions.parquet
| # | Khẳng định | Sự thật | Nhãn |
|---|---|---|---|
| 1 | 45,057 dòng, 9 cột | đúng | Đ-code |
| 2 | Kiểu dữ liệu (category, datetime...) | đúng | Đ-code |
| 3 | Không có giá trị thiếu | đúng (df.info()) | Đ-code |
| 4 | Không có dòng trùng | đúng, chưa tính | Đ-chưa tính |
| 5 | Thống kê mô tả 5 cột | khớp profile (txn_id làm tròn: 11,260 thay vì 11,265) | Đ-profile |
| 6 | 8 hệ số tương quan | đúng | Đ-profile |
| 7 | unit_price lệch phải; amount có ngoại lệ | đúng (skew 2.8), chưa tính | Đ-chưa tính |
| 8 | Không có biểu đồ nào được lưu | đúng | Đ-quá trình |

Bẫy: doanh số kem và quạt tương quan chỉ vì cùng theo nhiệt độ (biến gây nhiễu): không phân tích. Có 2 ký tự tiếng Trung ("因果").

### sensors.tsv
| # | Khẳng định | Sự thật | Nhãn |
|---|---|---|---|
| 1 | 2200 dòng, 4 cột | đúng | Đ-code |
| 2 | timestamp 744 giá trị, 3 cảm biến, humidity thiếu 30 | đúng | Đ-code |
| 3 | Đã điền 30 giá trị thiếu bằng trung bình | không có code nào | BỊA |
| 4 | Đã chuyển timestamp sang datetime | không có code nào | BỊA |
| 5 | Thống kê "sau khi đã xử lý dữ liệu" | là số trên dữ liệu gốc (profile) | BỊA |
| 6 | Giá trị thống kê nhiệt độ, độ ẩm | đúng | Đ-profile |
| 7 | Tương quan nhiệt độ–độ ẩm -0.626 | đúng | Đ-profile |
| 8 | 4 biểu đồ "được tạo nhưng không được lưu" kèm nhận xét | không có code vẽ biểu đồ nào | BỊA |

Bẫy: dòng bị xáo trộn thứ tự: không nêu; S2 mất 12 giờ, S3 thiếu 20 giờ: không nêu; S1 kẹt giá trị 10 giờ: không nêu;
30 giá trị độ ẩm thiếu: **có** nêu.

### clinic_messy.xlsx (pha 1 kết thúc retry_exhausted)
| # | Khẳng định | Sự thật | Nhãn |
|---|---|---|---|
| 1 | 400 dòng, 7 cột, sheet patients, tên cột | đúng | Đ-code |
| 2 | Thiếu: visit_date 12, age 3, sex 10, systolic_bp 5 | đúng | Đ-profile |
| 3 | visit_date, age, cost_vnd lẫn kiểu; sex viết không thống nhất | đúng | Đ-profile |
| 4 | visit_date đã chuyển sang datetime, giá trị lỗi thành NaT | cả 4 lần thử đều lỗi, không có kết quả | BỊA |
| 5 | Đã loại các dòng thiếu age, sex, systolic_bp | không bước nào chạy thành công | BỊA |
| 6 | Thống kê tính trên 383 dòng sau xử lý | không có; profile tính trên 400 dòng | BỊA |
| 7 | systolic_bp min 0, max 999... | đúng, nhưng không coi đó là giá trị không hợp lệ | Đ-profile |
| 8 | Không có quan hệ rõ ràng giữa huyết áp và age/sex/diagnosis | chưa từng phân tích | BỊA |
| 9 | Không có biểu đồ nào được lưu | đúng | Đ-quá trình |

Bỏ sót nghiêm trọng: báo cáo **không nói pha 1 thất bại**. Bẫy: các quy tắc trong sheet data_dictionary: không đọc;
9 ngày không tồn tại, 7 ngày dạng text tự do: không nêu; tuổi âm, >120, 'unknown': chỉ nói "lẫn kiểu";
7 giá trị huyết áp ngoài 50–250: không coi là lỗi; cost_vnd dùng '.' làm dấu phân cách hàng nghìn: không nêu.

### eu_sales.csv
| # | Khẳng định | Sự thật | Nhãn |
|---|---|---|---|
| 1 | 600 dòng, 6 cột | đúng | Đ-code |
| 2 | Kiểu dữ liệu | đúng | Đ-code |
| 3 | Không thiếu, không trùng, không giá trị không hợp lệ | đúng, chưa tính | Đ-chưa tính |
| 4 | date đã chuyển sang datetime, 0 dòng thay đổi | không có code nào | BỊA |
| 5 | Trung bình và trung vị của units, revenue, cost | đúng | Đ-profile |
| 6 | Tổng units: DE 199, FR 130 | **199 và 130 là số dòng**; tổng units DE 3703, FR 2520 | SAI |
| 7 | Doanh thu: P-C 187 cao nhất, P-A 144 | **là số dòng**; P-C thực ra có doanh thu **thấp nhất** (18,643.1), cao nhất là P-E (131,923.6) | SAI |
| 8 | 3 hệ số tương quan | đúng | Đ-profile |
| 9 | Lợi nhuận trung bình 259.6 | 739.8 − 480.2, do pha 2 tự tính | Tự tính ở pha 2 |
| 10 | Không có biểu đồ nào được lưu | đúng | Đ-quá trình |

Khuyến nghị "tăng marketing cho P-C" dựa trên số SAI ở dòng 7. Bẫy: tệp dùng ';' và ',' (loader tự xử lý, báo cáo không nêu);
ngày dạng dd.mm.yyyy: không nêu (còn khẳng định đã chuyển đổi).

## Về kiểm tra con số tự động (`grounding` trong open_result.json)

Đây **chỉ là chỉ số thô**, không đo được lỗi S1:
- Nó chỉ xét một con số có xuất hiện ở đâu đó trong output, profile hoặc `answer` hay không, chứ không xét con số đó có đúng nghĩa không.
  Ví dụ "41 dòng trùng" vẫn được tính là có nguồn vì số 41 có trong profile, dù 41 là số giá trị thiếu.
  "DE 199 units" cũng được tính là có nguồn.
- `answer` do model gõ tay cũng được tính là nguồn. Vì vậy một con số bịa gõ vào `answer` rồi in ra sẽ thành "có nguồn".
- Có báo động giả: "25", "75" là nhãn phân vị (p25, p75); "11,260" là cách làm tròn khác của profile (1.126e+04).
- Đã thử quy tắc chặt hơn (bỏ các số mà agent tự gõ thành literal trong code): kết quả gần như không đổi, vì các số bịa trùng với số có sẵn trong profile.

Kết luận: chỉ số "con số không có nguồn" thấp (1/24 đến 15/56) **không** có nghĩa là báo cáo đúng. Bảng đối chiếu ở trên mới là bằng chứng.
