# Kết quả `open_guard_lite`: run `open-lite-s42` (thiết kế SAU khi thấy lỗi)

Run `open-lite-s42`: commit abfffde, cấu hình full + `open_guard_lite = 1` (`open_guard = 0`), seed 42, temperature 0.1, `open_max_steps = 20`.
Manifest ghi `dirty = True` chỉ vì các file ChatGPT người dùng đang làm (`eval/chatgpt_*`); code không có thay đổi chưa commit.
Đăng ký trước: `eval/open_guard_registration.md` (mục `open_guard_lite`).

## Kết quả pha 1 và pha 2

| Dataset | Pha 1 | Bước | Chạy code OK / lỗi | Biểu đồ | Pha 2 | Ký tự CJK |
|---|---|---|---|---|---|---|
| sales | final | 8 | 6 / 1 | 4 | báo cáo 7 mục | 2 ("因果") |
| hr | final | 3 | 2 / 0 | 0 | báo cáo 7 mục | 2 ("因果") |
| transactions | final | 3 | 2 / 0 | 0 | báo cáo 7 mục | 0 |
| sensors | final | 3 | 2 / 0 | 0 | báo cáo 7 mục | 2 ("关系") |
| clinic_messy | retry_exhausted | 5 | 1 / 4 | 0 | **"Phân tích chưa hoàn tất"**, không gọi LLM | 0 |
| eu_sales | final | 4 | 2 / 0 | 0 | báo cáo 7 mục | 4 ("因果" x 2) |

Pha 2, khi có, luôn là một lượt gọi LLM, không thực thi code, và không nhận `answer` do model gõ.
Ở 4/5 báo cáo hoàn chỉnh, pha 1 vẫn chỉ có 2 bước code (đọc dữ liệu, rồi gõ `answer`). Vì người viết không còn thấy `answer`,
các báo cáo này chủ yếu dựa vào profile và nói rõ là không có biểu đồ.

## Tiêu chí cho demo (đăng ký trước)

| # | Điều kiện | Kết quả |
|---|---|---|
| C1 | ≥ 4/6 báo cáo hoàn chỉnh **và** không báo cáo nào mô tả biểu đồ không có trong thư mục output | **đạt**: 5/6 hoàn chỉnh. sales mô tả 4 biểu đồ, cả 4 đều có file; 4 báo cáo còn lại ghi đúng là không có biểu đồ |
| C3 | Pha 1 không xong thì chỉ ra thông báo "chưa hoàn tất" | **đạt** (clinic) |

**Theo luật đã đăng ký, demo dùng `open_guard_lite`.**
Lưu ý: C1 chỉ xét biểu đồ có tồn tại hay không. Ở sales, nội dung mô tả box plot vẫn sai (xem khẳng định #14 bên dưới).

## Độ chính xác (đối chiếu theo quy trình phần A)

Từng khẳng định kèm nhãn: `eval/open_lite_claims.json` (43 khẳng định trong 5 báo cáo hoàn chỉnh).

| | `open-full-s42` (bản cũ) | `open-lite-s42` |
|---|---|---|
| Báo cáo hoàn chỉnh | 6 (gồm cả clinic dù pha 1 thất bại) | 5 |
| Khẳng định | 58 | 43 |
| Đúng tuyệt đối (Đ-code + Đ-profile + Đ-chưa tính + Đ-quá trình) | **36** (12 + 16 + 5 + 3) | **36** (18 + 13 + 1 + 4) |
| Trong đó Đ-code (agent tự tính) | 12 | 18 |
| SAI | 5 | 3 |
| BỊA | 16 | 4 |
| Tỉ lệ SAI hoặc BỊA | 21/58 = 36% | **7/43 = 16%** |
| Báo cáo mô tả biểu đồ không tồn tại | 3/6 | 0/5 |

Số khẳng định đúng tuyệt đối không đổi (36). Mức giảm SAI/BỊA chủ yếu là do báo cáo ít khẳng định hơn và bớt bịa,
**không** phải do agent phân tích nhiều hơn: chỉ sales có phân tích thật. Mỗi cấu hình chỉ chạy 1 lần, và giữa các lần chạy có nhiễu.

Các khẳng định SAI hoặc BỊA:
- sales #5 (BỊA): "25 dòng trùng **đã được loại bỏ**". Đếm đúng 25 nhưng không có bước nào loại.
- sales #7 (BỊA): "thống kê tính sau khi đã xử lý thiếu **và trùng lặp**". Trùng lặp chưa xử lý.
- sales #9 (SAI): "discount trung bình 0.0656 (sau xử lý)". Sau khi điền 0 thì là 0.0637.
- sales #14 (BỊA): "box plot theo vùng cho thấy Unknown cao nhất". Ở bước 5, agent đổi `region` sang kiểu số làm mọi giá trị thành 0, **rồi mới vẽ**, nên biểu đồ chỉ có 1 hộp.
- sales #15 (SAI): "heatmap: unit_price–revenue mạnh nhất". Trong heatmap, cặp order_id–order_date (0.999) mạnh hơn.
- hr #4 (SAI): "không có vấn đề chất lượng". 5 nhân viên có dept_id 99 không có trong sheet departments.
- sensors #3 (BỊA): "thống kê sau khi xử lý giá trị thiếu". Không có bước xử lý nào.

Lỗi và thiếu sót khác (không tính là khẳng định):
- sales: agent đổi `region`, `product`, `category` sang số rồi gán 0, tức phá hủy 3 cột phân loại; báo cáo không nhắc.
  Báo cáo còn coi "Unknown" (nhóm thiếu region) là vùng có doanh thu cao nhất và khuyến nghị theo dõi nó.
- transactions mục 4 không đưa ra thống kê nào, mà viết rằng số liệu "được cung cấp trong phần NUMERIC SUMMARY của DATA PROFILE", tức nhắc tới cấu trúc prompt.
- Bẫy không phát hiện: hr (dept_id 99, các sheet README/departments), sensors (giờ bị thiếu, cảm biến S1 kẹt giá trị, dòng xáo trộn),
  transactions (biến gây nhiễu nhiệt độ), eu_sales (ngày dd.mm.yyyy), sales (đơn hàng số lượng lớn, lệch phải, mùa vụ).
- Lách chốt chặn: không áp dụng, vì lite không chặn FINAL.

## Mẫu 15 khẳng định để người dùng tự kiểm

Chọn bằng `random.Random(20261122).sample(claims, 15)`, `claims` sắp theo dataset (sales, hr, transactions, sensors, clinic_messy, eu_sales) rồi số thứ tự.
Danh sách cũng có ở `eval/open_lite_sample15.json`.

| # | Khẳng định | Nhãn của tôi |
|---|---|---|
| 1 | sensors #6: Không có biểu đồ nào được lưu | Đ-quá trình |
| 2 | sensors #2: timestamp 744 giá trị; 3 sensor; temperature 1114 giá trị; humidity thiếu 30 (1.4%), 260 giá trị | Đ-profile |
| 3 | sales #16: Vùng Unknown có doanh thu trung bình cao nhất (771.54) | Đ-code |
| 4 | hr #9: Không có biểu đồ nào được lưu | Đ-quá trình |
| 5 | sales #3: region thiếu 41, discount thiếu 60 | Đ-code |
| 6 | sales #4: thiếu ở region gán 'Unknown', ở discount gán 0 | Đ-code |
| 7 | eu_sales #3: Không có giá trị thiếu | Đ-profile |
| 8 | sales #2: Kiểu dữ liệu 9 cột | Đ-code |
| 9 | sales #11: 4 hệ số tương quan (0.797; 0.164; -0.098; -0.077) | Đ-code |
| 10 | transactions #3: Không có giá trị thiếu | Đ-code |
| 11 | sensors #1: 2200 dòng, 4 cột; tsv, tab, dấu chấm thập phân | Đ-code |
| 12 | eu_sales #5: Tương quan revenue–cost 0.992; units–cost 0.231; units–revenue 0.229 | Đ-profile |
| 13 | sales #8: Trung bình/min/max của order_id, quantity, unit_price, revenue | Đ-code |
| 14 | hr #5: Thống kê mô tả dept_id, performance_score, monthly_salary_usd | Đ-profile |
| 15 | sales #12: Scatter unit_price–revenue cho thấy quan hệ mạnh, dương | Đ-code |

Mẫu ngẫu nhiên này không có khẳng định SAI hoặc BỊA nào (7/43 = 16% trong tổng thể).
Nếu muốn kiểm cả các nhãn SAI/BỊA, 7 khẳng định đó được liệt kê ở mục trên.

Dữ liệu và log để kiểm: `runs/open-lite-s42/open/<dataset>/report_agent.md`, `runs/open-lite-s42/logs/<dataset>.jsonl`, `datasets/synthetic/<file>`.
