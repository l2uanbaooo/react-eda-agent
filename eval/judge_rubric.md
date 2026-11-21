# Rubric và giao thức chấm chất lượng báo cáo (E4)

Đăng ký ngày 2026-11-21, **trước khi viết `report.py`** và trước khi có báo cáo nào.
Sau khi đã chấm, **không sửa** rubric hay prompt để điểm "khớp" hơn (SPEC mục 12).

## Prompt chấm (cố định)

`eval/judge_prompt.txt`: dùng nguyên văn cho cả judge chính (ChatGPT) và judge phụ (Qwen).
- Báo cáo được chèn vào chỗ `{report}` bằng phép thay chuỗi, **không** dùng `str.format`, vì prompt có dấu `{}` trong mẫu JSON.
- Judge trả về một đối tượng JSON gồm `c1`…`c6` (số nguyên 1–5) và `comment`.

## 6 tiêu chí (mô tả đầy đủ các mức 1/3/5 trong prompt)

| Mã | Tiêu chí | Mục của template (SPEC mục 7) |
|---|---|---|
| c1 | Mô tả dữ liệu: nguồn, kích thước, sheet, cột, kiểu dữ liệu, vấn đề định dạng | 1–2 |
| c2 | Chất lượng dữ liệu: missing, trùng lặp, giá trị và ngày không hợp lệ; cách xử lý | 3 |
| c3 | Thống kê mô tả và so sánh nhóm (đơn vị, làm tròn, tính trên những dòng nào) | 4 |
| c4 | Quan hệ giữa các biến: định lượng, ngoại lệ, cảnh báo tương quan không phải nhân quả, không khẳng định nhân quả | 5 |
| c5 | Biểu đồ: đúng loại, có tiêu đề và nhãn trục, nhận xét chính được nêu trong bài | 6 |
| c6 | Kết luận và khuyến nghị: mỗi kết luận kèm con số, nêu giới hạn, khuyến nghị cụ thể | 7 |

Các mức 2 và 4 dùng khi báo cáo nằm giữa hai mức có mô tả. Mục bị thiếu được 1 điểm.
Tổng điểm của một báo cáo là tổng c1–c6, trong khoảng 6–30.

## Quyết định: báo cáo nào được chấm (ghi ngày 2026-11-21, trước khi chạy chế độ mở)

- **6 báo cáo**, mỗi báo cáo ứng với một dataset có ít nhất 3 task trong `eval/tasks.json`:
  `synthetic/sales.csv`, `synthetic/hr.xlsx`, `synthetic/transactions.parquet`, `synthetic/sensors.tsv`,
  `synthetic/clinic_messy.xlsx`, `synthetic/eu_sales.csv`.
  Không chấm customers.json, titanic.csv, california_housing.csv.
- **Báo cáo do agent viết ở chế độ mở:** agent chỉ nhận file, không nhận câu hỏi nào của bộ task. Agent tự làm EDA,
  rồi tự viết báo cáo theo template 7 mục (SPEC mục 7), phần nhận xét viết bằng **tiếng Việt**.
- **Cấu hình:** full (profiling = 1, reflexion = 1, self_check = 0, answer_guard = 0), seed 42, temperature 0.1.
  Mỗi dataset chạy 1 lần.
- **Không chấm:**
  - các báo cáo `report.py` dựng từ output của run task (`abl-full-v1`);
  - phần (tự động) của `report.py`. Phần này chỉ làm phụ lục trong bản HTML demo, không đưa vào bản cho judge.
- **Đầu vào của judge** chỉ gồm văn bản báo cáo do agent viết, cộng với thẻ CHART của các biểu đồ do agent tạo.
  Các mục bên dưới áp dụng cho đầu vào này.

**Trạng thái (2026-11-21):** 6 báo cáo `open-full-s42` đã được sinh nhưng **chưa chấm bằng judge**. Đối chiếu với
ground truth cho thấy 21/58 khẳng định là SAI hoặc BỊA (`eval/OPEN_FACTCHECK_s42.md`). Bản sửa `open_guard` được đăng ký
riêng ở `eval/open_guard_registration.md`.

## Đầu vào của judge

- **Bản dành cho judge** do `report.py` xuất ra (Markdown/text), không phải file HTML.
  - Bỏ mục 8 (phụ lục: model, sandbox, số lần retry) và mọi tên hệ thống hay tên model, để judge không biết báo cáo do ai tạo.
  - Mỗi biểu đồ được thay bằng một **thẻ CHART** dạng text: loại biểu đồ, tiêu đề, nhãn trục, các series, số điểm dữ liệu.
  - Cả hai judge nhận **cùng một đầu vào**, không gửi ảnh, để điểm của hai judge so sánh được với nhau.
- Judge không thấy dữ liệu gốc. Độ đúng của các con số được kiểm tra riêng bằng phần chấm tự động (không dùng LLM), sẽ viết sau khi có `report.py`.

## Judge chính: ChatGPT Plus qua giao diện (cách B)

- Mỗi báo cáo được chấm **2 lần**, mỗi lần trong **một chat mới**. Tắt Memory và Custom instructions.
- Dùng cùng một model cho mọi lần chấm. Ghi lại tên model hiển thị và ngày chạy.
- Mỗi chat chỉ dán prompt đã chèn báo cáo, không thêm gì khác. Copy nguyên đối tượng JSON trả về.
- **Điểm chính** của mỗi tiêu chí là trung bình của 2 lần chấm.
- **Độ ổn định** đo theo từng tiêu chí: tỉ lệ trùng khớp tuyệt đối, tỉ lệ lệch không quá 1 điểm, và độ lệch tuyệt đối trung bình giữa 2 lần.

## Judge phụ: `qwen2.5:14b-instruct`

- Gọi qua Ollama trên Kaggle, `judge_temperature = 0`, cùng prompt và cùng đầu vào với judge chính. Chạy 2 lần để xác nhận kết quả tất định.
- So với judge chính: tương quan Spearman trên tổng điểm, và độ lệch tuyệt đối trung bình theo từng tiêu chí.
- Lưu ý thiên lệch: judge phụ cùng họ Qwen với model của agent.

## Mốc chấm tay

- Bạn chấm tay 3–4 báo cáo, chọn ngẫu nhiên với seed 42, theo đúng rubric này.
- Phải chấm **trước khi** xem điểm của bất kỳ judge nào.
- Dùng để so độ khớp của điểm tay với từng judge.

## Ghi kết quả

`eval/judge_calibration.xlsx`, sinh tự động cùng script judge (viết sau khi có `report.py`).
Các cột: `report_id`, `judge` (`chatgpt` / `qwen` / `human`), `repeat`, `c1`…`c6`, `total`, `run_date`, `model`, `comment`.

## Quyết định chấm (ghi ngày 2026-11-21, trước khi chấm báo cáo nào; thay thế phần "Quyết định: báo cáo nào được chấm" nếu mâu thuẫn)

Chấm **hai bộ, báo cáo kết quả tách riêng**:

| Bộ | Báo cáo | ChatGPT (judge chính) | Qwen `qwen2.5:14b-instruct` | Chấm tay |
|---|---|---|---|---|
| **Bộ chính: `open-lite-s42`** (cấu hình demo) | 5 báo cáo hoàn chỉnh: sales, hr, transactions, sensors, eu_sales (clinic "chưa hoàn tất" nên không chấm) | **2 lần** mỗi báo cáo, mỗi lần một chat mới | 2 lần | **3 báo cáo**, chấm **trước khi xem điểm judge** |
| **Bộ đã đăng ký: `open-full-s42`** | 6 báo cáo (gồm clinic) | **1 lần** mỗi báo cáo | 2 lần | không |

- **3 báo cáo chấm tay:** chọn bằng `random.Random(42).sample(sorted(tên 5 báo cáo), 3)`, ra eu_sales, transactions, sales (đều thuộc `open-lite-s42`).
- **Đầu vào:** `runs/_reports/<run>/<dataset>/report_judge.md`, chèn vào `eval/judge_prompt.txt` bằng phép thay chuỗi.
  Các file đã chèn sẵn để dán vào ChatGPT: `eval/judge_prompts/<run>_<dataset>.txt`.
- **Ghi điểm:** ChatGPT và chấm tay ghi vào `eval/judge_calibration.xlsx`; Qwen do `eval/judge.py` ghi vào `eval/judge_qwen.json`.
  Điểm Qwen **không được hiển thị** cho tới khi 3 báo cáo chấm tay đã có điểm (`judge.py --analyze` từ chối chạy nếu thiếu).
- **Phân tích** (`judge.py --analyze`, ghi ra `eval/judge_analysis.md`):
  - so điểm judge với kết quả đối chiếu sự thật của từng bộ: tỉ lệ khẳng định SAI hoặc BỊA của từng báo cáo, và có/không mô tả biểu đồ không tồn tại.
    Nguồn: `eval/open_lite_claims.json` và bảng trong `eval/OPEN_FACTCHECK_s42.md`;
  - độ ổn định giữa 2 lần chấm của ChatGPT;
  - độ khớp Qwen–ChatGPT và chấm tay–judge.
- **Lưu ý khi đọc kết quả:** judge không thấy dữ liệu nên không kiểm được độ đúng của con số. Điểm judge cao trên một báo cáo có nhiều SAI/BỊA
  là một phát hiện cần báo cáo, không phải lý do để sửa rubric.
