# Đăng ký trước: thử agent trên benchmark ngoài InfiAgent-DABench

Ngày đăng ký: 2026-12-05. Viết **trước khi chạy agent trên bất kỳ câu DABench nào**; chưa có kết quả nào.
Việc 3 (P1) trong `IMPROVEMENTS.md`. Mọi thay đổi sau khi đã có kết quả phải ghi thành mục "Sửa đổi" có ngày ở cuối
file này, kèm lý do; không sửa im lặng các mục bên dưới.

## 1. Mục đích
Đo agent ở cấu hình đã chốt trên một bộ câu hỏi **không do chúng tôi viết** và **chưa từng dùng để chọn cấu hình**.
Bộ 36 task (`eval/tasks.json`) đã dùng để phân tích lỗi và chọn cấu hình (xem `eval/SUMMARY.md` mục 7), nên kết quả trên
đó chỉ là "kết quả trên bộ task phát triển". DABench không thay thế bộ đó và không gộp chung số liệu.

## 2. Dữ liệu
- Nguồn: InfiAgent-DABench, tập **da-dev** (validation, công khai), https://github.com/InfiAgent/InfiAgent,
  thư mục `examples/DA-Agent/data`, giấy phép Apache-2.0.
- Cố định ở commit `3d6c4a70198e0a41fadf539f5b43c88b8c1a2d9c` (2025-05-29).
- Tải bằng `eval/dabench/fetch.py`: `da-dev-questions.jsonl`, `da-dev-labels.jsonl` và 52 file CSV mà các câu hỏi dùng
  (54 file, 11,30 MB). Mã SHA-256 của từng file: `eval/dabench/files.sha256`. Lệnh chạy từ chối chạy nếu file nào khác mã.
- Dữ liệu nằm ở `datasets/external/dabench/` (không đưa vào git).
- Đã kiểm tra: 257 câu hỏi, 257 đáp án, khớp id 1–1; cả 52 bảng đều đọc được bằng `data.load_data`.
  Số câu con mỗi câu: 1 (140 câu), 2 (68), 3 (33), 4 (7), 5–8 (9).
- Bộ chạy tạo task trực tiếp từ các file này; không sửa câu hỏi, ràng buộc, định dạng hay đáp án.

## 3. Mẫu: 100 câu
- Chia tầng theo độ khó (`level`), phân bổ tỉ lệ với tổng thể (phần dư lớn nhất): dễ 32, vừa 34, khó 34
  (tổng thể: 82 / 87 / 88).
- Rút bằng `random.Random(42).sample` trên danh sách id đã sắp xếp của từng tầng, theo thứ tự dễ, vừa, khó.
- Danh sách id cố định: `eval/dabench/sample_ids.json` (có mã băm của file câu hỏi). Mẫu dùng 49/52 bảng.
- Chọn 100 vì chi phí (ước tính 1–2 phút mỗi câu trên Kaggle T4, **chưa đo**). Khoảng tin cậy 95% vì thế rộng
  khoảng ±10 điểm phần trăm; báo cáo phải nêu điều này.

## 4. Agent: cấu hình đã chốt, không chỉnh
- Mặc định của `config.py`: `qwen2.5-coder:14b`, temperature 0.1, seed 42, profiling = 1, reflexion = 1, self_check = 0,
  answer_guard = 0, mọi cờ demo/open mode tắt, `max_steps` 10, sandbox Docker `eda-sandbox:1.1`.
  `experiment_hash` lúc đăng ký: `d9ab5c887cca` (ghi vào manifest của run).
- Prompt và vòng ReAct **không đổi**. Mỗi câu chạy qua `agent.run_spec` như một task thường, chỉ khác nội dung:
  - câu hỏi = `question` + dòng `Constraints:` + `constraints` của benchmark;
  - định dạng đáp án = câu cố định "a dict that maps every answer name below to its value written as a string exactly
    as required, for example {"name_a": "1.23", "name_b": "some text"}. Answer names and required formats (from the
    benchmark): " + `format` của benchmark.
  - Ví dụ trong câu cố định được chọn để **không trùng** tên hoặc giá trị đáp án nào trong 257 câu (đã kiểm tra bằng
    code). Bản nháp đầu dùng ví dụ trùng đáp án câu 0 và đã được thay trước khi chạy.
- Không chỉnh prompt, cấu hình hay cách trích đáp án theo kết quả. Nếu có lỗi hạ tầng (mất tunnel, Docker), chạy tiếp
  đúng lệnh cũ; câu đã xong không chạy lại.

## 5. Trích đáp án (theo thứ tự, chỉ khi agent kết thúc bằng FINAL)
1. Biến `answer` là dict: lấy các cặp tên → giá trị (bỏ dấu `@` đầu tên nếu có; số được đổi thành chuỗi bằng `repr`).
2. `answer` là chuỗi có dạng `@tên[giá trị]`: tách bằng regex gốc `@(\w+)\[(.*?)\]`.
3. Câu FINAL có dạng `@tên[giá trị]`: tách như trên.
Không có FINAL (hết số bước, hết số lần sửa lỗi...) thì không có đáp án.

## 6. Chấm điểm: luật gốc của InfiAgent (`eval_closed_form.py`)
- Câu con đúng khi chuỗi dự đoán giống hệt đáp án, hoặc cả hai đổi được sang số và lệch nhau < 1e-6.
  Không thêm dung sai nào khác (ví dụ 34.654 so với 34.65 là sai, như luật gốc).
- Chỉ chấm các tên có trong file đáp án. Ở 53/257 câu, phần `format` nêu nhiều tên hơn file đáp án; tên thừa bị bỏ qua,
  như luật gốc.
- **Chỉ số chính: tỉ lệ câu đúng** (mọi câu con đúng), kèm cỡ mẫu và khoảng tin cậy Wilson 95%.
- Chỉ số phụ: tỉ lệ câu con đúng; tỉ lệ đúng theo độ khó và theo khái niệm (`concepts`); phân loại lỗi theo câu:
  `no_final` (không có FINAL, kèm trạng thái), `no_answer` (có FINAL nhưng không trích được tên nào),
  `missing_name` (thiếu ít nhất một tên), `wrong_value` (đủ tên, sai giá trị); nguồn đáp án (mục 5).

## 7. Báo cáo
- Báo đúng con số, kể cả khi thấp. Nếu chưa chạy đủ 100 câu, ghi rõ "chưa đủ" và số câu đã chấm.
- Không so trực tiếp với bảng điểm trong bài báo DABench (khác tập con, khác model, có thể khác cách trích đáp án);
  nếu nhắc tới thì nói rõ khác biệt.
- Kết quả DABench ghi riêng, không gộp với K1 trên 36 task.
- Lệnh: `.venv\Scripts\python.exe eval\dabench\run_dabench.py --run-id dabench-full-s42`, chạy trên commit sạch.
  Tóm tắt: `runs/dabench-full-s42/dabench_summary.md`.

## Sửa đổi
(chưa có)
