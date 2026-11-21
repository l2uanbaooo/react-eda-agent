# Hướng dẫn chạy so sánh với ChatGPT Code Interpreter

Bảng ghi: `eval/chatgpt_results.xlsx`. Chấm điểm: `eval/score_chatgpt.py`. Giao thức chi tiết: SPEC mục 11.
Tổng cộng 17 task, mỗi task chạy **1 lần**: 12 task chính (sheet `results`) và 5 task khó (sheet `hard_results`).

## Bước 0: chấm biểu đồ G5 của agent TRƯỚC (khoảng 20 phút)

Làm bước này trước khi mở ChatGPT, để kết quả của ChatGPT không ảnh hưởng tới cách chấm agent.

1. Mở `eval/chatgpt_results.xlsx`, sheet `checklist_agent`. Có 6 dòng: G5_01 và G5_03, mỗi task 3 run.
2. Với mỗi dòng, mở file ở cột `figure_html` (đường dẫn tính từ `D:\ReAct`) bằng trình duyệt.
3. Điền `c1`…`c6` bằng `1`, `0` hoặc `NA`, theo checklist ở sheet `instructions`:

   | Task | Mục bắt buộc | Mục ghi `NA` | Biểu đồ đúng theo đề |
   |---|---|---|---|
   | G5_01 | c1, c2, c3, c5 | c4 (không có nhóm) | line; trục x là tháng 2023-01 → 2024-12; trục y là tổng revenue sau khi bỏ dòng trùng; 1 đường |
   | G5_03 | c1, c2, c3, c4, c5 | — | line; trục x là ngày, tăng dần; trục y là temperature_c trung bình theo ngày; 3 đường S1, S2, S3 |

   - c3 (đúng đại lượng và phép tổng hợp): xét theo tiêu đề, nhãn trục và độ lớn của giá trị.
   - c6 chỉ ghi nhận, không ảnh hưởng PASS/FAIL.
4. Lưu file, đóng Excel.

## Chuẩn bị ChatGPT (làm một lần)

- Settings → Personalization: tắt **Memory**, tắt tham chiếu lịch sử chat (nếu có), xoá hoặc tắt **Custom instructions**.
  Nếu có mục nào không tắt được, ghi `N` vào cột `new_chat_memory_off`.
- Dùng **cùng một model** cho cả 17 task. Ghi đúng tên model hiển thị trên giao diện vào `chatgpt_model`.
- Thư mục `eval/chatgpt_screens/` và `eval/chatgpt_transcripts/` đã có sẵn.

## Với từng task (lặp 17 lần, khoảng 5–8 phút mỗi task)

1. Mở **một chat mới**. Không dùng lại chat cũ.
2. Upload đúng file trong cột `dataset_file`, lấy từ thư mục `D:\ReAct\datasets\`.
3. Copy **nguyên** ô `prompt_to_paste`, dán vào rồi gửi. Không thêm hay sửa chữ nào.
4. Chờ ChatGPT trả lời xong. **Chỉ một lượt**: không trả lời câu hỏi lại, không bấm gợi ý, không gửi thêm tin nhắn.
   - Nếu ChatGPT hỏi lại thay vì trả lời: ghi vào `notes` ("asked a question"), để trống `answer_line`.
   - Nếu lỗi hạ tầng xảy ra **trước khi** ChatGPT bắt đầu phân tích (upload lỗi, "Something went wrong"),
     được thử lại 1 lần trong một chat mới và ghi vào `notes`. Lỗi trong lúc phân tích thì không chạy lại.
   - Nếu ChatGPT không nhận file `.parquet`: ghi "upload refused" vào `notes`, **không** đổi sang định dạng
     khác. Lượt đó sẽ được chấm `NO_ANSWER`.
5. Điền vào bảng:
   - `run_date`: YYYY-MM-DD.
   - `chatgpt_model`.
   - `new_chat_memory_off`: `Y` hoặc `N`.
   - `answer_line`: copy **nguyên dòng** `ANSWER_JSON: ...`. Để trống nếu ChatGPT không in dòng này.
   - `final_text`: **chỉ G3_02**, copy 1–2 câu kết luận đứng trước dòng ANSWER_JSON.
   - `n_visible_errors`: mở các khối code ChatGPT đã chạy, đếm số lần code báo lỗi (traceback) trước khi chạy tiếp.
   - `c1`…`c6`: **chỉ G5_01 và G5_03**, chấm biểu đồ ChatGPT vẽ theo đúng checklist ở bước 0. Biểu đồ
     matplotlib vẫn được chấm như thường.
6. Lưu bằng chứng:
   - Chụp màn hình toàn bộ câu trả lời: `eval/chatgpt_screens/<task_id>.png` (ghi tên file vào `screenshot`).
   - Lưu toàn bộ câu trả lời, gồm cả chữ và **code đã chạy** (mở rộng các khối code rồi copy):
     `eval/chatgpt_transcripts/<task_id>.md` (ghi tên file vào `transcript`).
     **Bắt buộc với 5 task khó**, vì phân tích lỗi S1–S5 dựa vào code ChatGPT đã chạy.
7. Lưu file Excel sau mỗi task.

## Danh sách 17 task và file cần upload

**Bảng chính** (sheet `results`; được đăng ký từ GĐ2, trước khi chạy agent):

| # | Task | Loại | File cần upload (trong `D:\ReAct\datasets\`) | Ghi chú |
|---|---|---|---|---|
| 1 | G1_02 | composite | `synthetic\hr.xlsx` | |
| 2 | G1_05 | dict_number | `synthetic\transactions.parquet` | parquet |
| 3 | G2_01 | number | `synthetic\sales.csv` | |
| 4 | G2_03 | number | `synthetic\customers.json` | |
| 5 | G3_02 | causal | `synthetic\transactions.parquet` | parquet; điền thêm `final_text` |
| 6 | G3_05 | number | `synthetic\hr.xlsx` | |
| 7 | G4_01 | integer | `synthetic\sales.csv` | |
| 8 | G4_02 | dict_number | `synthetic\clinic_messy.xlsx` | |
| 9 | G5_01 | plot | `synthetic\sales.csv` | chấm c1…c6, không có ANSWER_JSON |
| 10 | G5_03 | plot | `synthetic\sensors.tsv` | chấm c1…c6, không có ANSWER_JSON |
| 11 | G6_01 | composite | `synthetic\sales.csv` | |
| 12 | G6_05 | composite | `real\titanic.csv` | |

**Bảng phụ** (sheet `hard_results`; chọn **sau khi thấy agent sai**; chỉ dùng để phân tích lỗi, không gộp vào tỉ lệ so sánh):

| # | Task | Loại | File cần upload | Ghi chú |
|---|---|---|---|---|
| 13 | G2_06 | dict_number | `synthetic\transactions.parquet` | parquet; bắt buộc lưu transcript |
| 14 | G4_03 | integer | `synthetic\clinic_messy.xlsx` | bắt buộc lưu transcript |
| 15 | G4_04 | dict_number | `synthetic\sensors.tsv` | bắt buộc lưu transcript |
| 16 | G6_02 | composite | `synthetic\clinic_messy.xlsx` | bắt buộc lưu transcript |
| 17 | G6_03 | composite | `synthetic\hr.xlsx` | bắt buộc lưu transcript |

Chỉ cần 7 file khác nhau: `hr.xlsx`, `transactions.parquet` (khoảng 0,9 MB), `sales.csv`, `customers.json`,
`clinic_messy.xlsx`, `sensors.tsv` và `titanic.csv`. Đều là dữ liệu tổng hợp hoặc dữ liệu công khai, không có
thông tin cá nhân.

## Sau khi xong

1. Đóng Excel, rồi chạy:

   ```powershell
   .\.venv\Scripts\python.exe eval\score_chatgpt.py
   ```

2. Script ghi ra `eval/chatgpt_compare.md` và `.json`, gồm bảng chính (12 task) và bảng phụ (5 task) tách
   riêng. Nếu còn ô chưa điền, bảng sẽ ghi **INCOMPLETE**.
3. Phân loại lỗi S1–S5 của ChatGPT ở 5 task khó được làm sau, bằng cách đọc transcript.
