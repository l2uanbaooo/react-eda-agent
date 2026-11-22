# Độ tin cậy với dữ liệu lạ: đảm bảo được gì, không đảm bảo được gì

Ngày 2026-11-22. Trả lời câu hỏi "nếu dùng file csv/xlsx... khác bộ có sẵn thì có đảm bảo phân tích được không?".

## Không thể đảm bảo (phần LLM)

Phần agent tự phân tích do model 14B quyết định, nên **không thể cam kết** kết quả cho một file chưa thấy. Số đo thật trên bộ dữ liệu của dự án:
- cấu hình demo gần nhất (`open-lite-s42`, 6 dataset): 5/6 báo cáo hoàn chỉnh, 1/6 "chưa hoàn tất" (agent lặp một lỗi code);
- `california_housing` thất bại ở 2/2 lần chạy trước khi có `error_hint_v2` (lỗi `corr()` trên cột chữ);
- báo cáo hoàn chỉnh vẫn có khoảng 16% khẳng định sai hoặc bịa (`eval/OPEN_FACTCHECK_lite_s42.md`).
Khi agent thất bại, app **không bịa báo cáo**: hiện "Phân tích chưa hoàn tất" kèm lý do, và phụ lục HTML vẫn có hồ sơ dữ liệu tính tự động (kiểu cột, thiếu, trùng, thống kê, ngoại lệ, tương quan).

## Được kiểm tra (phần xác định, không dùng LLM): `tests/test_robustness.py`

26 file chưa từng thấy, tạo lại mỗi lần chạy test. Với mỗi file: đọc đúng cột và số dòng, tạo profile, xem trước dữ liệu trong app, và dựng bảng báo cáo mà không lỗi.
Gồm: CSV dấu `;` và thập phân `,`; BOM + CRLF; cp1252; **UTF-16**; ô có xuống dòng và dấu phẩy trong ngoặc kép; **dòng mô tả trước tiêu đề**; txt dấu `|`; tsv;
số dạng `"1,234.56"`; **dòng sai số cột**; xlsx nhiều sheet (có sheet rỗng); **xlsx có dòng tiêu đề phụ phía trên**; json (danh sách bản ghi, lồng nhau, bọc trong object); jsonl; parquet (múi giờ, category);
một cột, một dòng, chỉ có tiêu đề, cột toàn NaN, cột hằng, tên cột trùng và tên cột là số, 300 cột, ô văn bản rất dài, 300.000 dòng.
Và file không đọc được (rỗng, .xls, .docx, json hỏng, parquet hỏng) phải cho thông báo rõ bằng lỗi `DataLoadError`.

### Lỗi tìm thấy và đã sửa (nguyên nhân gốc)
| Triệu chứng | Nguyên nhân | Sửa |
|---|---|---|
| CSV/xlsx có dòng mô tả phía trên: cột thành `Unnamed`, dữ liệu lệch | loader luôn coi dòng đầu là tiêu đề | `header_skip` (CSV) và `excel_header_row` (xlsx) tìm dòng tiêu đề thật |
| CSV UTF-16 (Excel "Unicode text") đọc ra rác | chỉ thử utf-8/cp1252/latin-1 | nhận BOM UTF-16 |
| Dòng có số cột khác làm cả file lỗi | `read_csv` dừng ở `ParserError` | đọc lại bỏ qua dòng lỗi, ghi chú "đã bỏ qua các dòng sai số cột" |
| Lỗi thô của thư viện (`EmptyDataError`, `JSONDecodeError`, `ArrowInvalid`...) | không có lớp bắt lỗi | mọi lỗi đọc thành `DataLoadError` với thông báo dễ hiểu |
| Dòng tiêu đề bị coi là dòng mô tả (phát hiện khi viết sửa lỗi trên) | đếm dấu phẩy cả trong ô có ngoặc kép | chỉ đếm dấu phân cách ngoài ngoặc kép |

Cách đọc 14 bảng của bộ dữ liệu đóng băng **không đổi** (so sánh từng bảng và từng ghi chú nguồn trước/sau: 0 khác biệt).

## Giới hạn còn lại (đã biết)
- Không hỗ trợ `.xls` cũ, `.docx`, `.pdf`, ảnh, file xlsx có mật khẩu: app báo lỗi rõ.
- File lớn: 300.000 dòng chạy được ở bước đọc và profile; pha phân tích trong sandbox bị giới hạn bộ nhớ và thời gian của sandbox (hết thời gian thì agent nhận lỗi và sửa).
- Bảng không có dòng tiêu đề thật (dòng đầu là dữ liệu) sẽ bị đọc dòng đầu làm tiêu đề: không phát hiện tự động được.
- Dữ liệu nhiều sheet: phân tích tập trung vào một sheet (agent tự chọn); các sheet khác chỉ nằm trong phần xem trước.
- Chất lượng nội dung báo cáo cho dữ liệu lạ chưa được đo ngoài 9 dataset đã có; các con số ở trên không suy rộng được.
