# Đăng ký trước: gợi ý lỗi `error_hint_v2` (2026-11-21, trước khi chạy lại)

**Thiết kế sau khi thấy lỗi** của lần chạy demo đầu (california_housing, `retry_exhausted`): `corr()` trên bảng có cột chữ
gây `ValueError: could not convert string to float`, nhưng gợi ý cũ bảo agent "chuyển bằng pd.to_numeric", nên agent sửa sai và lặp code.
(Cùng lỗi ở `open-guard-s42` california và ở bước 4 của `open-lite-s42` sales.)

**Thay đổi** (cờ `error_hint_v2`, mặc định OFF; chỉ `app.py` bật): với lỗi "could not convert string to float",
gợi ý nói rõ: không đổi cột chữ; chọn cột số trước (`select_dtypes('number')` hoặc `numeric_only=True`);
chỉ dùng `pd.to_numeric` cho cột thực sự là số. Không đổi gì khác. Mọi run đã chấm (full, lite, guard, F1, F2F3) dùng hint cũ và giữ nguyên.

**Chạy kiểm tra** (seed 42, cấu hình demo = full + `open_guard_lite` + `error_hint_v2`): california_housing, và 6 dataset chính để xem hint có làm xấu đi không.
**Chỉ mô tả, không tuyên bố cải thiện**: 1 lần chạy mỗi dataset, nhiễu giữa các lần chạy lớn.
Nhãn ghi rõ "thiết kế sau khi thấy lỗi"; kết quả không so trực tiếp với `open-lite-s42` (khác cấu hình).

## Bổ sung: `report_writer_v2` (2026-11-21, trước khi chạy lại; thiết kế sau khi thấy lỗi)

Sau lần chạy demo thứ hai (california_housing, hint v2 đã hết lỗi `corr()`), báo cáo vẫn có: khẳng định "đã loại bỏ giá trị thiếu" chưa từng xảy ra,
"longitude" dịch thành "kinh doanh", dấu chấm hàng nghìn lẫn dấu chấm thập phân (`500.000`), số làm tròn bị viết như số chính xác (`206.900`), giọng nhân quả.

Cờ `report_writer_v2` (mặc định OFF; chỉ `app.py` bật; cần `open_guard_lite`): template pha 2 `REPORT_WRITER_TEMPLATE_V2` =
template guard + (a) mục "CODE ACTIONS" do harness tự dò trong code đã chạy (thao tác làm sạch, thống kê, tương quan, số biểu đồ), người viết chỉ được nói
đã làm sạch/điền/loại bỏ nếu có trong mục này; (b) viết số không có dấu phân cách hàng nghìn, chép số nguyên văn không thêm chữ số;
(c) longitude = kinh độ, latitude = vĩ độ; (d) không dùng "ảnh hưởng/gây ra" giữa các biến. Pha 2 vẫn là một lượt gọi LLM, không thực thi code.
Kèm theo (không đổi hành vi agent): kiểm tra con số hiểu dấu chấm hàng nghìn và ký hiệu khoa học (hết báo động giả), bỏ chú thích rỗng ở phụ lục, app cảnh báo khi pandas khác bản đã pin.
Các run đã chấm giữ nguyên prompt cũ. Chạy kiểm tra: chỉ mô tả, không tuyên bố cải thiện.

## Bổ sung: `open_guard_v2` (2026-11-21, trước khi chạy; thiết kế sau khi thấy lỗi)

Lần demo titanic (`report (3)`): agent đọc dữ liệu 1 bước, tự gõ `answer` (khai 4 biểu đồ, "đã bỏ deck", "đã điền tuổi") rồi FINAL, không gọi `save_fig`. `open_guard` cũ thất bại vì khóa lẫn
với cơ chế chống lặp code (sau khi bị chặn, model gửi lại code cũ và code lặp không được chạy).

Cờ `open_guard_v2` (mặc định OFF; chỉ `app.py` bật, cùng `open_guard_lite`, `error_hint_v2`, `report_writer_v2`):
- FINAL bị từ chối khi trong thư mục output có < 2 biểu đồ (`guard_v2_min_figures`). Chỉ ngưỡng biểu đồ, không có ngưỡng số bước code.
- Thông báo từ chối có khung code mẫu tạo biểu đồ bằng `px` + `save_fig` và dặn "đừng gửi lại code cũ".
- Sau mỗi lần từ chối, harness xóa bộ nhớ "code vừa chạy" của cơ chế chống lặp, nên một khối code gửi lại vẫn được chạy (không còn khóa lẫn).
- Tối đa 3 lần từ chối (`guard_v2_max_refusals`); sau đó FINAL được chấp nhận và ghi `guard_gave_up = true`: phụ lục HTML và app ghi "không đạt ngưỡng biểu đồ", danh sách CODE ACTIONS ghi 0 biểu đồ. Không để hết 20 bước.
- FINAL ở bước cuối luôn được chấp nhận.
Chạy kiểm tra (khi có URL tunnel): titanic, california_housing và 6 dataset chính, seed 42. Chỉ mô tả, không tuyên bố cải thiện; không so trực tiếp với các run cũ.

## Bổ sung: sửa lỗi sau báo cáo thứ 4 và ô yêu cầu của người dùng (2026-11-22; thiết kế sau khi thấy lỗi)

Chỉ app bật (cùng cờ `report_writer_v2`); các run đã chấm giữ nguyên.
- Template V2 thêm 3 quy tắc: chỉ mô tả biểu đồ theo loại, biến, trục (không nêu kết luận nếu số liệu không có trong output); chỉ giải thích cột bằng tên và kiểu;
  không dùng số từ kiến thức riêng. Danh sách CODE ACTIONS thêm dòng "đã làm sạch nhưng không có bước nào sau đó in thống kê: số trong profile là của dữ liệu gốc";
  thẻ CHART cảnh báo biểu đồ cột có > 50 cột (mỗi dòng một cột). Harness thay các từ Hán đã biết bằng tiếng Việt (bảng `CJK_GLOSSARY`; bản gốc lưu ở `report_agent_raw.md`), từ lạ vẫn bị gắn cờ.
- **Yêu cầu của người dùng** (ô nhập trong app, tối đa 2000 ký tự): nối vào đề bài pha 1 ("ADDITIONAL REQUEST FROM THE USER ...") và vào template pha 2 (khối "USER REQUEST", trả lời ở mục 7, chỉ dùng nguồn có sẵn). Ghi trong `open_result.json` và hiện ở đầu báo cáo HTML.
- Loader (`data.py`), thay đổi áp dụng cho mọi cấu hình nhưng **không đổi** cách đọc 14 bảng của bộ dữ liệu đóng băng (đã so sánh từng bảng: 0 khác biệt):
  nhận UTF-16 (BOM), bỏ dòng mô tả trước tiêu đề (CSV và Excel), đếm dấu phân cách ngoài ngoặc kép, bỏ qua dòng sai số cột, mọi lỗi đọc file thành `DataLoadError` có thông báo rõ.

## Bổ sung: `data_guard`, cảnh báo đổi kiểu phá dữ liệu (2026-12-04, trước khi viết code; thiết kế sau khi thấy lỗi)

Lỗi nhắm tới: lớp **S3** (mất dữ liệu âm thầm khi đổi kiểu). Ví dụ: G6_02 (luôn FAIL ở cấu hình full); `open-lite-s42` sales, nơi agent đổi `region`, `product`, `category` sang số rồi gán 0, phá 3 cột phân loại rồi vẫn vẽ box plot theo vùng (khẳng định #14 bịa).
F1/F2F3 cho thấy nhắc bằng prompt không đổi được hành vi model, nên đây là **kiểm tra bằng code trong sandbox**, không phải prompt.

Cờ `data_guard` (mặc định OFF; chỉ `app.py` bật). Sau mỗi bước code chạy không lỗi, worker so các DataFrame cùng tên trước/sau bước đó. Với mỗi cột **đổi kiểu** trong bước:
- (a) tỉ lệ ô có giá trị giảm ≥ 20 điểm phần trăm (và trước đó có ≥ 5 ô có giá trị): cảnh báo "x% giá trị thành thiếu";
- (b) hoặc trước có ≥ 2 giá trị khác nhau, sau chỉ còn 1 (có ít nhất một ô có giá trị): cảnh báo "cột chỉ còn một giá trị".
Cảnh báo (tối đa 5 mỗi bước) được nối vào observation dưới dòng `[data warning]` và ghi vào log (`exec.data_warnings`); không chặn, không sửa dữ liệu, agent tự quyết.
Cột không đổi kiểu không bị kiểm (làm sạch hợp lệ như thay vài giá trị sai bằng NaN không bị báo).

Luật đánh giá (đăng ký trước khi chạy):
- Bắt buộc trước khi bật trong app: test tái hiện lỗi sales (đổi chữ sang số rồi gán 0 phải có cảnh báo) và các phép làm sạch hợp lệ (điền thiếu, đổi chuỗi số sang số, bỏ trùng, lọc dòng) không có cảnh báo.
- Chạy 36 task (cấu hình full + `data_guard`, seed 42/43/44) khi có Kaggle: chỉ kết luận theo điều kiện 2 và 3 của `keep_rule` (không làm hỏng task đang luôn PASS) và đếm số cảnh báo, số cảnh báo sai; **không** dùng điều kiện +4 vì lớp S3 chỉ có G6_02 (tối đa +3).
- Open mode 6 dataset, seed 42: mô tả, không tuyên bố cải thiện (1 lần chạy).
