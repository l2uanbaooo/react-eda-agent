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
