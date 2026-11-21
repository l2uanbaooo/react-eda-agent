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
