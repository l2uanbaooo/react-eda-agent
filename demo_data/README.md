# demo_data: thư mục dữ liệu mẫu để thử app

Trong app, chọn **"Thư mục trên máy"** và dán đường dẫn thư mục này (mặc định đã điền sẵn). Các file được sắp theo chủ đề:

| Thư mục | File | Ghi chú |
|---|---|---|
| 01_ban_hang | sales.csv, eu_sales.csv | có dòng trùng, thiếu giá trị; eu_sales dùng `;` và dấu phẩy thập phân, ngày dd.mm.yyyy |
| 02_nhan_su | hr.xlsx | nhiều sheet (README, employees, departments) |
| 03_y_te | clinic_messy.xlsx | dữ liệu bẩn: ngày nhiều định dạng, tuổi sai, có sheet từ điển dữ liệu |
| 04_cam_bien | sensors.tsv | dòng bị xáo trộn, thiếu giờ, một cảm biến bị kẹt |
| 05_giao_dich | transactions.parquet | 45 nghìn dòng |
| 06_khach_hang | customers.json | JSON dạng danh sách bản ghi |
| 07_du_lieu_thuc | titanic.csv, penguins.csv, tips.csv, california_housing.csv | dữ liệu công khai |

Đây là **bản sao** của `datasets/` (thư mục đó được đóng băng cho phần đánh giá, không sửa). Bạn có thể bỏ file của riêng mình
(csv, tsv, txt, xlsx, json, jsonl, parquet) vào thư mục này hoặc trỏ app tới một thư mục khác.
