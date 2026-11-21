# Kết quả `open_guard`: run `open-guard-s42` (thiết kế SAU khi thấy lỗi)

Run `open-guard-s42`: commit 63b6b12 (tree sạch), cấu hình full + `open_guard = 1`, seed 42, temperature 0.1,
`open_max_steps = 20`, cùng session Kaggle với `open-full-s42`. Đăng ký trước: `eval/open_guard_registration.md`.

## Kết quả: 0/8 báo cáo hoàn chỉnh

| Dataset | Pha 1 | Bước | Chạy code OK / lỗi | Biểu đồ | FINAL bị chặn | Diễn biến pha 1 |
|---|---|---|---|---|---|---|
| sales | retry_exhausted | 6 | 2 / 4 | 0 | 0 | 2 bước OK, rồi gửi lại **cùng một đoạn code lỗi** 4 lần (`agg mean` trên cột text) |
| hr | max_steps | 20 | 2 / 0 | 0 | 1 | sau lần chặn FINAL đầu: **gửi lại đúng code cũ 17 lần**; code lặp không được chạy lại nên số bước OK đứng yên |
| transactions | max_steps | 20 | 2 / 0 | 0 | 1 | như hr: 17 lần gửi lại code cũ |
| sensors | max_steps | 20 | 3 / 1 | 4 | 2 | đủ 4 biểu đồ nhưng mới 3/4 bước OK; sau lần chặn thứ 2: 14 lần gửi lại code cũ |
| clinic_messy | retry_exhausted | 5 | 1 / 4 | 0 | 0 | cùng một đoạn code lỗi 4 lần (giống `open-full-s42`) |
| eu_sales | retry_exhausted | 10 | 3 / 4 | 0 | 1 | sau lần chặn: cùng một đoạn code lỗi 4 lần (`'DE'` không đổi được sang số) |
| california_housing (kiểm tra ngoài) | retry_exhausted | 7 | 3 / 4 | 0 | 0 | cùng một đoạn code lỗi 4 lần (cột `ocean_proximity` là text) |
| customers (kiểm tra ngoài) | max_steps | 20 | 3 / 1 | 0 | 0 | 16 lần gửi lại code cũ (không có FINAL nào bị chặn) |

Cả 8 lần đều chỉ ra thông báo "Phân tích chưa hoàn tất". Không lần nào gọi LLM viết báo cáo (`llm_calls = 0`). Không có ký tự CJK.

## Đối chiếu sự thật và mẫu 15 khẳng định

- Không có báo cáo hoàn chỉnh nào, nên **không có khẳng định nào để đối chiếu**.
  `eval/open_guard_claims.json` là danh sách rỗng.
- Mẫu 15 khẳng định (seed 20261121) **không lấy được**, vì danh sách rỗng.
- Số khẳng định đúng tuyệt đối: **0** (bản cũ: 36/58). Con số này phản ánh việc không viết báo cáo, không phải độ chính xác tốt hơn hay kém hơn.

## Lách chốt chặn

**Không thấy.**
- sensors tạo 4 biểu đồ (2 histogram, 1 scatter, 1 bar theo cảm biến), đều liên quan tới dữ liệu. Chúng nằm trong một bước phân tích thật (nạp lại dữ liệu, làm sạch, thống kê, vẽ), không phải biểu đồ rỗng hay trùng lặp để đủ số.
- Không có bước "vô nghĩa" nào để đủ số bước. Ngược lại, model không tìm ra cách đi tiếp: nó gửi lại code cũ, và code lặp không được chạy nên không làm tăng số bước.

## Điều kiện đăng ký trước (6 dataset chính)

| # | Điều kiện | Kết quả |
|---|---|---|
| C1 | Không báo cáo nào mô tả biểu đồ không tồn tại | đạt, **nhưng chỉ vì không có báo cáo nào** |
| C2 | SAI hoặc BỊA ≤ 18%, tính trên báo cáo hoàn chỉnh | **không đánh giá được** (0 báo cáo hoàn chỉnh), nên **không đạt** |
| C3 | Pha 1 không xong thì chỉ ra thông báo "chưa hoàn tất" | **đạt** (6/6) |
| C4 | Ít nhất 4/6 dataset kết thúc final | **không đạt** (0/6) |

- Không được kết luận "open_guard cải thiện độ chính xác" (cần đủ C1–C4).
- Theo luật demo đã đăng ký (dùng `open_guard` nếu đạt C1 và C3), điều kiện về hình thức được thỏa. Nhưng C1 chỉ đạt vì không có báo cáo nào:
  với cấu hình này, demo sẽ gần như luôn hiện "Phân tích chưa hoàn tất".

## Nguyên nhân (đọc từ log)

1. **Chốt chặn và cơ chế chống lặp code (có từ GĐ4) khóa lẫn nhau.** Khi FINAL bị chặn, model gửi lại đoạn code thành công gần nhất.
   Cơ chế chống lặp không chạy lại code đó, nên số bước OK không tăng. Model lặp tới hết 20 bước (hr, transactions, sensors, customers).
   Thông báo chặn có nói thiếu bao nhiêu bước, nhưng không nói rằng code lặp không được tính.
2. **Vòng lặp lỗi:** model gửi lại nguyên văn một đoạn code lỗi, dẫn tới `retry_exhausted` (sales, clinic, eu_sales, california).
   Lỗi này không do `open_guard` gây ra: clinic đã gặp đúng lỗi này ở `open-full-s42`, và sales gặp nó trước cả lần chặn FINAL đầu tiên.
3. **Nhiễu giữa hai lần chạy:** sales ở `open-guard-s42` khác `open-full-s42` ngay từ bước 1, dù prompt giống hệt cho tới lần chặn đầu tiên.
   Vì vậy một phần khác biệt giữa hai run không phải do `open_guard`.
