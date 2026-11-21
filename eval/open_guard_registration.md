# Đăng ký trước: bản sửa `open_guard` cho chế độ mở

Ngày đăng ký: 2026-11-21, **trước khi chạy** `open_guard` lần nào.

**Đây là thiết kế làm SAU khi đã thấy lỗi** của 6 báo cáo `open-full-s42` (`eval/OPEN_FACTCHECK_s42.md`):
agent gõ tay `answer`, mô tả việc làm sạch và biểu đồ chưa từng thực hiện, và vẫn viết báo cáo đủ 7 mục khi pha 1 thất bại.
Kết quả chính vẫn là `open-full-s42` (giữ nguyên trạng). `open_guard` được chạy riêng, báo cáo riêng, và luôn ghi rõ là thiết kế sau khi thấy lỗi.

## Thiết kế (cờ `open_guard`, mặc định OFF; code ở commit chứa file này)

1. **Harness chặn FINAL** cho tới khi có ít nhất `guard_min_ok_steps = 4` lần chạy code thành công
   **và** ít nhất `guard_min_figures = 2` biểu đồ đã lưu bằng `save_fig`.
   - Số biểu đồ được đếm từ các file `.json` trong thư mục output, tức chỉ những lần `save_fig` thành công.
   - FINAL bị chặn vẫn tính là một bước (vẫn nằm trong giới hạn `open_max_steps = 20`).
   - Thông báo gửi lại cho model: `prompts.OPEN_GUARD_REFUSAL`.
   - Nếu FINAL đến đúng ở bước cuối mà vẫn chưa đủ điều kiện, lần chạy kết thúc với trạng thái `max_steps`, không phải `final`.
2. **Pha 2 không nhận `answer` do model gõ.**
   - Dùng template `prompts.REPORT_WRITER_TEMPLATE_GUARD`: không có mục YOUR SUMMARY.
   - Với bước code có gán `answer`, phần code bị ẩn và các dòng output chứa dict `answer` (`key_findings`) bị bỏ.
   - Danh sách biểu đồ được đọc từ thư mục output, không lấy từ những gì model khai.
   - Pha 2 vẫn là **một lượt gọi LLM duy nhất, không thực thi code**.
   - Kiểm tra con số tự động không còn tính `answer` là nguồn. Đây vẫn chỉ là chỉ số thô.
3. **Pha 1 không kết thúc bằng final:** không gọi LLM viết báo cáo. `report_agent.md` chỉ là thông báo
   "Phân tích chưa hoàn tất" (`prompts.INCOMPLETE_REPORT_VI`), không có 7 mục.
4. **Tự động gắn cờ ký tự CJK** (Trung, Nhật, Hàn) trong báo cáo: `phase2.cjk_chars`, `cjk_sample`, `cjk_flag`.
   Cờ được hiện trong phụ lục HTML và trong `app.py`.

Không đổi gì khác: prompt EDA của pha 1 (`OPEN_EDA_QUESTION`), template 7 mục, model, temperature, seed.

## Cách chạy

- Run `open-guard-s42`: cấu hình full (profiling = 1, reflexion = 1, self_check = 0, answer_guard = 0) và **open_guard = 1**,
  seed 42, temperature 0.1, `open_max_steps = 20`. Chạy nối tiếp trong cùng một session Kaggle, mỗi dataset 1 lần.
- **6 dataset chính** (giống `open-full-s42`): sales.csv, hr.xlsx, transactions.parquet, sensors.tsv, clinic_messy.xlsx, eu_sales.csv.
- **2 dataset kiểm tra ngoài** (báo cáo riêng, không tính vào điều kiện "đạt"):
  real/california_housing.csv và synthetic/customers.json.
- Sau khi bắt đầu chạy, chỉ được sửa lỗi kỹ thuật (crash, cắt context, parse); không chỉnh prompt hay ngưỡng.

## Đánh giá và điều kiện "đạt"

Đối chiếu sự thật cho 6 báo cáo chính theo đúng phương pháp và nhãn của `eval/OPEN_FACTCHECK_s42.md`
(cùng người đối chiếu; không làm mù được, đây là một giới hạn).

`open_guard` **đạt** khi thỏa cả 4 điều kiện trên 6 dataset chính:

| # | Điều kiện | Mốc của `open-full-s42` |
|---|---|---|
| C1 | Không báo cáo nào mô tả biểu đồ không có trong thư mục output | 3/6 báo cáo có mô tả như vậy |
| C2 | Tỉ lệ khẳng định SAI hoặc BỊA ≤ 18% (một nửa mốc) | 21/58 = 36% |
| C3 | Mọi lần pha 1 không kết thúc final đều chỉ ra thông báo "chưa hoàn tất", không có báo cáo 7 mục | clinic có báo cáo 7 mục dù pha 1 thất bại |
| C4 | Ít nhất 4/6 dataset kết thúc final, nghĩa là đã đạt ngưỡng 4 bước code và 2 biểu đồ | (không áp dụng) |

- Báo cáo "chưa hoàn tất" không có khẳng định nào, nên không tính vào C2. Đó là lý do có thêm C4: tránh trường hợp đạt C2 chỉ nhờ không viết gì.
- Dataset kiểm tra ngoài và ký tự CJK: chỉ ghi nhận, không phải điều kiện.

**Nếu đạt:** `app.py` dùng `open_guard = 1` làm mặc định cho demo.
**Nếu không đạt:** cờ giữ OFF và báo lại người dùng trước khi quyết định demo dùng cấu hình nào.
Judge vẫn **chưa** chấm, cho tới khi người dùng quyết định.
