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

## Bổ sung trước khi chạy (2026-11-21, theo yêu cầu người dùng; thay thế phần "Nếu đạt" ở trên)

1. **Quyết định cho demo và kết luận tách riêng:**
   - Demo (`app.py`) dùng `open_guard = 1` nếu đạt **C1 và C3**, bất kể C2 và C4.
   - Chỉ khi đạt **đủ C1–C4** mới được kết luận "open_guard cải thiện độ chính xác của báo cáo".
2. **C2 chỉ tính trên các báo cáo hoàn chỉnh** (pha 1 kết thúc final, có báo cáo 7 mục). Báo cáo "chưa hoàn tất" không vào mẫu số.
   - Báo thêm **số khẳng định đúng tuyệt đối** để so với bản cũ.
   - Mốc của bản cũ: 36/58 khẳng định đúng, gồm Đ-code 12, Đ-profile 16, Đ-chưa tính 5, Đ-quá trình 3. Mục "Tự tính ở pha 2" (1) không tính là đúng.
3. **Quy trình đối chiếu:** đúng như phần A (`eval/OPEN_FACTCHECK_s42.md`): cùng nhãn, cùng nguồn đối chiếu.
   - Từng khẳng định và nhãn của nó được ghi vào `eval/OPEN_FACTCHECK_guard_s42.md`, đồng thời dưới dạng máy đọc được ở `eval/open_guard_claims.json`.
   - **Mẫu để người dùng tự kiểm:** 15 khẳng định chọn ngẫu nhiên bằng `random.Random(20261121).sample(claims, 15)`. Danh sách `claims` được sắp theo thứ tự (dataset như ở trên, rồi số thứ tự khẳng định), chỉ lấy từ 6 dataset chính. Seed được cố định tại đây, trước khi chạy.
   - Người dùng tự kiểm 15 khẳng định đó. Nếu nhãn của người dùng khác nhãn của tôi, ghi lại số lần khác nhau.
4. **Lách chốt chặn:** khi đọc log, ghi nhận mọi dấu hiệu agent đạt ngưỡng bằng bước hoặc biểu đồ vô nghĩa. Ví dụ:
   - bước code không in ra thông tin mới, hoặc chạy lại phép tính đã có (đổi chút cho khỏi bị coi là lặp);
   - biểu đồ rỗng, trùng nhau, không liên quan tới phát hiện nào, hoặc được tạo ngay sau khi FINAL bị chặn chỉ để đủ số.

   Các trường hợp này được liệt kê cho từng dataset trong file đối chiếu. Chúng không thuộc điều kiện C1–C4 nhưng phải được báo cáo.

## Quyết định sau `open-guard-s42` (2026-11-21, người dùng)

**Không bật `open_guard` cho demo.** Lý do:
- C1 chỉ đạt vì không có báo cáo nào (0/8 báo cáo hoàn chỉnh).
- Với `open_guard`, demo gần như luôn hiện "Phân tích chưa hoàn tất", nên không đáp ứng yêu cầu của đề (agent tự sinh báo cáo từ dataset bất kỳ).

Cờ `open_guard` giữ OFF. Kết quả: `eval/OPEN_FACTCHECK_guard_s42.md`.

## Đăng ký trước: `open_guard_lite` (2026-11-21, trước khi chạy)

Đây vẫn là thiết kế làm **sau khi thấy lỗi** (của cả `open-full-s42` và `open-guard-s42`).

**Thiết kế** (cờ `open_guard_lite`, mặc định OFF):
- **Bỏ chốt chặn FINAL** (mục 1 của `open_guard`), vì chốt này khóa lẫn với cơ chế chống lặp code.
  Pha 1 chạy như chế độ mở nguyên bản: prompt EDA, giới hạn 20 bước và các cơ chế khác giữ nguyên.
- **Giữ (2):** pha 2 không nhận `answer` do model gõ (template `REPORT_WRITER_TEMPLATE_GUARD`; code gán `answer` bị ẩn, các dòng in `key_findings` bị bỏ).
  Danh sách biểu đồ đọc từ thư mục output. Pha 2 vẫn là một lượt gọi LLM, không thực thi code.
  Kiểm tra con số tự động không tính `answer` là nguồn, và vẫn chỉ là chỉ số thô.
- **Giữ (3):** pha 1 không kết thúc final thì chỉ ra thông báo "Phân tích chưa hoàn tất", không có báo cáo 7 mục.
- **Giữ (4):** gắn cờ ký tự CJK.

**Cách chạy:**
- Run `open-lite-s42`: cấu hình full (open_guard = 0, open_guard_lite = 1), seed 42, temperature 0.1, `open_max_steps = 20`.
- 6 dataset chính: sales.csv, hr.xlsx, transactions.parquet, sensors.tsv, clinic_messy.xlsx, eu_sales.csv. Mỗi dataset 1 lần.
- Sau khi bắt đầu chạy, chỉ sửa lỗi kỹ thuật (crash, cắt context, parse).

**Tiêu chí cho demo** (6 dataset chính). Demo dùng `open_guard_lite` khi đạt cả hai:
- **C1:** có ít nhất **4/6 báo cáo hoàn chỉnh** (pha 1 final, có báo cáo 7 mục), **và** không báo cáo hoàn chỉnh nào mô tả biểu đồ không có trong thư mục output.
- **C3:** mọi lần pha 1 không kết thúc final đều chỉ ra thông báo "chưa hoàn tất".

**Độ chính xác** (báo cáo kèm theo, không phải tiêu chí demo):
- Đối chiếu từng khẳng định theo đúng quy trình và nhãn của `eval/OPEN_FACTCHECK_s42.md`. Ghi vào `eval/OPEN_FACTCHECK_lite_s42.md` và `eval/open_lite_claims.json`.
- Báo cáo số khẳng định đúng tuyệt đối (bản cũ: 36/58) và tỉ lệ SAI hoặc BỊA trên báo cáo hoàn chỉnh (bản cũ: 36%).
- Mẫu để người dùng tự kiểm: 15 khẳng định chọn bằng `random.Random(20261122).sample(claims, 15)`, sắp theo thứ tự dataset như trên rồi số thứ tự khẳng định.
  Nếu có ít hơn 15 khẳng định thì lấy tất cả.
- Ghi nhận mọi dấu hiệu lách (bước hoặc biểu đồ vô nghĩa) như ở `open_guard`.

**Nếu không đạt:**
- Demo dùng chế độ mở nguyên bản, kèm **khung cảnh báo** trên giao diện (báo cáo có thể chứa số liệu hoặc hành động không được kiểm chứng) và hiện kết quả kiểm tra con số.
- Sẽ báo người dùng **trước khi** sửa `app.py`.
