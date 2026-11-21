# GĐ6: tổng hợp ablation và các bản sửa (F1, F2F3)

> **Mọi con số đo ở temperature 0.1**, seed 42/43/44, 36 task (`eval/tasks.json`, đóng băng), sandbox Docker
> `eda-sandbox:1.1`, model `qwen2.5-coder:14b` (Ollama trên Kaggle GPU, qua cloudflared).
> Độ lệch chuẩn (sd) là độ lệch giữa 3 seed của cùng một cấu hình. Ở temperature cao hơn, độ dao động
> sẽ lớn hơn; các sd dưới đây **không** đại diện cho cấu hình đó.
> Đây là kết quả trên **chính bộ task đã dùng để phân tích lỗi và chọn cấu hình** (xem mục 7).
> Không dùng tài liệu này để tuyên bố đạt chỉ tiêu.

Nguồn số liệu: `runs/<run_id>/summary.json` và `runs/_compare/{ablation,base-reflexion,prof-vs-full,f1,f2f3}/compare.md`
(tạo bằng `eval/compare.py`), `eval/refl_count.py`, và log JSONL của từng task.

## 1. Bảng tổng hợp

| Cấu hình | Cờ | Runs (commit) | K1 trung bình ± sd [min–max] | Số pass / 108 | K2 gộp | Luôn PASS / luôn FAIL / đổi giữa seed | Repeated code / run | Bước / task | Token / run |
|---|---|---|---|---|---|---|---|---|---|
| base | profiling=0, reflexion=0 | abl-base-s42..44 (304f935) | 75,0% ± 7,3 [69,4–83,3] | 81 | 75,0% (33/44) | 24 / 5 / 7 | 2,67 | 3,57 | 161,6k |
| base + reflexion | profiling=0, reflexion=1 | abl-base-refl-s42..44 (304f935) | 74,1% ± 4,2 [69,4–77,8] | 80 | 86,4% (38/44) | 23 / 6 / 7 | 6,33 | 3,72 | 167,2k |
| + profiling | profiling=1, reflexion=0 | abl-prof-s42..44 (304f935) | 85,2% ± 4,2 [80,6–88,9] | 92 | 100% (15/15), mẫu nhỏ | 29 / 3 / 4 | 6,00 | 2,72 | 177,0k |
| **full (cấu hình cuối)** | profiling=1, reflexion=1 | abl-full-v1 (c55a66b), abl-full-s43..44 (304f935) | 85,2% ± 4,2 [80,6–88,9] | 92 | 100% (14/14), mẫu nhỏ | 29 / 3 / 4 | 6,33 | 2,73 | 178,2k |
| full + F1 | + self_check=1 | f1-s42..44 (1af5119) | 85,2% ± 4,2 [80,6–88,9] | 92 | 100% (15/15), mẫu nhỏ | 28 / 3 / 5 | 14,00 | 3,93 | 285,6k |
| full + F2F3 | + answer_guard=1 | f2f3-s42..44 (fa04aa5) | 85,2% ± 4,2 [80,6–88,9] | 92 | 81,8% (18/22) | 29 / 4 / 3 | 3,33 | 2,63 | 191,4k |

- K1 = tỉ lệ task PASS theo checker tự động (không dùng LLM). K2 = tỉ lệ lỗi thực thi được tự sửa
  (gộp 3 seed). Lint (pylint trung bình/task) nằm trong khoảng 9,71–9,97 ở mọi cấu hình; ruff F: tổng cộng 1 lỗi trên 3 run, ở mọi cấu hình.
- Nhóm full trộn hai commit: c55a66b ở seed 42 và 304f935 ở seed 43/44. `compare.py` đánh dấu nhóm này
  **MULTIPLE**. `git diff c55a66b 304f935` chỉ chạm vào `eval/compare.py`, `eval/run_eval.py`,
  `eval/score.py` và test (thêm compare, ghi commit/env vào manifest); code agent, prompt, sandbox và
  config không đổi.

## 2. Độ ổn định và ngưỡng nhiễu

- Cùng session Kaggle, cùng seed: quỹ đạo lặp lại y hệt (35/36 và 36/36 task).
- Khác session, cùng seed 42: 29/36 task có quỹ đạo giống hệt, 36/36 task có cùng kết quả PASS/FAIL.
  Nghĩa là còn một phần nhiễu không đến từ seed (khác session, khác GPU Kaggle).
- Tổng số pass của mỗi cấu hình dao động khoảng ±2,6 giữa các seed, nên hiệu giữa hai cấu hình dao động
  khoảng ±3,7. Từ đó chọn **ngưỡng giữ bản sửa: net ≥ +4 pass trên 3 seed**.

## 3. Ablation

**Pre-profiling** (base → + profiling): net **+11** pass.
- Tốt hơn ở G1_02, G3_02, G3_03, G3_05, G4_01, G4_02, G4_06, G5_02; kém hơn ở G2_06.
- Số task đổi PASS/FAIL giữa các seed giảm từ 7 xuống 4.
- Lợi thế ở G1_02 (chọn đúng sheet) đến từ việc profiling liệt kê các sheet: ở cấu hình baseline,
  `load_data` không đưa ra gợi ý sheet nào (SPEC mục 13).

**Reflexion: tác dụng không đo được trên bộ task này.**
- Reflexion chỉ đổi prompt từ lỗi thứ 2 của cùng một task: fix prompt mang các lesson của những lỗi trước.
  Task có 0 hoặc 1 lỗi chạy với prompt giống hệt khi tắt reflexion.
- Khi có profiling (prof → full): không task nào đổi kết quả (net 0). Lesson chỉ thực sự vào prompt
  2 lần, đều ở G4_04 seed 43, và lượt đó FAIL.
- Khi không có profiling (base → base + reflexion): net −1. Lesson vào prompt 22 lần, trong 9 lượt chạy
  (G3_02, G4_03, G4_04, G4_06, G6_02); không lượt nào PASS.
  - 5 task đổi kết quả (G3_02 +1, G3_05 +1, G3_03 −1, G4_04 −1, G5_06 −1) đều rẽ hướng **trước** khi có
    lesson nào, nên đây là nhiễu giữa các session, không phải tác dụng của reflexion.
  - `abl-base-refl-s43` chạy qua hai session Kaggle khác nhau.
- K2 tăng từ 75,0% lên 86,4%, nhưng con số này gộp từ những lỗi khác nhau ở mỗi run, nên không dùng làm
  bằng chứng cho reflexion.

## 4. Phân loại lỗi (từ log các run full và prof)

| Lớp | Mô tả | Task (cấu hình full) |
|---|---|---|
| S1 | Giá trị đáp án không có căn cứ (bịa, hoặc "chỉnh" cho khớp) | G4_02 (không ổn định) |
| S2 | Vi phạm định nghĩa của đề, gồm cả bỏ qua bước bắt buộc | G4_03, G6_02, G6_03 (luôn FAIL); G5_02 (không gọi `save_fig`) |
| S3 | Mất dữ liệu âm thầm khi đổi kiểu | G6_02 |
| S4 | Sai kiểu/dạng đáp án (chuỗi JSON thay vì dict, sai key) | G2_06, G4_04 |
| S5 | Vòng lặp lặp lại code | G4_04 |

## 5. Các bản sửa: luật quyết định được đăng ký trước khi chạy

- **Luật chung** `keep_rule` (commit 007d200): giữ bản sửa chỉ khi đạt đủ:
  1. net ≥ +4 pass trên 3 seed;
  2. không task nào đang luôn PASS bị tụt xuống ≤ 1/3;
  3. mất ≤ 2 pass ở các task đang luôn PASS;
  4. ≥ 3/4 số pass tăng thêm đến từ task mục tiêu;
  4b. log xác nhận lớp lỗi mục tiêu đã biến mất.
- **Luật riêng** `targeted_keep_rule` cho F2F3 (commit bc45bad, đăng ký trước khi viết code F2F3):
  ≥ 4/6 lượt chạy của task mục tiêu PASS (bản full: 2/6); điều kiện 2 và 3 giữ nguyên; log xác nhận
  không còn S4/S5 trong **mọi** lượt chạy của task mục tiêu.
- Mọi bản sửa đều nằm sau một cờ, mặc định OFF, và được so với nhóm full ở cùng các seed.

### F1: tự kiểm tra một lần trước FINAL (cờ `self_check`): **LOẠI**

| Điều kiện | Giá trị | Cần | Đạt |
|---|---|---|---|
| 1. Net gain | 0 (tốt hơn: G4_02; kém hơn: G6_04) | ≥ +4 | KHÔNG |
| 2. Task luôn PASS tụt xuống ≤ 1/3 | không có | không có | có |
| 3. Pass mất ở task luôn PASS | 1 | ≤ 2 | có |
| 4. Tỉ lệ pass tăng đến từ task mục tiêu | 1,0 | ≥ 0,75 | có |

Kết luận từ log:
- Self-check chạy 105 lần (35 task × 3 seed) nhưng `answer` chỉ đổi đúng **1 lần**: G4_02 seed 43,
  từ sai sang đúng. Trước đó model ra `invalid = 0` bằng một phép trừ vô nghĩa rồi `max(..., 0)`;
  sau self-check, nó tính lại trực tiếp ra 16. Không có lần nào từ đúng sang sai.
- G4_02 seed 42 vẫn sai (invalid = 10).
- G4_03 vẫn ra 18 thay vì 15 ở cả 3 seed. G6_02, G6_03 vẫn FAIL.
- G5_02 seed 43 vẫn không gọi `save_fig`, dù checklist có nhắc.
- Pass tăng ở G4_02 seed 44 và pass mất ở G6_04 seed 42 đều xảy ra **trước** bước self-check, nên là nhiễu.
- Chi phí: số token mỗi run tăng 60% (178k → 286k). Repeated code tăng từ 6,33 lên 14 mỗi run, vì sau
  khi bị hỏi lại model thường gửi lại đúng đoạn code cũ.

### F2F3: kiểu/dạng của `answer` trong mỗi observation + lấy mẫu lại khi lặp code (cờ `answer_guard`): **LOẠI**

| Điều kiện | Giá trị | Cần | Đạt |
|---|---|---|---|
| 1t. Lượt chạy task mục tiêu PASS (G2_06, G4_04) | 1/6 (bản full: 2/6) | ≥ 4/6 | KHÔNG |
| 2. Task luôn PASS tụt xuống ≤ 1/3 | không có | không có | có |
| 3. Pass mất ở task luôn PASS | 1 (G6_04) | ≤ 2 | có |

Tính trên cả 36 task: net 0 (tốt hơn: G4_02, G5_02; kém hơn: G4_04, G6_04).

Kết luận từ log:
- **S4 vẫn còn.**
  - G2_06 seed 42 và 44: model nhận được dòng "TYPE AND SHAPE … JSON TEXT that encodes a dict, not a
    Python dict object" nhưng vẫn trả FINAL ngay bước sau, khẳng định `answer` đúng định dạng.
  - G4_04 seed 42: `answer` là dict 744 key theo mốc thời gian. F2 hiện rõ shape này ở mọi observation,
    model vẫn trả FINAL.
  - G4_04 seed 43: model sửa chuỗi JSON thành dict, nhưng key lại là tên cột thay vì mã sensor.
- **S5:** G4_04 không còn lượt nào kết thúc `max_steps` do lặp code (seed 44 hết số lần sửa vì lỗi
  thực thi). Nhưng G6_02 seed 44 được lấy mẫu lại 7 lần (temperature 0.7, seed khác) mà vẫn kết thúc
  `max_steps`: lấy mẫu lại không phá được vòng lặp.
- **Repeated code giảm từ 6,33 xuống 3,33 mỗi run** (theo seed: 2 / 0 / 8; có 8 lần lấy mẫu lại).
  Một phần mức giảm này đến từ chính cách đếm: lần lặp thứ 2 liên tiếp bị thay bằng lời gọi lấy mẫu lại,
  và nếu lời gọi đó ra code mới thì không còn tính là lặp. Mức giảm này **không** chuyển thành pass.
  Số bước mỗi task cũng giảm nhẹ (2,73 → 2,63).

### F4: quy tắc khi đổi kiểu dữ liệu (cờ `conversion_rule`): **KHÔNG TRIỂN KHAI**

F4 chỉ nhắm G6_02 (đang 0/3), nên tối đa chỉ được +3 pass, không thể đạt +4 của `keep_rule`. Thêm vào
đó, F1 và F2 đều cho thấy sửa bằng prompt hay bằng cách đưa thêm thông tin không đổi được hành vi của
Qwen2.5-Coder 14B ở các lớp lỗi S1, S2 và S4.

## 6. Cấu hình cuối

**full**: profiling = 1, reflexion = 1, self_check = 0, answer_guard = 0; F4 không có trong code.
Đây cũng là giá trị mặc định trong `config.py`.

- Ở cấu hình này, luôn FAIL: G4_03, G6_02, G6_03 (S2/S3).
- Không ổn định giữa các seed: G2_06 (S4), G4_02 (S1), G4_04 (S4/S5), G5_02 (S2).
- Reflexion được giữ vì là một phần của thiết kế, chứ không phải vì đã đo được lợi ích (mục 3).

## 7. Giới hạn và rủi ro quá khớp

1. **Không có tập kiểm tra tách riêng.** Cùng 36 task được dùng để phân loại lỗi, thiết kế bản sửa và
   chọn cấu hình. K1 85,2% vì vậy là con số trên tập phát triển, có thể lạc quan so với task mới.
2. **Một số cơ chế của agent được thiết kế từ log của chính bộ task này**, trước khi đóng băng phép đo
   GĐ6: chặn lặp code và báo trạng thái `answer` trong observation (từ log G4_01 ở GĐ4). Các lần đo sau
   đó đều tính cả G4_01.
3. **Task, dữ liệu tổng hợp (cùng các bẫy cài sẵn) và checker do cùng một người viết.** Dung sai và cách
   diễn giải đề có thể vô tình khớp với cách agent làm.
4. **Mẫu nhỏ:** 3 seed cho mỗi cấu hình. K2 ở các cấu hình có profiling chỉ có 14–22 lỗi (Wilson CI rộng).
   Một khác biệt dưới ±4 pass không phân biệt được với nhiễu.
5. **Temperature 0.1** làm độ dao động thấp. Nhiễu giữa các session Kaggle vẫn còn
   (29/36 quỹ đạo giống nhau ở cùng seed).
6. Hai bản sửa bị loại đã được chạy trên cùng bộ task. Việc chúng **không** được giữ lại giúp hạn chế quá
   khớp do chọn lọc, nhưng thời gian và số lần thử cấu hình vẫn được dùng trên chính bộ task này.

Đề xuất khi trình bày: gọi K1 là "kết quả trên bộ task phát triển". Nếu có điều kiện, thêm một bộ task
mới chưa từng dùng để phân tích lỗi (cần dữ liệu và ground truth mới, ngoài bộ đã đóng băng) rồi chạy
cấu hình cuối đúng một lần.
