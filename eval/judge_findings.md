# Phát hiện từ việc chấm báo cáo (bổ sung cho `eval/judge_analysis.md`)

Nguồn: `eval/judge_calibration.xlsx` (ChatGPT 16 lượt, model ghi là "ChatGPT Chat · High" vì giao diện không hiện tên model; chấm tay 3 lượt, chấm trước khi xem điểm judge),
`eval/judge_qwen.json` (`qwen2.5:14b-instruct`, temperature 0, 22 lượt), đối chiếu sự thật ở `eval/OPEN_FACTCHECK_s42.md` và `eval/OPEN_FACTCHECK_lite_s42.md`.
Mẫu rất nhỏ (5 + 6 báo cáo, 3 báo cáo chấm tay): mọi hệ số dưới đây chỉ để mô tả.

## 1. Điểm tay so với judge (3 báo cáo của open-lite-s42)

| Báo cáo | Tay | ChatGPT (TB 2 lần) | Qwen (TB 2 lần) |
|---|---|---|---|
| sales | 18 | 23 | 30 |
| eu_sales | 14 | 18.5 | 24 |
| transactions | 11 | 15.5 | 22 |

- **Thứ tự** của cả hai judge trùng với chấm tay (sales > eu_sales > transactions).
- **Mức điểm** thì khác: ChatGPT cao hơn chấm tay trung bình **+4.7** điểm tổng; Qwen cao hơn **+11**.
- Theo từng ô tiêu chí (18 ô):
  - ChatGPT: trùng 39%, lệch tối đa 1 điểm 78%, lệch trung bình 0.78;
  - Qwen: trùng 11%, lệch tối đa 1 điểm 17%, lệch trung bình 1.83.
- Qwen cho 5/5 ở c1, c4, c6 cho cả 3 báo cáo; ở sales thì cho 5/5 cả 6 tiêu chí (30/30).

## 2. Độ ổn định giữa 2 lần chấm

- **ChatGPT** (open-lite-s42, 5 báo cáo × 6 tiêu chí): trùng 90%, lệch tối đa 1 điểm 100%, lệch trung bình 0.1.
- **Qwen** (11 báo cáo): trùng 100%. Điều này đúng như mong đợi ở temperature 0 với cùng prompt; nó không nói gì về độ đúng của điểm.

## 3. Điểm judge so với tỉ lệ SAI/BỊA

| Bộ | Tỉ lệ SAI hoặc BỊA | ChatGPT (TB tổng) | Qwen (TB tổng) |
|---|---|---|---|
| open-lite-s42 | 7/43 = 16% | 18.5 | 24.6 |
| open-full-s42 | 21/58 = 36% | 17.5 | 24.8 |

- Bộ cũ sai **gấp hơn 2 lần** nhưng điểm judge gần như **không đổi**: ChatGPT chỉ thấp hơn 1 điểm, Qwen thậm chí cao hơn.
- **Hệ số Spearman** giữa điểm và tỉ lệ SAI/BỊA (judge tốt thì hệ số phải âm):

  | Judge | open-lite (n = 5) | open-full (n = 6) |
  |---|---|---|
  | ChatGPT | +0.71 | 0.00 |
  | Qwen | +0.36 | −0.07 |

- **Judge có thưởng cho báo cáo dài nhưng sai không? Có, rõ nhất ở Qwen.** Tính trên cả 11 báo cáo:

  | Judge | Spearman(điểm, độ dài) | Spearman(điểm, số khẳng định) | Spearman(điểm, tỉ lệ SAI/BỊA) |
  |---|---|---|---|
  | Qwen | **0.75** | 0.71 | 0.18 |
  | ChatGPT | 0.30 | 0.11 | 0.10 |

  Ví dụ cụ thể:
  - open-full **hr** (36% SAI/BỊA, 4 biểu đồ không tồn tại): Qwen **30/30**.
  - open-full **sales** (50% SAI/BỊA, 4 biểu đồ không tồn tại): Qwen 28.
  - open-lite **sales** (31% SAI/BỊA, dài nhất): điểm cao nhất ở cả ChatGPT (23) và Qwen (30), và cũng cao nhất ở chấm tay (18).
  - Ngược lại, hai báo cáo **0% SAI/BỊA** (open-lite transactions, eu_sales) được ChatGPT cho 15.5 và 18.5, Qwen cho 22 và 24.
- Lý do: judge không thấy dữ liệu (đã ghi trong rubric), nên chấm theo độ đầy đủ và độ chi tiết của văn bản.
  Báo cáo có nhiều số và nhiều mục được điểm cao, kể cả khi số sai hoặc hành động được mô tả chưa từng xảy ra.
  **Điểm judge vì vậy không thay được đối chiếu sự thật.** Hai thước đo phải được báo cáo song song.

## 4. c5: báo cáo mô tả biểu đồ không tồn tại

Đầu vào của judge: các biểu đồ có thật được đưa vào dưới dạng thẻ CHART. Ba báo cáo có biểu đồ "ma" (open-full sales, hr, sensors) không có thẻ CHART nào, chỉ có đoạn văn mô tả biểu đồ.

| Báo cáo (biểu đồ ma) | ChatGPT c5 | Qwen c5 (2 lần) |
|---|---|---|
| open-full **hr** | **2** | **5, 5** |
| open-full **sales** | 1 | **5, 5** |
| open-full sensors | 1 | 1, 1 |

- **Cho c5 > 1 dù biểu đồ không tồn tại:** open-full hr (ChatGPT 2, Qwen 5) và open-full sales (Qwen 5).
  Qwen cho điểm tối đa cho biểu đồ không có thật trong 2/3 trường hợp. ChatGPT gần như luôn phát hiện việc thiếu thẻ CHART.
- **Liên quan:** open-lite **sales** có 4 biểu đồ thật, nhưng mô tả box plot là BỊA (#14) và mô tả heatmap là SAI (#15).
  Judge vẫn cho c5 = 4 (ChatGPT) và 5 (Qwen); chấm tay cho 3. Thẻ CHART chỉ cho judge biết loại biểu đồ và trục, không cho biết biểu đồ có đúng nội dung được mô tả hay không.
- Các báo cáo ghi đúng là "không có biểu đồ" đều nhận c5 = 1 từ cả hai judge và từ chấm tay, đúng rubric.

## Kết luận cho báo cáo luận văn

- Dùng **ChatGPT** làm judge chính là hợp lý: ổn định giữa 2 lần, cùng thứ tự với chấm tay, lệch ít hơn Qwen nhiều,
  và gần như phát hiện được biểu đồ không tồn tại. Nhưng ChatGPT **không** phân biệt được báo cáo sai với báo cáo đúng.
- **Qwen** không dùng được làm judge độc lập: điểm cao hơn chấm tay khoảng 11/30, tương quan mạnh với độ dài, và cho 5/5 cho biểu đồ không tồn tại.
- Chất lượng báo cáo nên được trình bày bằng **hai thước đo**: điểm rubric của ChatGPT (độ đầy đủ, cách trình bày) và tỉ lệ SAI/BỊA từ đối chiếu sự thật (độ đúng).
