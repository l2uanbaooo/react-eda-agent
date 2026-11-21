# Kết quả chấm chất lượng báo cáo (E4)

Protocol: `eval/judge_rubric.md`. Điểm tổng = c1 + ... + c6 (6-30). Đối chiếu sự thật: `eval/OPEN_FACTCHECK_s42.md`, `eval/OPEN_FACTCHECK_lite_s42.md`. Judge không thấy dữ liệu, nên không kiểm được độ đúng của con số.

## open-lite-s42 (bộ chính (demo))

| Báo cáo | ChatGPT (TB tổng, n) | Qwen (TB tổng, n) | Tay | Khẳng định | SAI+BỊA | Tỉ lệ SAI+BỊA | Biểu đồ ma |
|---|---|---|---|---|---|---|---|
| synthetic_eu_sales_csv | 18.5 (2) | 24 (2) | 14 (1) | 6 | 0 | 0.0 | không |
| synthetic_hr_xlsx | 17 (2) | 26 (2) | - | 9 | 1 | 0.111 | không |
| synthetic_sales_csv | 23 (2) | 30 (2) | 18 (1) | 16 | 5 | 0.312 | không |
| synthetic_sensors_tsv | 18.5 (2) | 21 (2) | - | 6 | 1 | 0.167 | không |
| synthetic_transactions_parquet | 15.5 (2) | 22 (2) | 11 (1) | 6 | 0 | 0.0 | không |

- Spearman (điểm ChatGPT, tỉ lệ SAI+BỊA): 0.711 (n = 5); Qwen: 0.359 (n = 5). Nếu judge phản ánh độ đúng, hệ số phải âm. n rất nhỏ: chỉ để mô tả.
- Spearman ChatGPT với Qwen (điểm tổng): 0.41.
- 2 lần chấm của ChatGPT: {'n': 5, 'exact': 0.9, 'within_1': 1.0, 'mae': 0.1}; Qwen: {'n': 5, 'exact': 1.0, 'within_1': 1.0, 'mae': 0} (exact / within_1 = tỉ lệ ô tiêu chí trùng hoặc lệch tối đa 1; mae = lệch tuyệt đối trung bình).

## open-full-s42 (bộ đã đăng ký)

| Báo cáo | ChatGPT (TB tổng, n) | Qwen (TB tổng, n) | Tay | Khẳng định | SAI+BỊA | Tỉ lệ SAI+BỊA | Biểu đồ ma |
|---|---|---|---|---|---|---|---|
| synthetic_eu_sales_csv | 18 (1) | 24 (2) | - | 10 | 3 | 0.3 | không |
| synthetic_hr_xlsx | 18 (1) | 30 (2) | - | 11 | 4 | 0.364 | có |
| synthetic_clinic_messy_xlsx | 17 (1) | 18 (2) | - | 9 | 4 | 0.444 | không |
| synthetic_sales_csv | 17 (1) | 28 (2) | - | 12 | 6 | 0.5 | có |
| synthetic_sensors_tsv | 18 (1) | 24 (2) | - | 8 | 4 | 0.5 | có |
| synthetic_transactions_parquet | 17 (1) | 25 (2) | - | 8 | 0 | 0.0 | không |

- Spearman (điểm ChatGPT, tỉ lệ SAI+BỊA): 0.0 (n = 6); Qwen: -0.074 (n = 6). Nếu judge phản ánh độ đúng, hệ số phải âm. n rất nhỏ: chỉ để mô tả.
- Spearman ChatGPT với Qwen (điểm tổng): 0.099.
- 2 lần chấm của ChatGPT: {'n': 0}; Qwen: {'n': 6, 'exact': 1.0, 'within_1': 1.0, 'mae': 0} (exact / within_1 = tỉ lệ ô tiêu chí trùng hoặc lệch tối đa 1; mae = lệch tuyệt đối trung bình).

## Chấm tay so với judge (3 báo cáo của open-lite-s42)

- ChatGPT: {'n': 3, 'exact': 0.389, 'within_1': 0.778, 'mae': 0.778}
- Qwen: {'n': 3, 'exact': 0.111, 'within_1': 0.167, 'mae': 1.833}

