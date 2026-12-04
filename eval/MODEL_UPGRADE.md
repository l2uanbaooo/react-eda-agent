# Nâng cấp LLM lên Qwen3.5 / Qwen3.6: nên hay không, và cách làm trên Kaggle

Ngày 2026-12-03. Trả lời câu hỏi "LLM có phải phát triển không, tôi muốn nâng lên Qwen 3 / 3.5 / 3.6, chạy trên Kaggle thì xử lý thế nào".

## 1. Thời gian đi đâu (đo trên các lần chạy demo, Kaggle T4, qwen2.5-coder:14b)
- Gần như **100% thời gian là LLM**; chạy code trong sandbox chỉ 0-1 giây mỗi bước.
- Tốc độ sinh khoảng **10-17 token/s**; mỗi lượt gọi đọc khoảng 3-4 nghìn token prompt.
- Pha 2 (viết báo cáo, một lượt gọi) mất 87-125 giây.

Vì vậy muốn nhanh hơn thì phải đổi ở phía LLM: model nhanh hơn, ít bước hơn, không sinh phần "thinking". Tối ưu code Python của harness gần như không đổi được thời gian.
Từ bản này app hiện bảng **thời gian và tốc độ** sau mỗi lần chạy (LLM với code, token, token/s do Ollama đo), nên bạn đo được ngay khi thử một model mới.

## 2. Các lựa chọn (Ollama, lượng tử Q4)
| Model | Dung lượng | Chạy trên Kaggle T4 x2 (2 x 15 GB) | Nhận xét |
|---|---|---|---|
| `qwen2.5-coder:14b` (hiện tại) | ~9 GB | 1 GPU | Model của **mọi** kết quả đánh giá trong luận văn |
| `qwen3.5:9b` | ~7 GB | 1 GPU, nhanh hơn 14B | Nhỏ hơn: có thể nhanh hơn, chất lượng code cần đo |
| `qwen3.6:35b-a3b` (MoE, 3B tham số hoạt động) | ~23 GB | chia 2 GPU | Mỗi token chỉ tính ~3B tham số, nên có thể **nhanh hơn 14B** dù file lớn hơn; là ứng viên tốt nhất để thử |
| `qwen3.6:27b` (dense) | ~17-19 GB | chia 2 GPU | Có thể mạnh hơn nhưng **chậm hơn** 14B trên T4 |

Tên tag đã kiểm tra trên [ollama.com/library/qwen3.6/tags](https://ollama.com/library/qwen3.6/tags) (2026-12-04): `qwen3.6:35b-a3b` (23 GB),
`qwen3.6:35b-a3b-coding` (23-24 GB, bản tinh chỉnh cho viết code, **có trong thư viện chính thức** của Ollama), `qwen3.6:27b`, `qwen3.6:27b-coding` (18-19 GB).
Bỏ qua các tag MLX/nvfp4 (dành cho Apple/GPU mới) và q8_0/bf16 (30-72 GB, không vừa 2 x T4).
Notebook riêng để thử: `kaggle/ollama_kaggle_qwen36.ipynb` (mặc định `qwen3.6:35b-a3b-coding`; kiểm tra chia 2 GPU, token/s, định dạng trả lời, tiếng Việt).

## 3. Điểm kỹ thuật bắt buộc: tắt "thinking"
Qwen3.x mặc định viết một đoạn suy nghĩ dài trước khi trả lời. Với agent, như vậy sẽ (a) tốn hàng phút mỗi bước trên T4, và (b) có thể chứa khối code làm lệch parser ReAct (agent cần đúng một khối code hoặc FINAL).
Đã xử lý trong `llm.py`: với model tên bắt đầu bằng `qwen3`, `deepseek-r1`, `qwq`, `magistral`, client gửi `"think": false` (`cfg.llm_think`, mặc định False), và xóa thẻ `<think>...</think>` nếu còn sót. Với qwen2.5 thì payload **không đổi**, nên các run đã đánh giá vẫn tái lập được.

## 4. Cách làm trên Kaggle
1. Trong `kaggle/ollama_kaggle.ipynb`, ô 1: `EXTRA_MODELS = ["qwen3.6:35b-a3b"]` (hoặc `qwen3.5:9b`). Giữ `AGENT_MODEL` như cũ.
2. Chạy notebook như bình thường. Ô 4 in tốc độ **token/s** của từng model (đo phía server), rồi nạp lại model mặc định.
3. Trong app, ở thanh bên, chọn Model rồi bấm "Kiểm tra kết nối LLM" (nó kiểm tra model đã được pull chưa).
4. Mỗi lần đổi model, Ollama phải nạp lại model (`OLLAMA_MAX_LOADED_MODELS=1`), mất khoảng 0,5-2 phút ở lượt gọi đầu.
5. Giới hạn của Kaggle: 12 giờ mỗi phiên, khoảng 30 giờ GPU mỗi tuần. Pull model 23 GB mất vài phút và tốn dung lượng đĩa của phiên.

### Chạy thí nghiệm so sánh bằng một lệnh: `eval/run_model_compare.ps1`
Điều kiện: Docker Desktop đang chạy, notebook Kaggle đang chạy và đã pull model (ô 1: `EXTRA_MODELS = ["qwen3.6:35b-a3b"]`).
```powershell
$env:EDA_OLLAMA_URL = "https://xxxx.trycloudflare.com"
powershell -ExecutionPolicy Bypass -File eval\run_model_compare.ps1 -Model qwen3.6:35b-a3b -Tag q36
```
Script làm đúng các cấu hình đã đánh giá, chỉ đổi model:
- `q36-full-s42`, `q36-full-s43`, `q36-full-s44`: 36 task, cấu hình full (như `abl-full-*`), seed 42/43/44, tự chấm điểm;
- `q36-open-s42`: open mode trên 6 dataset, chỉ bật `open_guard_lite` (như `open-lite-s42`), có báo cáo HTML;
- `runs/_compare/q36-vs-qwen25/compare.md`: so với 3 run full của qwen2.5-coder:14b (pass rate, số bước, token, so cặp theo task).

Mất tunnel giữa chừng thì chạy lại đúng lệnh đó: task đã xong được bỏ qua. Thêm `-SkipOpen` nếu chỉ cần 36 task.
Thời gian: với qwen2.5-coder:14b mỗi run 36 task mất khoảng 20 phút và open mode 6 dataset khoảng 20 phút, nên cả thí nghiệm khoảng 1,5 giờ GPU cộng thời gian pull model. Model mới nhanh hay chậm hơn thì phải đo; app và log đều ghi token/s.
Sau đó, nếu muốn so cả độ đúng của báo cáo, factcheck các báo cáo open mode như `eval/OPEN_FACTCHECK_lite_s42.md`.

## 5. Khuyến nghị
- **Giữ `qwen2.5-coder:14b` làm mặc định** cho luận văn: mọi số đo (pass rate, factcheck 16%, ablation) đều làm với model này. Đổi model là đổi thí nghiệm, và các con số cũ không còn áp dụng.
- Nếu muốn nâng cấp, làm thành **một thí nghiệm so sánh riêng** (khuyến nghị `qwen3.6:35b-a3b`), bằng script ở mục 4:
  cùng bộ task, cùng seed, experiment hash tự khác nên không ghi đè run cũ; so pass rate, số bước, token/s, tổng thời gian và factcheck.
  Chỉ đổi mặc định khi model mới **tốt hơn hoặc bằng** trên cả độ đúng lẫn thời gian.
- Prompt được viết và chỉnh cho Qwen2.5; model mới có thể cần chỉnh lại (định dạng FINAL, lỗi lặp). Phải đo, không suy ra trước được.
- App hiện cảnh báo khi chọn model khác model đã đánh giá.

## Nguồn
- Thư viện Ollama: [qwen3.5](https://ollama.com/library/qwen3.5), [qwen3.6](https://ollama.com/library/qwen3.6), [qwen2.5-coder](https://ollama.com/library/qwen2.5-coder)
- Tài liệu Ollama về thinking (`think`): [docs.ollama.com/capabilities/thinking](https://docs.ollama.com/capabilities/thinking)
- Các trường thời gian của API (`eval_duration`, `prompt_eval_duration`, đơn vị nano giây): [Ollama API /api/chat](https://github.com/ollama/ollama/blob/main/docs/api.md)
