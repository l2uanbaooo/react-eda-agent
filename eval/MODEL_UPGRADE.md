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

Tên tag chính xác có thể thay đổi: kiểm tra trên trang thư viện Ollama trước khi pull. Các biến thể "coder" của Qwen3.6 do bên thứ ba đăng chưa được kiểm chứng, nên không dùng.

## 3. Điểm kỹ thuật bắt buộc: tắt "thinking"
Qwen3.x mặc định viết một đoạn suy nghĩ dài trước khi trả lời. Với agent, như vậy sẽ (a) tốn hàng phút mỗi bước trên T4, và (b) có thể chứa khối code làm lệch parser ReAct (agent cần đúng một khối code hoặc FINAL).
Đã xử lý trong `llm.py`: với model tên bắt đầu bằng `qwen3`, `deepseek-r1`, `qwq`, `magistral`, client gửi `"think": false` (`cfg.llm_think`, mặc định False), và xóa thẻ `<think>...</think>` nếu còn sót. Với qwen2.5 thì payload **không đổi**, nên các run đã đánh giá vẫn tái lập được.

## 4. Cách làm trên Kaggle
1. Trong `kaggle/ollama_kaggle.ipynb`, ô 1: `EXTRA_MODELS = ["qwen3.6:35b-a3b"]` (hoặc `qwen3.5:9b`). Giữ `AGENT_MODEL` như cũ.
2. Chạy notebook như bình thường. Ô 4 in tốc độ **token/s** của từng model (đo phía server), rồi nạp lại model mặc định.
3. Trong app, ở thanh bên, chọn Model rồi bấm "Kiểm tra kết nối LLM" (nó kiểm tra model đã được pull chưa).
4. Mỗi lần đổi model, Ollama phải nạp lại model (`OLLAMA_MAX_LOADED_MODELS=1`), mất khoảng 0,5-2 phút ở lượt gọi đầu.
5. Giới hạn của Kaggle: 12 giờ mỗi phiên, khoảng 30 giờ GPU mỗi tuần. Pull model 23 GB mất vài phút và tốn dung lượng đĩa của phiên.

## 5. Khuyến nghị
- **Giữ `qwen2.5-coder:14b` làm mặc định** cho luận văn: mọi số đo (pass rate, factcheck 16%, ablation) đều làm với model này. Đổi model là đổi thí nghiệm, và các con số cũ không còn áp dụng.
- Nếu muốn nâng cấp, làm thành **một thí nghiệm so sánh riêng** (khuyến nghị `qwen3.6:35b-a3b`):
  chạy cùng bộ task với cùng seed (`eval/run_eval.py`, `EDA_MODEL=qwen3.6:35b-a3b`; experiment hash tự khác nên không ghi đè run cũ), cộng thêm open mode trên 6 dataset, rồi so pass rate, số bước, token/s, tổng thời gian và factcheck.
  Chỉ đổi mặc định khi model mới **tốt hơn hoặc bằng** trên cả độ đúng lẫn thời gian.
- Prompt được viết và chỉnh cho Qwen2.5; model mới có thể cần chỉnh lại (định dạng FINAL, lỗi lặp). Phải đo, không suy ra trước được.
- App hiện cảnh báo khi chọn model khác model đã đánh giá.

## Nguồn
- Thư viện Ollama: [qwen3.5](https://ollama.com/library/qwen3.5), [qwen3.6](https://ollama.com/library/qwen3.6), [qwen2.5-coder](https://ollama.com/library/qwen2.5-coder)
- Tài liệu Ollama về thinking (`think`): [docs.ollama.com/capabilities/thinking](https://docs.ollama.com/capabilities/thinking)
- Các trường thời gian của API (`eval_duration`, `prompt_eval_duration`, đơn vị nano giây): [Ollama API /api/chat](https://github.com/ollama/ollama/blob/main/docs/api.md)
