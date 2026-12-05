# EDA Agent: ReAct + Code Interpreter + Visualization

Agent tự động phân tích dữ liệu (EDA): viết code Python, chạy thật trong sandbox, đọc kết quả, tự sửa lỗi,
vẽ biểu đồ và viết báo cáo tiếng Việt, cho dữ liệu csv / tsv / txt / xlsx / json / jsonl / parquet.
LLM: **Qwen2.5-Coder 14B** qua Ollama (chạy trên GPU Kaggle); vòng lặp **ReAct tự viết** (không dùng AgentExecutor).

> Trạng thái: hoàn thành agent, bộ đánh giá, ablation, so sánh với ChatGPT, app demo. Còn lại: báo cáo luận văn,
> slide, video demo. Mọi con số dưới đây là **kết quả trên bộ task phát triển** (xem "Giới hạn").

## Kết quả chính

Model `qwen2.5-coder:14b`, temperature 0.1, sandbox Docker, 3 seed (42/43/44). Chi tiết: [eval/SUMMARY.md](eval/SUMMARY.md).

| Chỉ số | Cấu hình cuối (full) | Chỉ tiêu đề ra |
|---|---|---|
| K1: task hoàn thành (checker tự động, 36 task) | **85,2% ± 4,2** (92/108 lượt; 80,6–88,9% theo seed) | ≥ 80% |
| K2: lỗi code được tự sửa | 100% (14/14), mẫu rất nhỏ | ≥ 70% |

Ablation (net trên 3 seed, ngưỡng nhiễu ±4 pass):
- **Pre-profiling** (đưa hồ sơ dữ liệu vào prompt): **+11 pass**, là thành phần có tác dụng rõ nhất.
- **Reflexion**: không đo được tác dụng trên bộ task này (lesson hiếm khi vào prompt).
- Hai bản sửa thử thêm (F1 tự kiểm tra trước FINAL, F2F3 nhắc kiểu `answer` + lấy mẫu lại khi lặp code) đều
  **bị loại** theo luật đăng ký trước (net 0).
- Lỗi còn lại: G4_03, G6_02, G6_03 luôn sai (vi phạm định nghĩa của đề, mất dữ liệu khi đổi kiểu);
  G2_06, G4_02, G4_04, G5_02 không ổn định.

**So với ChatGPT Code Interpreter** ([eval/chatgpt_compare.md](eval/chatgpt_compare.md); 12 task đăng ký trước):

| | Kết quả | Khoảng tin cậy 95% |
|---|---|---|
| ChatGPT (`gpt-6-thinking` theo bản export, 1 lần mỗi task) | 12/12 = 100% | 76–100% |
| Agent, cấu hình full (3 seed) | 34/36 = 94,4% | 82–98% |

- Agent chỉ sai ở G4_02 (đúng 1/3). Hai khoảng tin cậy chồng lên nhau: mẫu nhỏ, chênh 1–2 task là nhiễu.
- 5 task khó (chọn **sau** khi thấy agent sai): ChatGPT đúng cả 5; phần này chỉ để phân tích lỗi, không gộp vào tỉ lệ.
- Lệch protocol cần ghi rõ: Memory của ChatGPT đang bật; bản export không có code ChatGPT đã chạy (không đếm được lỗi);
  ở G1_02 agent có lợi thế vì pre-profiling liệt kê các sheet.

**Báo cáo tự viết (open mode)** ([eval/OPEN_FACTCHECK_lite_s42.md](eval/OPEN_FACTCHECK_lite_s42.md)): đối chiếu từng khẳng định với dữ liệu,
cấu hình demo có **16% khẳng định sai hoặc bịa** (7/43; bản trước khi sửa: 36%), 5/6 dataset có báo cáo hoàn chỉnh.
Điểm do LLM chấm (ChatGPT, Qwen) **không** phản ánh độ đúng: judge thưởng cho báo cáo dài ([eval/judge_findings.md](eval/judge_findings.md)).
Vì vậy app luôn hiện cảnh báo, và báo cáo luôn kèm phụ lục số liệu tính tự động.

## Thay đổi so với đề gốc

| Đề gốc | Dự án dùng | Lý do |
|---|---|---|
| Sandbox E2B (trả phí) | **Docker** local (Docker Desktop + WSL2); dự phòng **subprocess có timeout** | Miễn phí; cách ly mạng, RAM, CPU, ghi file. Kết quả eval luôn ghi `sandbox=docker\|subprocess`; chế độ subprocess không cách ly. |
| LLM chạy cùng máy | Qwen2.5-Coder 14B chạy trên **Kaggle GPU**, máy local gọi qua tunnel Cloudflare | GTX 1650 4GB không chạy được 14B |
| LangChain Python REPL tool | Tool `python_repl` **tự bọc bằng `@tool`** (langchain-core, đã pin) gọi vào sandbox | `PythonREPLTool` của langchain_experimental chạy code ngay trên máy host, không an toàn |

## Cách hoạt động

- **Chế độ task** (dùng để đánh giá): câu hỏi + file → vòng ReAct (suy nghĩ → một khối code → chạy trong sandbox →
  quan sát) → `answer` được checker chấm tự động. Trước vòng lặp có **pre-profiling** (kiểu cột, thiếu, trùng, sheet).
  Lỗi code: agent nhận traceback rút gọn + gợi ý theo loại lỗi, tối đa 3 lần sửa liên tiếp (reflexion từ lỗi thứ 2).
- **Open mode** (dùng cho app): chỉ có file. Pha 1 là vòng ReAct EDA (tối đa 20 bước; trong app, FINAL bị từ chối
  tới 3 lần nếu chưa có 2 biểu đồ); pha 2 là **một** lượt gọi LLM viết báo cáo 7 mục, chỉ từ output đã thực sự chạy
  (không chạy thêm code). Phân tích chưa xong thì chỉ ra thông báo "chưa hoàn tất", không viết báo cáo.

## Cài đặt (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
docker build -t eda-sandbox:1.1 -f sandbox/Dockerfile .
docker build -t eda-sandbox:1.1-stats -f sandbox/Dockerfile.demo .    # chỉ cho app demo
.\.venv\Scripts\python.exe datasets\fetch_real.py --verify
.\.venv\Scripts\python.exe -m pytest -rs
```

- `requirements-lock.txt` cố định **mọi** gói (kể cả gián tiếp như pydantic). `requirements.txt` +
  `sandbox/requirements-sandbox.txt` là các pin trực tiếp; image được build với lock làm constraints.
- `eda-sandbox:1.1-stats` = image 1.1 + `statsmodels` (`sandbox/requirements-sandbox-demo.txt`), chỉ app dùng
  (cho `trendline="ols"` của plotly). Chưa build thì app dùng 1.1. Mọi kết quả đánh giá dùng `eda-sandbox:1.1`.
- Bộ task (`eval/tasks.json`) và dữ liệu (`datasets/`) đã **đóng băng**: không chạy lại `make_datasets.py`.
- Các file requirements phải giữ ASCII (pip trên Windows đọc bằng cp1252).

## LLM trên Kaggle

1. Mở `kaggle/ollama_kaggle.ipynb` trên Kaggle (GPU T4 x2, Internet ON), chạy từ trên xuống, để ô cuối chạy.
   Ô 4 in tốc độ sinh (token/s) của model.
2. Trên máy local:
   ```powershell
   $env:EDA_OLLAMA_URL = "https://<url>.trycloudflare.com"
   .\.venv\Scripts\python.exe kaggle\health_check.py --judge
   ```
3. URL tunnel là công khai khi tunnel chạy: không chia sẻ, tắt session khi xong. URL đổi mỗi lần chạy lại notebook.

## App demo

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

- **Thanh bên:** URL Ollama (dán URL tunnel), kiểm tra kết nối, chọn model, số bước tối đa, timeout mỗi lần chạy code,
  giới hạn thời gian của pha 1.
- **Dữ liệu:** chọn thư mục (mặc định `demo_data/`, 7 chủ đề, 11 file) hoặc tải một file lên; xem trước dòng đầu,
  thông tin cột (kiểu, thiếu, số giá trị khác nhau) và thống kê cột số.
- **Yêu cầu phân tích** (tuỳ chọn): agent vẫn làm EDA tổng quát rồi trả lời thêm yêu cầu ở mục 7 của báo cáo.
- **Hỏi nhanh** (chọn ở "Chế độ"): một câu hỏi trên một file, agent viết code tính ra câu trả lời ngắn (biến `answer`,
  hiện thành bảng nếu là danh sách bản ghi), không viết báo cáo. Dùng đúng vòng agent đã đánh giá (`agent.run_spec`,
  như `agent.py --file --question`), không bật các chế độ demo; mỗi câu hỏi một sandbox mới, chưa nhớ câu trước.
  Run lưu ở `runs/ask-*`.
- **Trò chuyện** (chọn ở "Chế độ", hoặc nút "Hỏi tiếp trong Trò chuyện" dưới báo cáo / câu hỏi nhanh): nhiều câu
  hỏi trên CÙNG một phiên Python (một container), câu sau dùng lại biến của câu trước (ví dụ `df_clean`). Mỗi câu chạy
  vòng agent như cũ, tối đa `chat_max_steps` = 6 bước; chỉ nội dung câu hỏi khác: các câu trước kèm câu trả lời rút gọn
  và danh sách biến đang có (`prompts.chat_question`), không gửi lại toàn bộ lịch sử. Báo cáo / câu hỏi nhanh trước đó
  của cùng file được đưa vào làm ngữ cảnh (biến của chúng không còn). Biểu đồ hiện ngay trong khung chat, file CSV
  agent xuất có xem trước và nút tải; số trong câu trả lời không khớp số nào code đã in thì được tô vàng.
  Agent chạy ở thread nền: nút **Dừng** dừng agent ở lượt gọi LLM kế tiếp, tắt code đang chạy và container (phiên
  kết thúc, biến mất). Phiên rảnh quá `chat_idle_minutes` = 15 phút tự đóng. Cờ `chat_mode` mặc định tắt, chỉ app bật;
  chế độ này **chưa được đánh giá**. Log từng câu: `runs/chat-*/logs/turnNN.jsonl`.
  Nút Dừng có hiệu lực cả khi LLM đang trả lời (không chờ hết lượt gọi). DataFrame mới tạo hoặc bị đổi trong câu đó hiện
  thành bảng (tối đa 2 bảng, 50 dòng x 30 cột). Có nút tải notebook `.ipynb` của cả cuộc trò chuyện (mỗi câu một mục).
- **Phân tích chung nhiều file** (ô tick, hiện khi chọn từ 2 file trong cùng thư mục; cờ `multi_file`, mặc định tắt):
  chọn một file chính; agent được biết đường dẫn trong sandbox và hồ sơ ngắn (`multi_file_profile_chars` = 1200 ký tự)
  của tối đa `multi_file_max` = 5 file còn lại, tự nạp và nối khi cần (prompt yêu cầu tìm cột khoá và in số dòng trước /
  sau khi nối). Dùng được ở cả ba chế độ; báo cáo chạy MỘT lần trên file chính thay vì mỗi file một báo cáo. Đã chạy
  thử với Qwen 3.6 (Docker) trên `sales.csv` + một bảng chỉ tiêu theo vùng tự tạo: số dòng không khớp và % đạt chỉ tiêu
  khớp pandas ở cả ba chế độ. **Chưa được đánh giá.**
- **Duyệt kế hoạch trước khi chạy** (ô tick ở chế độ Báo cáo; cờ `plan_review`, mặc định tắt): một lượt gọi LLM, không
  chạy code (`open_mode.propose_plan`), đề xuất 3-5 bước bằng tiếng Việt; người dùng sửa trong ô văn bản rồi mới bấm
  Phân tích (nút bị khoá khi kế hoạch trống). Kế hoạch được gửi cho agent như một phần yêu cầu của người dùng
  (`prompts.PLAN_REQUEST_VI`). Agent không bị ép theo đúng từng bước. **Chưa được đánh giá.**
- **File agent đã tạo:** mọi file trong `/output` của sandbox (biểu đồ `.html`, file agent xuất như `clean.csv`) có nút
  tải, ở cả hai chế độ.
- **Trong lúc chạy:** tiến độ từng bước (thời gian LLM, token, token/s, thời gian chạy code).
- **Kết quả:** báo cáo HTML (biểu đồ Plotly, phụ lục số liệu tự tính), tải HTML/Markdown, bảng thời gian và tốc độ.
- **Code agent đã chạy:** xem lại từng bước code (kèm output) và tải về dạng notebook `.ipynb`. Bước lỗi thành ghi chú;
  đường dẫn trong sandbox (`/data`, `/tmp`, `/output`) được đổi sang thư mục trên máy. Đã chạy lại hết các ô cho một run
  CSV và một run XLSX (Docker, Qwen 3.6): output khớp log.
- App bật các chế độ chỉ dùng cho demo (`open_guard_lite`, `error_hint_v2`, `report_writer_v2`, `open_guard_v2`,
  `data_guard`); chúng được thiết kế sau khi thấy lỗi và đăng ký ở [eval/open_hint_registration.md](eval/open_hint_registration.md).
  `data_guard`: sau mỗi bước code, sandbox tự báo cột bị phá khi đổi kiểu (mất phần lớn giá trị, hoặc cột chữ thành
  một giá trị duy nhất); agent nhận cảnh báo trong observation. Chưa đo trên Kaggle.
- Dữ liệu lạ: phần đọc file được kiểm tra trên 26 file khó ([eval/ROBUSTNESS.md](eval/ROBUSTNESS.md)); phần phân tích
  do LLM quyết định nên không đảm bảo được.

## Chạy đánh giá

```powershell
.\.venv\Scripts\python.exe eval\run_eval.py --run-id my-run --score           # 36 task, tiếp tục được nếu mất tunnel
.\.venv\Scripts\python.exe eval\compare.py run-a-s42 run-a-s43 run-b-s42 --out my-compare
.\.venv\Scripts\python.exe open_mode.py --run-id my-open --file synthetic/sales.csv
.\.venv\Scripts\python.exe report.py --run abl-full-v1                         # báo cáo HTML từ một run
.\.venv\Scripts\python.exe eval\score_chatgpt.py                               # so sánh ChatGPT
```

## Model mới hơn (Qwen3.5 / Qwen3.6)

Hỗ trợ sẵn: chọn model trong app, client tự tắt "thinking" của Qwen3.x, notebook có `EXTRA_MODELS`.
Mặc định vẫn là `qwen2.5-coder:14b` vì mọi kết quả ở trên đo với model này; đổi model là một thí nghiệm riêng:

```powershell
powershell -ExecutionPolicy Bypass -File eval\run_model_compare.ps1 -Model qwen3.6:35b-a3b -Tag q36
```

Hướng dẫn và khuyến nghị: [eval/MODEL_UPGRADE.md](eval/MODEL_UPGRADE.md). **Chưa có kết quả đo với Qwen3.x.**

## Ghi chú thiết kế ảnh hưởng tới cách đọc kết quả

- **Sheet Excel mặc định.** Chỉ có một `load_data()`. Khi không truyền `sheet=`: UI và báo cáo đọc sheet
  **lớn nhất**; sandbox của agent (mọi cấu hình eval) đọc sheet **đầu tiên**, giống `pd.read_excel`, và không trả
  danh sách sheet. Vì vậy gợi ý về sheet chỉ đến từ **pre-profiling** (dòng `SHEETS:` liệt kê mọi sheet).
  Ở cấu hình **baseline** (profiling tắt) agent **không nhận gợi ý sheet nào** từ `load_data` hay profiling.
  Lợi thế của agent ở **G1_02** (và các task trên file Excel nhiều sheet), so với baseline hay với ChatGPT,
  đến từ pre-profiling. Kiểm chứng: `tests/test_sandbox.py::test_sandbox_load_data_gives_no_sheet_hint`.
- **JSON giữ kiểu thô**: `load_data` đọc JSON bằng `json.load` + DataFrame; `pd.read_json` sẽ âm thầm đổi tuổi
  lưu dạng chuỗi `"34"` thành số và xóa mất bẫy dữ liệu.
- **pandas 2.2.3** (không phải 3.x): pandas 3 đổi kiểu chuỗi mặc định và copy-on-write; Qwen2.5-Coder được
  huấn luyện chủ yếu trên code pandas 2.x. Image Docker, venv và bộ sinh ground truth dùng cùng phiên bản.

## Giới hạn

1. **Không có tập kiểm tra tách riêng**: cùng 36 task được dùng để phân tích lỗi và chọn cấu hình, nên K1 có thể
   lạc quan so với task mới.
2. Task, dữ liệu tổng hợp (cùng các bẫy cài sẵn) và checker do cùng một người viết.
3. Mẫu nhỏ: 3 seed mỗi cấu hình, ChatGPT 1 lần mỗi task, K2 chỉ có 14 lỗi; chênh dưới ±4 pass là nhiễu.
4. Báo cáo của open mode vẫn có khoảng 16% khẳng định sai hoặc bịa và bỏ sót nhiều bẫy dữ liệu.
5. LLM chạy qua tunnel công khai trên Kaggle (12 giờ mỗi phiên); kết quả giữa các phiên có nhiễu nhỏ.

## Cấu hình

Mọi cấu hình nằm trong `config.py`; ghi đè bằng biến môi trường `EDA_<TÊN>` (ví dụ `EDA_SANDBOX_MODE=subprocess`
cho chế độ dự phòng chạy toàn bộ trên Kaggle, `EDA_MODEL=qwen3.6:35b-a3b`). Mỗi run ghi `experiment_hash` để
không trộn kết quả của các cấu hình khác nhau.

## Cấu trúc

```
config.py      cấu hình duy nhất (EDA_* ghi đè)
llm.py         client Ollama: streaming, retry, đo token/s, tắt thinking cho Qwen3.x
data.py        load_data (csv/tsv/txt/xlsx/json/jsonl/parquet), profiling, xem trước
agent.py       vòng ReAct tự viết, reflexion, chặn lặp code, log JSONL
prompts.py     mọi prompt
open_mode.py   open mode: pha 1 EDA, pha 2 viết báo cáo, kiểm tra con số có nguồn
report.py      báo cáo HTML (biểu đồ, phụ lục tự tính)
app.py         app Streamlit
sandbox/       base, docker_sandbox, subprocess_sandbox, worker, tool (@tool python_repl), Dockerfile
kaggle/        ollama_kaggle.ipynb, health_check.py
datasets/      make_datasets.py, fetch_real.py, synthetic/, real/, ground_truth.json (đóng băng)
demo_data/     bản sao dữ liệu theo chủ đề cho app
eval/          tasks.json, checkers.py, run_eval.py, score.py, compare.py, judge.py, score_chatgpt.py,
               run_model_compare.ps1, các kết quả (*.md, *.json), chatgpt_results.xlsx
tests/         pytest cho từng module
SPEC_GD0.md    đặc tả và các quyết định đã chốt
```
