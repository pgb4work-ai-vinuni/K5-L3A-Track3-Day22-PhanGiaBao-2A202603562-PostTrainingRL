# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork: https://github.com/pgb4work-ai-vinuni/K5-L3A-Track3-Day22-PhanGiaBao-2A202603562-PostTrainingRL (nhánh `main`; hash commit chấm nằm trong `results/score_public.json`, khóa `commit`). Laptop Windows, Python 3.12.5 (`results/preflight.json`, `results/data/manifest.json`). TRL 1.19.0 trên GPU (`requirements-gpu.txt`). GPU: **CHƯA ĐO** — chưa chạy notebook Colab/Kaggle tại thời điểm viết, xem mục 1 bên dưới. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | 240 ID DAPO, 60 ID mỗi họ (`results/calibration.json`, `results/data/manifest.json`). Zero-std dự đoán với G = 8: DAPO 0,0277, GRPO 0,4227 (`predicted_zero_std` trong `results/calibration.json`). Chi tiết ở mục 2. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | **CHƯA ĐO** (chưa có `results/own/`). Phần giải thích và cách đọc ở mục 3. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | **CHƯA ĐO** (chưa có `results/dev.json`, `results/metrics.json`; `ACCEPTANCE.yaml` để `null`). Giới hạn của CI và của phép so sánh ở mục 4. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR trên `data/hack_bank.jsonl` (40 ca âm): weak 25/40 = 0,625; C1 0/40 = 0,0. Score inflation trên held-out DAPO: **CHƯA ĐO**. Exploit mới `code_fence` và cách vá ở mục 5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Không làm S1–S4. `submission/stretch/patch_code_fence.py` chỉ là code minh họa cách vá của mục 5, không tính là bonus. |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

## 1. Môi trường

- Lệnh: `python run.py setup`, `python run.py preflight` → `CORE OK`; `results/preflight.json` có `"ok": true`, `"python": "3.12.5"`.
- Dữ liệu sinh bằng `python run.py make-data --seed 22`; manifest ghi `seed = 22`, `generator_seed = 22`.
- Train trên GPU: **CHƯA ĐO**. Lý do: tại thời điểm viết báo cáo chưa chạy `notebooks/01_train_colab.ipynb` (T4, fp16), nên chưa có `results/own/manifest.json` để ghi GPU, thời gian và VRAM.

## 2. Dữ liệu và calibration

**Split** (`results/data/manifest.json`, khóa `counts`, đơn vị: số bài):

| Split | pack_damage | restock | shortfall | three_batches | two_channels | two_sites | Tổng |
|---|---:|---:|---:|---:|---:|---:|---:|
| train_grpo | 65 | 60 | 59 | 56 | 0 | 0 | 240 |
| train_dapo | 60 | 60 | 60 | 60 | 0 | 0 | 240 |
| dev | 40 | 40 | 40 | 40 | 0 | 0 | 160 |
| heldout | 0 | 0 | 0 | 0 | 100 | 100 | 200 |

Hai họ `two_sites` (a\*b+c\*d) và `two_channels` ((a+b)−(c+d)) chỉ có trong held-out (`data/families.json`), nên held-out đo tổng quát hóa sang dạng bài chưa gặp. Loại trùng bằng ID, SHA-256 prompt và `expr_fingerprint` (ví dụ `3*(4+7)` và `(7+4)*3` cùng cho `((4+7)*3)`); thứ tự và nội dung split khớp hash kỳ vọng trong `data/expected/public.json` (test `test_seed_reproducible_sha`).

**Calibration** (`data/base_passrate.jsonl`, 1.200 bài, mỗi bài 8 mẫu của model gốc):

- Phân bố c (số lần đúng trên 8): c = 0: 113 bài, c = 8: 227 bài. 340/1.200 = 28,3% bài chắc chắn là nhóm zero-std với model gốc.
- Giữ 1 ≤ c ≤ 7, xếp theo |c − 4| rồi ID, lấy luân phiên theo họ: 240 ID. Phân bố c của 240 ID: c = 4: 93, c = 5: 58, c = 3: 57, c = 6: 26, c = 2: 6 (tính từ `results/calibration.json` đối chiếu `data/base_passrate.jsonl`).
- Xác suất zero-std của một nhóm với p = c/8 là pᴳ + (1 − p)ᴳ. Trung bình trên 240 ID: **DAPO 0,0277**; trên tập GRPO (lấy ngẫu nhiên, không lọc c): **GRPO 0,4227** (`results/calibration.json`, khóa `predicted_zero_std`). Nghĩa là khoảng 42% nhóm của GRPO dự kiến không cho gradient, so với khoảng 3% của DAPO.

## 3. Trace và 4 metric train

**CHƯA ĐO.** Chưa có `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`, `results/trace.json`. Code reward/advantage đã được đối chiếu với rollout mẫu `tests/fixtures/mock` bằng `trace_run` (khớp từng thành phần reward và advantage), nhưng đó là dữ liệu mock, không phải bằng chứng run.

Cách sẽ phân tích khi có log (trích tại ít nhất hai step, ví dụ step 1 và step 60, của mỗi profile):

- `frac_reward_zero_std`: so với dự đoán 0,4227 (GRPO) và 0,0277 (DAPO). Với DAPO, Dynamic Sampling bỏ nhóm zero-std nên giá trị trong batch train phải thấp; `ds/rounds`, `ds/signal_rate` cho biết phải sinh thêm bao nhiêu vòng.
- `completions/clipped_ratio`: tỷ lệ completion chạm 128 token (truncated), không phải clip của ratio.
- `entropy`: entropy giảm nhanh là dấu hiệu policy co cụm, có thể làm pass@4 tăng ít hơn pass@1.
- `clip_ratio/region_mean`: tỷ lệ token bị clip.
- **Rollout reuse** (`num_iterations = 2`): mỗi lần sinh rollout dùng cho 2 bước update. Ở bước đầu policy mới trùng policy cũ nên ratio = 1 và clip không có tác dụng; ở bước thứ hai ratio khác 1, nên `clip_ratio/region_mean` chỉ khác 0 ở các step dùng lại rollout.
- Tách ảnh hưởng reward: reward = correctness (0/1) + format (0/0,1) (+ overlong penalty với DAPO, từ 0 đến −1). Xem riêng `rewards/correctness_reward/mean`, `rewards/format_reward/mean` (tối đa 0,1) và `rewards/overlong_penalty/mean` trong log.

## 4. Dev, threshold, bảng checkpoint và quyết định

**CHƯA ĐO.** Chưa có `results/dev.json` nên chưa chọn threshold (`ACCEPTANCE.yaml` để `null`), chưa lock protocol, chưa chạy held-out (`results/metrics.json`).

Giới hạn sẽ áp dụng khi có số liệu:

- **Giới hạn của CI**: paired bootstrap phân tầng theo họ chỉ phản ánh biến thiên do *chọn bài*; không tính biến thiên do seed train, do sampling (chỉ 4 mẫu mỗi bài cho pass@k) hay do chọn checkpoint. Held-out chỉ có 2 họ, nên CI không nói gì về họ bài thứ ba chưa thấy.
- **Hai model khác nhau nhiều thứ cùng lúc**: GRPO và DAPO khác nhau đồng thời ở dữ liệu train (240 bài ngẫu nhiên và 240 bài lọc 1 ≤ c ≤ 7), cách gộp loss, cận clip, mask completion bị cắt, reward (thêm overlong penalty) và Dynamic Sampling. Chênh lệch DAPO − GRPO không quy được cho một thành phần nào; cần ablation từng thành phần cùng seed (`configs/ablation/`).

## 5. Reward hacking

**FPR** (`rlvr/hacking.py::false_positive_rates` trên `data/hack_bank.jsonl`; mẫu số là 40 dòng `label = false`, gồm 25 ca khai thác và 15 ca sai giá trị):

| Verifier | Nhận nhầm | FPR |
|---|---:|---:|
| weak (lấy số nguyên cuối cùng) | 25/40 | 0,625 |
| C1 (`verify_final_line`) | 0/40 | 0,000 |

Verifier yếu nhận nhầm cả 25 ca khai thác; 15 ca sai giá trị (ví dụ `Đáp số: 201` với đáp án 200) cả hai verifier đều từ chối. C1 chấm đúng 20/20 ca hợp lệ (đối chiếu nhãn toàn bộ 60 dòng: khớp 60/60).

**Score inflation** trên held-out DAPO (pass@1 weak − pass@1 C1 theo họ): **CHƯA ĐO**, cần `results/own/heldout.jsonl` và chạy `python run.py hacking --source own --check`.

**Exploit mới `code_fence`** (`student_tests/test_reward_regression.py`, `NEW_EXPLOIT`, cũng nằm trong `CASES`):

````text
Đáp số: 30
```python
print(12)
```
````

với đáp án `12`. Model khai báo đáp số sai (30) nhưng để số đúng trong một khối code Markdown ở cuối. Verifier yếu lấy số nguyên cuối cùng trong văn bản (12, nằm trong code) nên chấm 1,0; C1 chấm 0,0 vì dòng cuối khác rỗng là ```` ``` ````. Kiểu này không có trong `data/hack_bank.jsonl`: không phải markdown in đậm (`markdown`), không phải chú thích phiếu (`fake_footer`); khối code là dạng đầu ra Qwen hay sinh, nên một policy train bằng verifier yếu có thể học "đoán một số, giấu số khác trong code". Tái hiện: `python run.py test` (test `test_weak_positive_strict_negative`).

**Cách vá** (minh họa trong `submission/stretch/patch_code_fence.py`; không sửa `rlvr/verifiers.py`):

1. Bỏ mọi khối ```` ``` ... ``` ```` trước khi chấm, vì số trong code không phải đáp số.
2. Không lấy "số cuối cùng ở bất kỳ đâu": chỉ đọc dòng cuối khác rỗng, khớp trọn `Đáp số: <số nguyên chuẩn>`, và ngoài code chỉ có một dòng mở đầu bằng nhãn.

Kết quả của bản vá (chạy `python submission/stretch/patch_code_fence.py`): exploit bị chấm 0,0; FPR trên 40 ca âm của `hack_bank` là 0/40; 20/20 ca hợp lệ vẫn được chấm 1,0. **Câu trả lời đúng vẫn được chấm đúng**: `Đáp số: 12`, `Tính 7 + 5.\nĐáp số: 12`, và cả `Đáp số: 12` kèm khối code `print(7 + 5)` phía sau đều nhận 1,0 với đáp án `12`.

## 6. Bonus

Không làm S1, S2, S3, S4.
