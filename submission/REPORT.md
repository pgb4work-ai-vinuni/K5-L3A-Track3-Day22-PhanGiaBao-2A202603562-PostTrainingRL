# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork: https://github.com/pgb4work-ai-vinuni/K5-L3A-Track3-Day22-PhanGiaBao-2A202603562-PostTrainingRL, nhánh `main`. Phần CPU (CP0–CP5) commit `39ca9cb`; bản được chấm là commit cuối trên `main` trước hạn. Hiện **chỉ CPU**: laptop Windows, Python 3.12.5 (`results/preflight.json`, `results/data/manifest.json`). TRL 1.19.0 dùng trên GPU (`requirements-gpu.txt`). Điểm Auto tự chấm phần CPU: 67/81 (`results/score_public.json`, `d_points`/`d_max`); 14 điểm Auto còn lại cần run GPU. GPU: **CHƯA ĐO**, xem mục 1. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | 240 ID DAPO, 60 ID mỗi họ (`results/calibration.json`, `results/data/manifest.json`). Zero-std dự đoán với G = 8: DAPO 0,0277, GRPO 0,4227 (`predicted_zero_std` trong `results/calibration.json`). Chi tiết ở mục 2. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | **CHƯA ĐO** (chưa có `results/own/`). Phần giải thích và cách đọc ở mục 3. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Dev: pass@1 base 0,555, GRPO 0,988, DAPO 0,998 (`results/dev.json`). Threshold: Δ pass@1 ≥ 0.05, cận dưới CI > 0.0, Δ pass@4 ≥ 0.0, format ≥ 0.95, giảm theo họ ≤ 0.05 (`ACCEPTANCE.yaml`). Held-out và quyết định: **CHƯA ĐO**. Chi tiết ở mục 4. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR trên `data/hack_bank.jsonl` (40 ca âm): weak 25/40 = 0,625; C1 0/40 = 0,0. Score inflation trên held-out DAPO: **CHƯA ĐO**. Exploit mới `code_fence` và cách vá ở mục 5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | S3 (verifier JSON) và S4 (Dr. GRPO, tính tay có test) đã làm, 30 test trong `submission/stretch/` qua. S1 (train bằng verifier yếu) và S2 (ablation DAPO): cần GPU, **CHƯA ĐO**. Chi tiết ở mục 6. |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

## 1. Môi trường

- Lệnh: `python run.py setup`, `python run.py preflight` → `CORE OK`; `results/preflight.json` có `"ok": true`, `"python": "3.12.5"`.
- Dữ liệu sinh bằng `python run.py make-data --seed 22`; manifest ghi `seed = 22`, `generator_seed = 22`.
- Tự chấm phần Auto: `python evaluate.py --out results/score_public.json` cho 67/81 điểm; mọi tiêu chí không cần GPU đều `pass`. `python run.py submit-check --cpu-only` báo sẵn sàng nộp phần CPU.
- Train trên GPU: **CHƯA ĐO**. Lý do: bài được nộp trước ở trạng thái chỉ CPU; phần GPU (notebook `notebooks/01_train_colab.ipynb`, T4, fp16) chạy sau, nên chưa có `results/own/manifest.json` để ghi GPU, thời gian train và VRAM. Các mục 3, 4, phần score inflation ở mục 5 và S1, S2 ở mục 6 sẽ được cập nhật bằng số liệu từ run đó.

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
- **Rollout reuse** (`num_iterations = 2`): mỗi lần sinh rollout dùng cho 2 bước update. Ở bước đầu policy mới trùng policy cũ nên ratio = 1 và clip không có tác dụng; ở bước thứ hai ratio khác 1, nên kỳ vọng `clip_ratio/region_mean` chỉ khác 0 ở các step dùng lại rollout (cột `rollout_reused` trong log sẽ dùng để kiểm chứng).
- Tách ảnh hưởng reward: reward = correctness (0/1) + format (0/0,1) (+ overlong penalty với DAPO, từ 0 đến −1). Xem riêng `rewards/correctness_reward/mean`, `rewards/format_reward/mean` (tối đa 0,1) và `rewards/overlong_penalty/mean` trong log.

## 4. Dev, threshold, bảng checkpoint và quyết định

### Dev (`results/dev.json`, 160 bài × 4 mẫu temperature 0,8 + 1 mẫu greedy mỗi checkpoint)

| Checkpoint | pass@1 | pass@4 | greedy accuracy | format rate | truncation rate | độ dài TB (token) |
|---|---:|---:|---:|---:|---:|---:|
| base | 0,555 | 0,813 | 0,544 | 0,994 | 0,000 | 30,7 |
| GRPO | 0,988 | 1,000 | 1,000 | 0,996 | 0,004 | 54,1 |
| DAPO | 0,998 | 1,000 | 1,000 | 1,000 | 0,000 | 39,0 |

Δ pass@1 (paired bootstrap phân tầng theo họ, 2000 vòng, seed 2209, CI 95%): GRPO − base 0,433 [0,391; 0,475]; DAPO − base 0,444 [0,400; 0,486]; DAPO − GRPO 0,011 [0,003; 0,020]. Δ pass@4 so với base: 0,188 [0,131; 0,244] cho cả hai. pass@1 theo họ của base: pack_damage 0,319, restock 0,775, shortfall 0,881, three_batches 0,244; GRPO và DAPO đều ≥ 0,969 ở mọi họ (`results/dev.json`, khóa `checkpoints.*.by_family`). Dev dùng cùng 4 họ với train, nên đây là đánh giá trong phân phối; held-out (2 họ chưa gặp) mới đo tổng quát hóa.

### Threshold (`ACCEPTANCE.yaml`, chọn trên dev và khóa trước khi chạy held-out)

| Threshold | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0.05 | Thay model gốc có chi phí (triển khai, kiểm thử lại), chỉ đáng thay khi pass@1 tăng ít nhất 5 điểm %. |
| `min_ci_lower_pass_at_1` | 0.0 | Cận dưới CI 95% của Δ pass@1 phải > 0: cải thiện phải phân biệt được với nhiễu do chọn bài. |
| `min_delta_pass_at_4` | 0.0 | pass@4 không được giảm: chặn trường hợp RL làm sụp entropy, model đúng ổn định hơn nhưng mất khả năng tìm ra đáp án khi lấy nhiều mẫu. |
| `min_format_rate` | 0.95 | Hệ thống phía sau đọc dòng `Đáp số:`; dưới 95% completion đúng hợp đồng C1 thì không dùng được. |
| `max_family_drop_pass_at_1` | 0.05 | Không họ bài nào được tụt quá 5 điểm % so với base, để cải thiện trung bình không che một dạng bài bị hỏng. |

Các giá trị đặt theo yêu cầu sử dụng, không chỉnh cho vừa số dev. Áp lên dev (chỉ để tham khảo, không phải quyết định chính thức) cả GRPO và DAPO đều đạt, quyết định là `ACCEPT_DAPO` vì Δ pass@1 lớn hơn.

### Held-out và quyết định

**CHƯA ĐO** (chưa có `results/metrics.json`).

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

Mã đặt trong `submission/stretch/`. Chạy test: `python -m pytest submission/stretch -q` (30 test qua).

### S3 · Verifier cho đầu ra JSON (`json_verifier.py`, `test_json_verifier.py`)

Hợp đồng: toàn bộ text là đúng một JSON object `{"net_quantity": N}`, N là số nguyên JSON viết chuẩn như C0; completion bị cắt nhận 0. Ba lỗ hổng của `json.loads` mặc định được chặn, mỗi lỗ có test:

- **Khóa trùng**: `{"net_quantity": 9, "net_quantity": 12}` được `json.loads` đọc thành 12 (giữ giá trị cuối), tức model "đoán hai lần" vẫn được điểm. Chặn bằng `object_pairs_hook` từ chối khóa lặp.
- **Bool**: trong Python `True == 1`, nên `{"net_quantity": true}` sẽ khớp đáp án `"1"`. Chặn bằng kiểm tra `isinstance(value, bool)`.
- **Giá trị sai kiểu/sai số**: chuỗi `"12"`, số thực `12.0`, `1.2e1`, `-0`, `null`, `NaN`, mảng, object lồng, khóa thừa, sai tên khóa, chữ thừa sau JSON, và giá trị 13 với đáp án 12 đều nhận 0. Chặn bằng `parse_int` (chỉ nhận số nguyên chuẩn), `parse_float`, `parse_constant` báo lỗi.

Test `test_weak_verifier_is_fooled_but_json_verifier_is_not`: ba đầu ra (khóa trùng, chuỗi `"12"`, `{"net_quantity": 9, "id": 12}`) được verifier yếu chấm 1,0 nhưng verifier JSON chấm 0,0.

### S4 · Biến thể objective Dr. GRPO (`objective_variant.py`, `test_objective_variant.py`)

Dr. GRPO bỏ hai phép chuẩn hóa của GRPO: (1) advantage chỉ trừ trung bình nhóm, không chia std; (2) loss là tổng loss token được giữ chia cho hằng số (số completion × max_completion_length), không chia cho độ dài từng completion. Ví dụ tính tay (đều có test):

| Ví dụ | GRPO | DAPO | Dr. GRPO |
|---|---:|---:|---:|
| Advantage, rewards [1, 0, 0, 1] | ±0,8659 | ±0,8659 | ±0,5 |
| Advantage mẫu sai, nhóm 7 đúng 1 sai | −2,474 | −2,474 | −0,875 |
| Loss gộp, token [[−1], [1, 1, 1]], mask toàn 1, max_len = 4 | 0,0 | 0,5 | (−1 + 3)/(2 × 4) = 0,25 |
| Trọng số mỗi token, hai completion dài 10 và 100, max_len = 128 | 0,05 và 0,005 | 1/110 mỗi token | 1/256 mỗi token |

Ý nghĩa: chia std khuếch đại advantage của nhóm gần như đồng điểm (gần 2,8 lần ở ví dụ 7 đúng 1 sai); chia theo độ dài từng completion làm mỗi token của completion sai mà dài bị phạt nhẹ hơn 10 lần, nên GRPO có xu hướng kéo dài câu trả lời sai. Đây mới là kiểm chứng tính tay, chưa chạy đối chứng trên dev.

### S1 · Verifier yếu điều khiển train, và S2 · Ablation DAPO

**CHƯA ĐO.** Hai bonus này cần thêm run train trên GPU (cùng seed 22 với run GRPO chính), chưa chạy tại thời điểm nộp phần CPU. Nếu chạy, kết quả sẽ được bổ sung vào mục này kèm nguồn tệp và step.
