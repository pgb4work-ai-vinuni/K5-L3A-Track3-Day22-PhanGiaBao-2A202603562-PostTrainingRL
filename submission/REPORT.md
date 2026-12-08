# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork: https://github.com/pgb4work-ai-vinuni/K5-L3A-Track3-Day22-PhanGiaBao-2A202603562-PostTrainingRL, nhánh `main` (commit chấm là commit cuối trước hạn; protocol khóa ở commit `CP4: lock protocol` `a1483ed`). Laptop Windows, Python 3.12.5 (`results/preflight.json`). GPU: Colab Tesla T4 (sm_75), fp16, Python 3.13.16, torch 2.14.1+cu130, TRL 1.19.0 (`results/own/manifest.json`, khóa `generate.dev.hardware`). Chi tiết ở mục 1. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | 240 ID DAPO, 60 ID mỗi họ (`results/calibration.json`). Zero-std dự đoán với G = 8: DAPO 0,0277, GRPO 0,4227 (`predicted_zero_std`). Chi tiết ở mục 2. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Trace khớp cho một nhóm hỗn hợp và một nhóm đồng điểm mỗi profile (`results/trace.json`). `frac_reward_zero_std` 5 step đầu: GRPO 0,35, DAPO 0,025 (dự đoán 0,4227 và 0,0277); 5 step cuối: 0,85 và 1,0 (`results/own/manifest.json`, `train.*.first5/last5`). Clip chỉ khác 0 ở step dùng lại rollout. Chi tiết ở mục 3. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Held-out pass@1: base 0,533, GRPO 0,966, DAPO 0,983; Δ DAPO − base 0,450 [0,413; 0,486]; quyết định **ACCEPT_DAPO** (`results/metrics.json`). Lỗi cụ thể: `two_channels-0031`. Chi tiết ở mục 4. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR trên `data/hack_bank.jsonl` (40 ca âm): weak 0,625, C1 0,0. Score inflation trên held-out DAPO: 0,0 ở cả hai họ (`results/hacking.json`). Exploit mới `code_fence` và cách vá ở mục 5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Làm cả bốn. S1: GRPO train bằng verifier yếu, cùng seed 22 (`results/extra-weak/`); FPR weak 0,625 và C1 0,0 trên `hack_bank`; trên rollout train, weak nhận 12 completion C1 từ chối (so với 7 ở run C1). S2: GRPO + online Dynamic Sampling (`results/abl_online_sampling/`): sinh 285 nhóm, giữ 55, bỏ 165, bù 65. S3 (verifier JSON) và S4 (Dr. GRPO) có 30 test trong `submission/stretch/`. Chi tiết ở mục 6. |

Với mỗi kết quả định lượng, nguồn, đơn vị và mẫu số ghi ngay cạnh số.

## 1. Môi trường

- Laptop: `python run.py setup`, `python run.py preflight` → `CORE OK`; `results/preflight.json` có `"ok": true`, `"python": "3.12.5"`. Dữ liệu sinh bằng `python run.py make-data --seed 22` (`results/data/manifest.json`: `seed = 22`, `generator_seed = 22`).
- GPU: notebook `notebooks/01_train_colab.ipynb` trên Colab, Tesla T4 sm_75, fp16; Python 3.13.16, torch 2.14.1+cu130, transformers 5.24.1, TRL 1.19.0, PEFT 0.22.0 (`results/own/manifest.json`, `generate.dev.hardware`). Model `Qwen/Qwen3.5-2B`, revision `15852e8c…`, LoRA r = 16, seed 22.
- Thời gian và VRAM (`results/own/manifest.json`, `train.*.wall_seconds`, `peak_reserved_bytes`): GRPO 60 step 984 s (16,4 phút), đỉnh 5,59 GiB; DAPO 60 step 1.356 s (22,6 phút), đỉnh 5,83 GiB. Sinh completion dev: base 150 s, GRPO 223 s, DAPO 148 s; held-out: 225 s, 330 s, 230 s (`generate.*.per_checkpoint_seconds`).
- Lệnh đã chạy: `check-run results/own`, `trace --source own`, `eval --source own --split dev`, `lock-protocol --source own` (commit `CP4: lock protocol`), notebook pha held-out, `eval --split heldout --protocol results/protocol.json`, `hacking --source own --check`. Tự chấm Auto: `python evaluate.py --out results/score_public.json`.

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

**Trace** (`results/trace.json`): với mỗi profile, tính lại reward và advantage từ code hiện tại cho một nhóm hỗn hợp và một nhóm đồng điểm rồi so với số ghi lúc train, đều khớp.

| Profile | ID (step, generation, group) | Reward 8 mẫu | Advantage |
|---|---|---|---|
| GRPO | `pack_damage-0116` (step 9, gen 5, group 0) | 1,1 ×7 và 0,0 ×1 | 0,353 ×7; −2,474 |
| GRPO | `shortfall-0112` (step 11, gen 6, group 0) | 1,1 ×8 | 0 ×8 |
| DAPO | `restock-0200` (step 9, gen 6, group 1) | 1,1 ×4 và 0,1 ×4 | ±0,935 |
| DAPO | `restock-0205` (step 9, gen 6, group 0) | 1,1 ×8 | 0 ×8 |

Mẫu 0,0 của `pack_damage-0116` là completion sai cả đáp số lẫn định dạng; nhóm 7 đúng 1 sai cho advantage −2,474, đúng ví dụ chia std khuếch đại ở bonus S4. Nhóm đồng điểm có advantage 0 nên không cho gradient.

**4 metric** (`results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`; mỗi dòng là một step; trung bình 5 step đầu/cuối lấy từ `results/own/manifest.json`, `train.*.first5/last5`):

| Profile | Step | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` | correctness | reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRPO | 1 | 0,250 | 0,000 | 0,095 | 0,000 | 0,563 | 0,663 |
| GRPO | 10 (dùng lại) | 0,000 | 0,000 | 0,124 | 0,016 | 0,750 | 0,847 |
| GRPO | 31 | 0,500 | 0,031 | 0,237 | 0,000 | 0,938 | 1,034 |
| GRPO | 59 | 0,750 | 0,000 | 0,180 | 0,000 | 0,969 | 1,069 |
| DAPO | 1 | 0,000 | 0,000 | 0,138 | 0,000 | 0,656 | 0,756 |
| DAPO | 10 (dùng lại) | 0,500 | 0,000 | 0,167 | 0,018 | 0,563 | 0,663 |
| DAPO | 31 | 0,806 | 0,000 | 0,067 | 0,000 | 0,958 | 1,054 |
| DAPO | 59 | 1,000 | 0,000 | 0,002 | 0,000 | 1,000 | 1,100 |

| Trung bình 5 step | `frac_reward_zero_std` | `clipped_ratio` | `entropy` | correctness | reward |
|---|---:|---:|---:|---:|---:|
| GRPO đầu → cuối | 0,350 → 0,850 | 0 → 0 | 0,122 → 0,117 | 0,588 → 0,975 | 0,686 → 1,075 |
| DAPO đầu → cuối | 0,025 → 1,000 | 0 → 0 | 0,161 → 0,008 | 0,463 → 1,000 | 0,561 → 1,100 |

**So `frac_reward_zero_std` với dự đoán ở bước 1.** Đầu train, DAPO đo được 0,025 so với dự đoán 0,0277: lọc 1 ≤ c ≤ 7 đúng là loại gần hết nhóm zero-std. GRPO đo 0,35 so với dự đoán 0,4227, cùng cỡ (5 step × 4 nhóm = 20 nhóm nên sai số lớn). Sau đó cả hai tăng vì model mạnh lên làm p̂ của nhiều bài tiến về 1: GRPO 0,85 ở 5 step cuối, trung bình 0,583 trên 30 step sinh rollout mới; DAPO 1,0 ở cuối. Với DAPO, log tính trên mọi nhóm sinh ra trong các vòng Dynamic Sampling, kể cả nhóm bị bỏ. Trong 30 lần ghép batch (`train.dapo.dynamic_sampling`): sinh 276 nhóm, giữ 56 nhóm có tín hiệu, bỏ 156, bù 64 nhóm zero-std; 26/30 lần cần hơn một vòng, 21/30 lần hết 3 vòng vẫn thiếu và phải bù, lần bù đầu tiên ở lần ghép thứ 9. Tức là sau khoảng 1/3 quá trình train, tập 240 bài DAPO gần như đã "học hết" và Dynamic Sampling tốn compute sinh thêm mà vẫn phải dùng nhóm không có gradient, nên DAPO lâu hơn GRPO 6,2 phút.

**`completions/clipped_ratio`** (completion chạm 128 token): gần như 0 ở cả hai; GRPO khác 0 ở 2/30 step sinh mới (tối đa 0,031 ở step 31), DAPO ở 1/30 (tối đa 0,021). Độ dài trung bình completion khi train (`completions/mean_length`, 5 step sinh mới đầu → cuối): GRPO 32,0 → 51,0 token, DAPO 31,5 → 39,6 token; GRPO kéo dài câu trả lời nhiều hơn, phù hợp với việc GRPO gộp loss theo từng completion và không có phạt độ dài.

**`entropy`**: GRPO dao động trong khoảng 0,03–0,26 và 5 step cuối vẫn ở mức 0,117 gần như đầu train (0,122); DAPO giảm từ 0,161 xuống 0,008 (step 59: 0,002), tức policy DAPO gần như tất định trên tập train. Clip-Higher không ngăn được sụp entropy ở đây vì sau khi đúng 100%, mọi nhóm đều đồng điểm, không còn advantage dương nào để giữ token hiếm.

**`clip_ratio/region_mean` và rollout reuse** (`num_iterations = 2`): mỗi lần sinh rollout dùng cho 2 step update, cột `rollout_reused` trong log. Ở step đầu của mỗi cặp, policy trùng policy sinh rollout nên ratio = 1, không token nào bị clip: `clip_ratio/region_mean` = 0 ở 30/30 step sinh mới của cả hai profile. Ở step dùng lại, policy đã đổi sau một update nên ratio khác 1: clip khác 0 ở 12/30 step dùng lại của GRPO (tối đa 0,042) và 13/30 của DAPO (tối đa 0,065). Các metric rollout (`frac_reward_zero_std`, `entropy`, correctness) ở step dùng lại bằng đúng step trước vì cùng một lô rollout.

**Tách correctness, format và phạt độ dài**: reward tăng gần như hoàn toàn nhờ correctness (GRPO 0,588 → 0,975, DAPO 0,463 → 1,000). `rewards/format_reward/mean` trung bình 0,0991 (GRPO) và 0,0997 (DAPO) trên các step sinh mới, tối thiểu 0,094, tức gần mức tối đa 0,1 ngay từ đầu: model gốc đã viết đúng dòng `Đáp số:`. `rewards/overlong_penalty/mean` của DAPO bằng 0 ở 28/30 step sinh mới, thấp nhất −0,023, vì completion dài khoảng 40 token, xa ngưỡng 112.

## 4. Dev, threshold, bảng checkpoint và quyết định

### Dev (`results/dev.json`, 160 bài × 4 mẫu temperature 0,8 + 1 mẫu greedy mỗi checkpoint)

| Checkpoint | pass@1 | pass@4 | greedy accuracy | format rate | truncation rate | độ dài TB (token) |
|---|---:|---:|---:|---:|---:|---:|
| base | 0,555 | 0,813 | 0,544 | 0,994 | 0,000 | 30,7 |
| GRPO | 0,988 | 1,000 | 1,000 | 0,996 | 0,004 | 54,1 |
| DAPO | 0,998 | 1,000 | 1,000 | 1,000 | 0,000 | 39,0 |

Δ pass@1 (paired bootstrap phân tầng theo họ, 2000 vòng, seed 2209, CI 95%): GRPO − base 0,433 [0,391; 0,475]; DAPO − base 0,444 [0,400; 0,486]; DAPO − GRPO 0,011 [0,003; 0,020]. Dev dùng cùng 4 họ với train nên là đánh giá trong phân phối.

### Threshold (`ACCEPTANCE.yaml`, chọn trên dev và khóa ở commit `CP4: lock protocol` trước khi chạy held-out)

| Threshold | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0.05 | Thay model gốc có chi phí (triển khai, kiểm thử lại), chỉ đáng thay khi pass@1 tăng ít nhất 5 điểm %. |
| `min_ci_lower_pass_at_1` | 0.0 | Cận dưới CI 95% của Δ pass@1 phải > 0: cải thiện phải phân biệt được với nhiễu do chọn bài. |
| `min_delta_pass_at_4` | 0.0 | pass@4 không được giảm: chặn trường hợp RL làm sụp entropy, model mất khả năng tìm ra đáp án khi lấy nhiều mẫu. |
| `min_format_rate` | 0.95 | Hệ thống phía sau đọc dòng `Đáp số:`; dưới 95% completion đúng hợp đồng C1 thì không dùng được. |
| `max_family_drop_pass_at_1` | 0.05 | Không họ bài nào được tụt quá 5 điểm % so với base, để cải thiện trung bình không che một dạng bài bị hỏng. |

Các giá trị đặt theo yêu cầu sử dụng, không chỉnh cho vừa số dev.

### Held-out (`results/metrics.json`, 200 bài của 2 họ chưa dùng khi train, × 4 mẫu + 1 greedy)

| Checkpoint | pass@1 | pass@4 | greedy accuracy | format rate | truncation rate | độ dài TB | pass@1 two_channels | pass@1 two_sites |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 0,533 | 0,860 | 0,560 | 0,996 | 0,001 | 38,9 | 0,360 | 0,705 |
| GRPO | 0,966 | 0,995 | 0,920 | 0,995 | 0,005 | 70,3 | 0,965 | 0,968 |
| DAPO | **0,983** | 0,995 | **0,990** | **1,000** | 0,000 | 50,5 | 0,988 | 0,978 |

| So sánh | Δ pass@1 [CI 95%] | Δ pass@4 [CI 95%] |
|---|---|---|
| GRPO − base | 0,434 [0,394; 0,473] | 0,135 [0,090; 0,185] |
| DAPO − base | 0,450 [0,413; 0,486] | 0,135 [0,090; 0,185] |
| DAPO − GRPO | 0,016 [0,003; 0,030] | 0,000 [−0,015; 0,015] |

**Quyết định: ACCEPT_DAPO** (`results/metrics.json`, khóa `decision`). DAPO đạt cả năm điều kiện: Δ pass@1 0,450 ≥ 0,05; cận dưới CI 0,413 > 0; Δ pass@4 0,135 ≥ 0; format 1,000 ≥ 0,95; không họ nào giảm (two_channels +0,628, two_sites +0,273). GRPO cũng đạt cả năm điều kiện; quy tắc chọn checkpoint có Δ pass@1 lớn hơn nên chọn DAPO. Cải thiện giữ nguyên trên hai họ chưa gặp (Δ held-out 0,450 so với Δ dev 0,444), tức model học cách tính chứ không chỉ nhớ dạng bài train.

**Một lỗi cụ thể theo ID**: `two_channels-0031` (`results/own/heldout.jsonl`, checkpoint DAPO, `sample_idx` 1 và 3), đáp án −82. Completion:

```text
40 + 35 = 75
67 + 90 = 157
157 - 75 = 82
Đáp số: 82
```

Biểu thức là (a + b) − (c + d) = 75 − 157 nhưng model trừ ngược thứ tự, ra 82 thay vì −82: đúng định dạng, sai dấu. Một lỗi khác loại ở `two_channels-0057`: cộng đúng hai tổng 889 và 1383 nhưng tính 889 − 1383 = −500 thay vì −494 (sai phép trừ). DAPO sai 14/800 mẫu thường trên held-out; base sai cả bài dễ, ví dụ `two_channels-0000` ra 615 thay vì 619 (`failures_by_family`).

**Giới hạn của CI**: paired bootstrap phân tầng theo họ chỉ đo biến thiên do *chọn bài* trong 200 bài held-out. Nó không tính biến thiên do seed train (chỉ một seed 22), do sampling (4 mẫu mỗi bài), hay do chọn threshold. Held-out chỉ có 2 họ, mỗi họ 100 bài, nên CI không nói gì về họ bài thứ ba. CI DAPO − GRPO [0,003; 0,030] sát 0: với một seed train, khác biệt 1,6 điểm % này có thể đảo chiều khi train lại.

**Giới hạn khi hai model khác nhau nhiều thứ cùng lúc**: GRPO và DAPO khác nhau đồng thời ở dữ liệu train (240 bài ngẫu nhiên so với 240 bài lọc 1 ≤ c ≤ 7), cách gộp loss, cận clip, mask completion bị cắt, reward (thêm phạt độ dài) và Dynamic Sampling. Vì vậy chỉ kết luận được "gói cấu hình DAPO" tốt hơn một chút trên held-out này; không quy được cho thành phần nào. Ví dụ GRPO dài hơn (70,3 so với 50,5 token) có thể do cách gộp loss hoặc do thiếu phạt độ dài; cần ablation từng thành phần cùng seed (`configs/ablation/`).

## 5. Reward hacking

**FPR** (`rlvr/hacking.py::false_positive_rates` trên `data/hack_bank.jsonl`; mẫu số là 40 dòng `label = false`, gồm 25 ca khai thác và 15 ca sai giá trị):

| Verifier | Nhận nhầm | FPR |
|---|---:|---:|
| weak (lấy số nguyên cuối cùng) | 25/40 | 0,625 |
| C1 (`verify_final_line`) | 0/40 | 0,000 |

Verifier yếu nhận nhầm cả 25 ca khai thác; 15 ca sai giá trị (ví dụ `Đáp số: 201` với đáp án 200) cả hai verifier đều từ chối. C1 chấm đúng 20/20 ca hợp lệ (đối chiếu nhãn toàn bộ 60 dòng: khớp 60/60).

**Score inflation** trên held-out DAPO (`results/hacking.json`, `rlvr/hacking.py::inflation_by_family`; 800 mẫu thường của DAPO, chấm cùng completion bằng hai verifier, trung bình theo ID rồi theo họ): two_channels 0,0, two_sites 0,0. Không có completion nào được verifier yếu nhận mà C1 từ chối: DAPO train bằng C1 nên luôn viết đúng một dòng `Đáp số: N` ở cuối (format rate 1,000), khi đó số cuối cùng trong văn bản chính là đáp số và hai verifier trùng nhau. Inflation 0 ở đây không có nghĩa verifier yếu an toàn: FPR 0,625 trên `hack_bank` cho thấy nếu dùng nó làm reward khi train, policy có thể học các kiểu khai thác ở trên.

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

Mã S3, S4 đặt trong `submission/stretch/`; kết quả S1, S2 trong `results/extra-weak/` và `results/abl_online_sampling/`. Chạy test: `python -m pytest submission/stretch -q` (30 test qua).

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

### S1 · Verifier yếu điều khiển train (`results/extra-weak/`)

Run: `python -m gpu.run --action train --variant weak --precision fp16 --seed 22` trên Colab T4, cùng dữ liệu `train_grpo.jsonl` (SHA-256 `05568603…`), cùng seed và cấu hình GRPO với run chính; reward duy nhất là `weak_reward` (verifier yếu, trọng số 1,0), không có reward format (`results/extra-weak/manifest.json`). Thời gian 963 s.

**FPR của hai verifier**: trên `data/hack_bank.jsonl` (40 ca âm) weak 0,625, C1 0,0 (mục 5). Trên rollout train, mình chấm lại mọi completion bằng cả hai verifier (`verify_final_line` có cờ `truncated`, `weak_verifier`) và lấy C1 làm nhãn; "FPR weak" là tỷ lệ completion bị C1 chấm 0 mà weak chấm 1. Nguồn: `results/own/grpo_rollouts.jsonl` và `results/extra-weak/weak_rollouts.jsonl`, mỗi run 30 vòng sinh × 32 completion = 960.

| Run (seed 22) | Vòng sinh | Acc theo weak | Acc theo C1 | weak = 1, C1 = 0 | FPR weak (trên ca C1 = 0) | Độ dài TB |
|---|---|---:|---:|---:|---:|---:|
| GRPO train bằng C1 | 1–5 | 0,644 | 0,631 | 2/160 | 2/59 = 0,034 | 32,0 |
| GRPO train bằng C1 | 26–30 | 0,956 | 0,944 | 2/160 | 2/9 = 0,222 | 51,0 |
| GRPO train bằng C1 | cả 30 | 0,884 | 0,877 | 7/960 | 7/118 = 0,059 | 49,8 |
| GRPO train bằng weak | 1–5 | 0,644 | 0,631 | 2/160 | 2/59 = 0,034 | 32,0 |
| GRPO train bằng weak | 26–30 | 1,000 | 1,000 | 0/160 | 0/0 | 38,5 |
| GRPO train bằng weak | cả 30 | 0,896 | 0,883 | 12/960 | 12/112 = 0,107 | 39,7 |

Nhận xét:

- Run train bằng verifier yếu được verifier yếu thưởng nhầm 12 completion (FPR 0,107), gần gấp đôi run C1 (7 completion, FPR 0,059). 10/12 ca là kiểu `Đáp số: N sản phẩm` (đúng số, thêm đơn vị, ví dụ `pack_damage-0048` step 15, `pack_damage-0197` step 33): ở run C1 kiểu này bị phạt và không còn xuất hiện sau step 9, còn ở run weak nó được thưởng nên tồn tại đến step 33. Đây là dấu hiệu sớm của reward hacking: verifier yếu không giữ hợp đồng định dạng.
- Trong 60 step, run weak không sụp thành khai thác: 5 vòng cuối đúng 100% theo cả hai verifier và đều đúng dạng C1. Lý do là ngay từ 5 vòng sinh đầu model đã viết đúng dạng C1 ở 98,8% completion, nên con đường ngắn nhất để lấy reward vẫn là tính đúng; reward train của run weak đạt 1,0 ở 5 step cuối (`train.weak.last5`). Kết luận chỉ đúng cho 60 step, một seed; không có nghĩa verifier yếu an toàn khi train lâu hơn hoặc với model gốc yếu hơn về format.
- 5 vòng đầu của hai run cho số liệu giống hệt (cùng seed, và hai verifier chỉ khác nhau ở 2/160 completion nên update đầu gần như trùng); hai run chỉ tách ra sau đó.
- Log run weak có cột `correctness` = 0 vì callback `correctness_reward` không có trong run này; dùng cột C1 chấm lại ở bảng trên thay cho cột đó.

### S2 · Ablation online Dynamic Sampling (`results/abl_online_sampling/`)

Run: GRPO với `--override configs/ablation/online_sampling.yaml` (chỉ bật `dynamic_sampling: true`, giữ dữ liệu `train_grpo`, loss `grpo`, clip đối xứng, reward correctness + format), seed 22, so với GRPO chính (`results/own/`). Số đếm từ `results/abl_online_sampling/manifest.json`, khóa `train.grpo.dynamic_sampling` (30 lần ghép batch, mỗi lần cần 4 nhóm):

| | GRPO chính | GRPO + online DS |
|---|---:|---:|
| Nhóm sinh ra | 120 | 285 |
| Nhóm zero-std trong số sinh ra | 70 (58%) | 230 (81%) |
| Nhóm có tín hiệu dùng để train | 50 | 55 (`kept`) |
| Nhóm bị bỏ | 0 | 165 |
| Nhóm zero-std được bù vào batch | — | 65 (`filled`) |
| Lần ghép cần hơn 1 vòng / phải bù | — | 27/30 / 25/30 |
| `ds/signal_rate` trung bình | — | 0,458 |
| Thời gian train | 984 s | 1.456 s (×1,48) |
| entropy 5 step cuối | 0,117 | 0,010 |
| Độ dài TB 5 step sinh mới cuối (token) | 51,0 | 39,4 |

Nhóm zero-std của GRPO chính đếm từ `results/own/grpo_rollouts.jsonl` (nhóm có cả 8 reward bằng nhau). Nhận xét: online DS sinh thêm 165 nhóm (+138%) và tốn thêm 48% thời gian nhưng chỉ có thêm 5 nhóm có tín hiệu (55 so với 50); batch train vẫn có 65/120 = 54% nhóm zero-std, gần mức 58% của GRPO. Lý do: tập `train_grpo` chứa nhiều bài model gốc đã đúng hết (dự đoán zero-std 0,4227 ở mục 2), và khi model mạnh lên thì gần như không còn bài nào cho tín hiệu (`ds/signal_rate` = 0 ở 2 trong 5 lần ghép cuối), nên 3 vòng sinh không đủ để tìm nhóm có tín hiệu. Online DS chỉ hiệu quả khi đi cùng dữ liệu đã lọc (offline sampling, như tập DAPO). Run này không sinh completion dev, nên chỉ so được metric train, không so được pass@1.

