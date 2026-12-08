# ===== BONUS S1 + S2: dán vào MỘT Ô CODE MỚI ở CUỐI notebook 01 (Colab) hoặc 02 (Kaggle) =====
# Chạy sau khi ô "Pha dev" đã xong (đã có t3d22-dev.zip). Dùng lại ROOT, OUTPUT, STAGE, command()
# của notebook. Mỗi run khoảng 17–23 phút trên T4; run đã xong được bỏ qua nếu chạy lại.
#   S1: GRPO train bằng verifier yếu (--variant weak), seed 22, so với GRPO chính (C1) cùng seed.
#   S2: GRPO + online Dynamic Sampling (configs/ablation/online_sampling.yaml), seed 22.
import shutil

if STAGE == "dev":
    EXTRA = OUTPUT / "extra"
    BONUS_RUNS = {
        "extra-weak": ["--variant", "weak"],
        "abl_online_sampling": ["--variant", "grpo", "--override", "configs/ablation/online_sampling.yaml"],
    }
    for name, extra_args in BONUS_RUNS.items():
        run_dir = EXTRA / "results" / name
        if not (run_dir / "manifest.json").is_file():
            command("-m", "gpu.run", "--action", "train", *extra_args, "--precision", "fp16",
                    "--seed", "22", "--run-dir", run_dir, "--adapter-dir", EXTRA / "adapters" / name)
    pack = EXTRA / "pack"
    shutil.rmtree(pack, ignore_errors=True)
    for name in BONUS_RUNS:  # chỉ lấy log, rollout, manifest; không lấy adapter và checkpoint trainer
        shutil.copytree(EXTRA / "results" / name, pack / "results" / name,
                        ignore=shutil.ignore_patterns("trainer", "*.tmp", ".manifest.lock"))
    print(shutil.make_archive(str(OUTPUT / "t3d22-extra"), "zip", root_dir=pack))
