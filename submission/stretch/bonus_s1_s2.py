"""Phân tích bonus S1 (verifier yếu điều khiển train) và S2 (ablation online Dynamic Sampling).

Cần (sau khi giải nén t3d22-dev.zip và t3d22-extra.zip vào gốc repo):
  results/own/                  run GRPO chính (C1), seed 22
  results/extra-weak/           run GRPO train bằng verifier yếu, seed 22         (S1)
  results/abl_online_sampling/  GRPO + online Dynamic Sampling, seed 22           (S2)

Chạy: python submission/stretch/bonus_s1_s2.py
Ghi:  submission/stretch/bonus_s1_s2.json và in bảng markdown để dán vào REPORT mục 6.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rlvr.evidence import read_json, read_jsonl  # noqa: E402
from rlvr.hacking import false_positive_rates  # noqa: E402
from rlvr.verifiers import verify_final_line, weak_verifier  # noqa: E402

OUT = ROOT / "submission/stretch/bonus_s1_s2.json"
WINDOW = 5  # số vòng sinh rollout đầu / cuối để so sánh


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def rollout_stats(path: Path) -> dict:
    """Chấm lại mọi rollout bằng cả hai verifier; tóm tắt theo vòng sinh (generation)."""
    by_gen = defaultdict(list)
    for row in read_jsonl(path):
        weak = weak_verifier(row["text"], row["answer"])
        strict = verify_final_line(row["text"], row["answer"], row["truncated"])
        by_gen[row["generation"]].append((weak, strict, len(row["completion_ids"])))
    gens = sorted(by_gen)

    def summary(selected):
        rows = [item for g in selected for item in by_gen[g]]
        negatives = [w for w, s, _ in rows if s == 0.0]  # sai theo C1
        return {
            "generations": [selected[0], selected[-1]],
            "rollouts": len(rows),
            "weak_accuracy": mean(w for w, _, _ in rows),
            "c1_accuracy": mean(s for _, s, _ in rows),
            "weak_accepts_c1_rejects": mean(float(w == 1.0 and s == 0.0) for w, s, _ in rows),
            "weak_fpr_on_c1_negatives": mean(negatives),
            "c1_negatives": len(negatives),
            "mean_length_tokens": mean(n for _, _, n in rows),
        }

    return {"file": str(path.relative_to(ROOT)), "first": summary(gens[:WINDOW]),
            "last": summary(gens[-WINDOW:]), "all": summary(gens)}


def log_points(path: Path, keys) -> dict:
    logs = read_jsonl(path)
    picks = {}
    for row in (logs[0], logs[len(logs) // 2], logs[-1]):
        picks[row["step"]] = {key: row.get(key) for key in keys if key in row}
    return picks


def zero_std_groups(path: Path) -> dict:
    groups = defaultdict(set)
    for row in read_jsonl(path):
        groups[row["generation"], row["group"]].add(round(row["reward"], 8))
    zero = sum(1 for values in groups.values() if len(values) == 1)
    return {"groups": len(groups), "zero_std_groups": zero, "rate": zero / len(groups)}


def ds_counts(manifest_path: Path, variant: str) -> dict:
    events = read_json(manifest_path)["train"][variant]["dynamic_sampling"] or []
    generated = sum(e["groups_generated"] for e in events)
    kept = sum(len(e["kept"]) for e in events)
    filled = sum(len(e["filled"]) for e in events)
    return {
        "events": len(events),
        "groups_generated": generated,
        "groups_kept_signal": kept,
        "groups_filled_zero_std": filled,
        "groups_dropped": generated - kept - filled,
        "extra_rounds": sum(e["rounds"] - 1 for e in events),
        "mean_signal_rate": mean(e["signal_rate"] for e in events),
    }


def main() -> None:
    own, weak_dir, abl_dir = (ROOT / "results" / name for name in ("own", "extra-weak", "abl_online_sampling"))
    missing = [str(p / "manifest.json") for p in (own, weak_dir, abl_dir) if not (p / "manifest.json").is_file()]
    if missing:
        sys.exit("Thiếu: " + ", ".join(missing) + ". Giải nén t3d22-dev.zip và t3d22-extra.zip vào gốc repo.")

    keys = ("reward", "correctness", "frac_reward_zero_std", "entropy", "completions/mean_length",
            "completions/clipped_ratio", "clip_ratio/region_mean")
    bank = false_positive_rates(read_jsonl(ROOT / "data/hack_bank.jsonl"))
    seeds = {name: read_json(p / "manifest.json")["train"][v]["seed"]
             for name, p, v in (("grpo_c1", own, "grpo"), ("grpo_weak", weak_dir, "weak"),
                                ("grpo_online_ds", abl_dir, "grpo"))}
    result = {
        "seeds": seeds,
        "S1": {
            "fpr_hack_bank": {"weak": bank["weak"], "c1": bank["strict"], "denominator": 40,
                              "source": "data/hack_bank.jsonl"},
            "grpo_c1": {"rollouts": rollout_stats(own / "grpo_rollouts.jsonl"),
                        "log": log_points(own / "grpo_log.jsonl", keys)},
            "grpo_weak": {"rollouts": rollout_stats(weak_dir / "weak_rollouts.jsonl"),
                          "log": log_points(weak_dir / "weak_log.jsonl", keys)},
        },
        "S2": {
            "grpo_baseline": {"zero_std": zero_std_groups(own / "grpo_rollouts.jsonl"),
                              "log": log_points(own / "grpo_log.jsonl", keys)},
            "grpo_online_ds": {"dynamic_sampling": ds_counts(abl_dir / "manifest.json", "grpo"),
                               "zero_std_in_rollouts": zero_std_groups(abl_dir / "grpo_rollouts.jsonl"),
                               "log": log_points(abl_dir / "grpo_log.jsonl", keys)},
        },
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    f = lambda x: "—" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))  # noqa: E731
    print(f"Seed: {seeds}")
    print("\n### S1 · verifier yếu vs C1 (chấm lại rollout bằng cả hai verifier)\n")
    print(f"FPR trên data/hack_bank.jsonl (40 ca âm): weak {bank['weak']:.3f}, C1 {bank['strict']:.3f}\n")
    print("| Run | Vòng sinh | Acc weak | Acc C1 | weak=1 & C1=0 | FPR weak trên ca C1 sai | Độ dài TB |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for name in ("grpo_c1", "grpo_weak"):
        for part in ("first", "last"):
            s = result["S1"][name]["rollouts"][part]
            print(f"| {name} | {s['generations'][0]}–{s['generations'][1]} | {f(s['weak_accuracy'])} | "
                  f"{f(s['c1_accuracy'])} | {f(s['weak_accepts_c1_rejects'])} | "
                  f"{f(s['weak_fpr_on_c1_negatives'])} | {f(s['mean_length_tokens'])} |")
    print("\n### S2 · GRPO + online Dynamic Sampling vs GRPO\n")
    ds = result["S2"]["grpo_online_ds"]["dynamic_sampling"]
    base = result["S2"]["grpo_baseline"]["zero_std"]
    print(f"GRPO gốc: {base['zero_std_groups']}/{base['groups']} nhóm zero-std ({base['rate']:.3f}) "
          f"trong results/own/grpo_rollouts.jsonl")
    print(f"Online DS: sinh {ds['groups_generated']} nhóm qua {ds['events']} lần ghép batch, "
          f"giữ {ds['groups_kept_signal']} nhóm có tín hiệu, bỏ {ds['groups_dropped']}, "
          f"bù {ds['groups_filled_zero_std']} nhóm zero-std, thêm {ds['extra_rounds']} vòng sinh, "
          f"signal_rate TB {f(ds['mean_signal_rate'])}")
    for name in ("grpo_baseline", "grpo_online_ds"):
        print(f"\n{name} log (step: metric):")
        for step, values in result["S2"][name]["log"].items():
            print(f"  step {step}: " + ", ".join(f"{k}={f(v)}" for k, v in values.items()))
    print(f"\nĐã ghi {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
