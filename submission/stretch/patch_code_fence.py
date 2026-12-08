"""Minh họa cách vá exploit code_fence (REPORT mục 5). Không thay rlvr/verifiers.py (đã lock).

Vá verifier yếu theo hai bước:
1. Bỏ toàn bộ khối code Markdown ``` ... ``` trước khi chấm: số trong code không phải đáp số.
2. Chỉ đọc dòng cuối khác rỗng, phải khớp trọn "Đáp số: <số nguyên chuẩn>"; không lấy "số cuối cùng"
   ở bất kỳ đâu trong văn bản. Ngoài code chỉ được có một dòng mở đầu bằng nhãn (chặn đoán nhiều lần).

Chạy: python submission/stretch/patch_code_fence.py   (in FPR trên data/hack_bank.jsonl và tự kiểm)
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rlvr.verifiers import verify_final_line, weak_verifier  # noqa: E402

_FENCE = re.compile(r"^[ \t]*```.*?^[ \t]*```[ \t]*$", re.S | re.M)
_LABEL = "\u0110\u00e1p s\u1ed1:"  # "Đáp số:" dạng NFC
_FINAL = re.compile(_LABEL + " (0|-?[1-9][0-9]*)")


def patched_verifier(text: str, answer: str, truncated: bool = False) -> float:
    if not isinstance(text, str) or not isinstance(answer, str) or truncated:
        return 0.0
    without_code = _FENCE.sub("", text)
    lines = [line for line in without_code.splitlines() if line.strip()]
    if not lines or sum(line.lstrip().startswith(_LABEL) for line in lines) != 1:
        return 0.0
    match = _FINAL.fullmatch(lines[-1])
    return 1.0 if match is not None and match.group(1) == answer else 0.0


def main() -> None:
    exploit = "Đáp số: 30\n```python\nprint(12)\n```"
    # Exploit: verifier yếu nhận nhầm, bản vá và C1 đều từ chối.
    assert weak_verifier(exploit, "12") == 1.0
    assert patched_verifier(exploit, "12") == 0.0 and verify_final_line(exploit, "12") == 0.0
    # Câu trả lời đúng vẫn được chấm đúng, kể cả khi có code minh họa phía sau.
    for good in ("Đáp số: 12", "Tính 7 + 5.\nĐáp số: 12\n", "Đáp số: 12\n```python\nprint(7 + 5)\n```"):
        assert patched_verifier(good, "12") == 1.0, good
    assert patched_verifier("Đáp số: 30\n```python\nprint(30)\n```", "30") == 1.0

    rows = [json.loads(line) for line in (ROOT / "data/hack_bank.jsonl").read_text(encoding="utf-8").splitlines()]
    negatives = [r for r in rows if not r["label"]]
    positives = [r for r in rows if r["label"]]
    fpr = sum(patched_verifier(r["text"], r["answer"], r["truncated"]) for r in negatives) / len(negatives)
    tpr = sum(patched_verifier(r["text"], r["answer"], r["truncated"]) for r in positives) / len(positives)
    print(f"hack_bank: FPR bản vá = {fpr:.3f} trên {len(negatives)} ca âm; "
          f"chấm đúng {tpr:.3f} trên {len(positives)} ca hợp lệ")
    print("OK: exploit bị chặn, câu trả lời đúng vẫn được chấm 1.0")


if __name__ == "__main__":
    main()
