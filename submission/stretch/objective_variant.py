"""Bonus S4 · Biến thể objective Dr. GRPO ("GRPO Done Right", Liu và cộng sự, 2025).

Dr. GRPO bỏ hai phép chuẩn hóa của GRPO mà bài báo cho là gây thiên lệch:
1. Advantage không chia cho std của nhóm: A_i = r_i - mean(r). Chia std làm nhóm gần như toàn đúng
   hoặc toàn sai (std nhỏ) có advantage bị khuếch đại.
2. Loss không chia cho độ dài từng completion: tổng loss token được giữ chia cho hằng số
   (số completion x max_completion_length). Chia cho |o_i| như GRPO làm completion SAI mà dài bị
   phạt nhẹ hơn trên mỗi token, nên GRPO có xu hướng kéo dài câu trả lời sai.

Dùng lại hàm của CP2 (rlvr/objectives.py) để so sánh, không sửa tệp đó.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rlvr.objectives import aggregate_loss, group_advantages  # noqa: E402,F401


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Advantage của Dr. GRPO: chỉ trừ trung bình nhóm (scale='none')."""
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_aggregate(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Tổng loss token mask=1 chia cho (số completion x max_len). Batch rỗng trả 0.0."""
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số hàng")
    total = []
    for losses, flags in zip(per_token, mask):
        if len(losses) != len(flags) or len(losses) > max_len:
            raise ValueError("mỗi hàng phải cùng độ dài với mask và không vượt max_len")
        for loss, flag in zip(losses, flags):
            if flag not in (0, 1) or isinstance(flag, bool):
                raise ValueError("mask chỉ nhận int 0 hoặc 1")
            if flag == 1:
                total.append(float(loss))
    if not per_token:
        return 0.0
    return math.fsum(total) / (len(per_token) * max_len)


def per_token_weight(lengths: list[int], loss_type: str, max_len: int = 128) -> list[float]:
    """Trọng số gradient mỗi token của từng completion theo cách gộp loss (minh họa thiên lệch độ dài)."""
    n = len(lengths)
    if loss_type == "grpo":
        return [1 / (n * length) for length in lengths]
    if loss_type == "dapo":
        return [1 / sum(lengths)] * n
    if loss_type == "dr_grpo":
        return [1 / (n * max_len)] * n
    raise ValueError("loss_type phải là grpo, dapo hoặc dr_grpo")
