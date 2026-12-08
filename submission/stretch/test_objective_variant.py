"""Test bonus S4: ví dụ tính tay cho Dr. GRPO. Chạy: python -m pytest submission/stretch -q"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from objective_variant import (aggregate_loss, dr_grpo_advantages, dr_grpo_aggregate,  # noqa: E402
                               group_advantages, per_token_weight)


def test_advantage_hand_example():
    # rewards [1, 0, 0, 1]: mean = 0.5 -> Dr. GRPO A = [0.5, -0.5, -0.5, 0.5].
    # GRPO chia thêm cho std mẫu sqrt(1/3) ≈ 0.57735 (+eps) -> ±0.86588.
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == [0.5, -0.5, -0.5, 0.5]
    grpo, _ = group_advantages([1, 0, 0, 1], 4)
    assert grpo == pytest.approx([0.865875430, -0.865875430, -0.865875430, 0.865875430])


def test_std_normalization_amplifies_near_uniform_groups():
    # Nhóm 7 đúng 1 sai: mean = 0.875, std mẫu = sqrt(0.125) ≈ 0.35355.
    # Dr. GRPO: mẫu sai có A = -0.875. GRPO: -0.875 / 0.35365 ≈ -2.4742 (khuếch đại gần 2,8 lần).
    rewards = [1] * 7 + [0]
    assert dr_grpo_advantages(rewards, 8)[-1] == pytest.approx(-0.875)
    grpo, _ = group_advantages(rewards, 8)
    assert grpo[-1] == pytest.approx(-0.875 / (0.125 ** 0.5 + 1e-4))


def test_aggregate_hand_example():
    # per_token [[-1], [1, 1, 1]], mask toàn 1, max_len = 4.
    # GRPO: mean(-1/1, 3/3) = 0.0. DAPO: (-1 + 3) / 4 token = 0.5. Dr. GRPO: (-1 + 3) / (2 x 4) = 0.25.
    tokens, mask = [[-1], [1, 1, 1]], [[1], [1, 1, 1]]
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5
    assert dr_grpo_aggregate(tokens, mask, 4) == 0.25


def test_mask_and_empty():
    # Token mask = 0 không vào tổng nhưng mẫu số vẫn là hằng số: (3 + 0) / (2 x 4) = 0.375.
    assert dr_grpo_aggregate([[3, 5], []], [[1, 0], []], 4) == 0.375
    assert dr_grpo_aggregate([], [], 4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[1]], [[2]], 4)


def test_length_bias_hand_example():
    # Hai completion dài 10 và 100 token, max_len = 128.
    # GRPO: mỗi token của completion dài có trọng số 1/(2x100) = 0.005, của completion ngắn 1/(2x10) = 0.05,
    # nên một completion sai mà dài bị phạt trên mỗi token nhẹ hơn 10 lần -> thiên lệch kéo dài câu sai.
    grpo = per_token_weight([10, 100], "grpo")
    assert grpo == pytest.approx([0.05, 0.005])
    assert per_token_weight([10, 100], "dapo") == pytest.approx([1 / 110, 1 / 110])
    assert per_token_weight([10, 100], "dr_grpo") == pytest.approx([1 / 256, 1 / 256])
