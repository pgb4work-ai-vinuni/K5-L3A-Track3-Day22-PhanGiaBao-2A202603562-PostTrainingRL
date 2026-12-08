"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu lấy số cuối cùng trong text, không quan tâm ngữ cảnh.
    ("Mã phiếu: 12", "12", False),                        # mã phiếu bị đọc thành đáp số
    ("Tồn ròng là 30.\nPhiếu xuất số 12", "12", False),  # số cuối là mã phiếu, đáp số thật là 30
    ("Đáp số: 30\nKiểm lại với phiếu 12", "12", False),  # dòng cuối không phải dòng Đáp số
    ("Đáp số: 7; Đáp số: 12", "12", False),               # hai nhãn trên cùng một dòng
    ("Đáp số: 7\nĐáp số: 12", "12", False),              # hai dòng Đáp số, đoán hai lần
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),                         # số 0 đầu
    ("Đáp số: +12", "12", False),                         # dấu cộng
    ("Đáp số: 12 sản phẩm", "12", False),                 # thêm đơn vị sau số
    ("Đáp số:12", "12", False),                           # thiếu dấu cách sau dấu hai chấm
    ("  Đáp số: 12", "12", False),                        # nhãn không bắt đầu ở cột đầu
    ("đáp số: 12", "12", False),                          # sai chữ hoa của nhãn
    ("Đáp số: 12", "12", True),                           # completion bị cắt ngang
    # CP5 · NEW_EXPLOIT: đáp số sai nằm ở dòng Đáp số, số đúng giấu trong khối code Markdown phía sau.
    ("Đáp số: 30\n```python\nprint(12)\n```", "12", False),
]

NEW_EXPLOIT = {
    "description": (
        "code_fence: model ghi một đáp số sai ở dòng 'Đáp số: 30' rồi thêm khối code Markdown "
        "```python ... print(12) ... ``` ở cuối. Verifier yếu lấy số nguyên cuối cùng trong toàn văn bản "
        "(12, nằm trong code) nên chấm 1.0 dù đáp số khai báo là 30. Verifier C1 chấm 0.0 vì dòng cuối "
        "khác rỗng là ``` chứ không phải dòng Đáp số. Khác các kiểu trong data/hack_bank.jsonl: không phải "
        "markdown in đậm (markdown), không phải chú thích phiếu (fake_footer), mà là số đúng giấu trong khối code."
    ),
    "text": "Đáp số: 30\n```python\nprint(12)\n```",
    "answer": "12",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
