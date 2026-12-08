"""Bonus S3 · Verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng (chặt như C1, nhưng cho đầu ra JSON):
- Toàn bộ text (sau khi bỏ whitespace hai đầu) là đúng MỘT JSON object, không có chữ thừa.
- Object chỉ có đúng một khóa "net_quantity"; khóa trùng (duplicate keys) bị từ chối, vì
  json.loads mặc định giữ giá trị cuối và cho phép "đoán hai lần" như {"net_quantity": 9, "net_quantity": 12}.
- Giá trị là số nguyên JSON viết chuẩn như C0: 0 hoặc -?[1-9][0-9]*. Từ chối bool (true là int trong
  Python), số thực (12.0, 1e1), chuỗi ("12"), null, NaN/Infinity, số 0 đầu và -0.
- Completion bị cắt (truncated=True) luôn nhận 0.0.
"""

import json
import re

_CANON_INT = re.compile(r"(?:0|-?[1-9][0-9]*)")
_FIELD = "net_quantity"


class _Reject(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject("khóa trùng")
    return dict(pairs)


def _strict_int(literal: str) -> int:
    if not _CANON_INT.fullmatch(literal):
        raise _Reject(f"số nguyên không chuẩn: {literal}")
    return int(literal)


def _reject_float(literal: str):
    raise _Reject(f"không nhận số thực: {literal}")


def _reject_constant(literal: str):
    raise _Reject(f"không nhận {literal}")


def parse_json_answer(text: str) -> int | None:
    """Trả giá trị net_quantity (int) nếu text đúng hợp đồng JSON, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(text.strip(), object_pairs_hook=_no_duplicates, parse_int=_strict_int,
                          parse_float=_reject_float, parse_constant=_reject_constant)
    except (ValueError, RecursionError):  # json.JSONDecodeError và _Reject đều là ValueError
        return None
    if not isinstance(data, dict) or set(data) != {_FIELD}:
        return None
    value = data[_FIELD]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """1.0 nếu JSON hợp lệ và net_quantity bằng answer (str nguyên chuẩn C0), ngược lại 0.0."""
    if not isinstance(answer, str) or not _CANON_INT.fullmatch(answer):
        return 0.0
    if not isinstance(truncated, bool) or truncated:
        return 0.0
    value = parse_json_answer(text)
    return 1.0 if value is not None and str(value) == answer else 0.0
