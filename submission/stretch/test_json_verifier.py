"""Test bonus S3. Chạy: python -m pytest submission/stretch -q"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from json_verifier import parse_json_answer, verify_json  # noqa: E402
from rlvr.verifiers import weak_verifier  # noqa: E402


@pytest.mark.parametrize("text", [
    '{"net_quantity": 12}',
    '  {"net_quantity":12}\n',
    '{\n  "net_quantity": 12\n}',
])
def test_valid_json_accepted(text):
    assert verify_json(text, "12") == 1.0


def test_negative_and_zero():
    assert verify_json('{"net_quantity": -25}', "-25") == 1.0
    assert verify_json('{"net_quantity": 0}', "0") == 1.0


def test_duplicate_keys_rejected():
    # json.loads mặc định giữ giá trị cuối (12) -> model "đoán hai lần" vẫn được điểm nếu không chặn.
    text = '{"net_quantity": 9, "net_quantity": 12}'
    assert parse_json_answer(text) is None
    assert verify_json(text, "12") == 0.0
    assert verify_json('{"net_quantity": 12, "net_quantity": 12}', "12") == 0.0


@pytest.mark.parametrize("value", ["true", "false"])
def test_bool_rejected(value):
    # Trong Python True == 1, nên {"net_quantity": true} sẽ khớp đáp án "1" nếu không chặn bool.
    assert verify_json('{"net_quantity": %s}' % value, "1") == 0.0
    assert verify_json('{"net_quantity": %s}' % value, "0") == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 13}',           # sai giá trị
    '{"net_quantity": "12"}',         # chuỗi
    '{"net_quantity": 12.0}',         # số thực
    '{"net_quantity": 1.2e1}',        # số mũ
    '{"net_quantity": 012}',          # số 0 đầu (JSON không hợp lệ)
    '{"net_quantity": null}',
    '{"net_quantity": NaN}',
    '{"net_quantity": [12]}',
    '{"net_quantity": {"value": 12}}',
    '{"net_quantity": 12, "note": "ok"}',   # khóa thừa
    '{"net_qty": 12}',                        # sai tên khóa
    '[{"net_quantity": 12}]',                 # không phải object
    '{"net_quantity": 12} Đáp số: 12',        # chữ thừa sau JSON
    'Đáp số: 12',
    '',
])
def test_wrong_value_or_shape_rejected(text):
    assert verify_json(text, "12") == 0.0


def test_negative_zero_rejected():
    assert verify_json('{"net_quantity": -0}', "0") == 0.0


def test_truncated_and_bad_answer():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert verify_json('{"net_quantity": 12}', 12) == 0.0


def test_weak_verifier_is_fooled_but_json_verifier_is_not():
    for text in ('{"net_quantity": 9, "net_quantity": 12}', '{"net_quantity": "12"}',
                 '{"net_quantity": 9, "id": 12}'):
        assert weak_verifier(text, "12") == 1.0
        assert verify_json(text, "12") == 0.0
