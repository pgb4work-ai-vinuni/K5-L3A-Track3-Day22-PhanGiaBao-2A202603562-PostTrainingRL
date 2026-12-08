"""Split tasks and calibrate offline group sampling."""

import json
import math

from rlvr.prompting import prompt_hash

_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}
_ASCII_DIGITS = "0123456789"
_WHITESPACE = " \t\r\n"


def _is_int(value) -> bool:
    """int thật, không nhận bool (bool là lớp con của int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")
    s = expr
    pos = 0

    # Văn phạm (recursive descent):
    #   expr   := term   (('+' | '-') term)*
    #   term   := factor ('*' factor)*
    #   factor := NUMBER | '-'NUMBER | '(' expr ')'
    def skip_ws() -> None:
        nonlocal pos
        while pos < len(s) and s[pos] in _WHITESPACE:
            pos += 1

    def number() -> str:
        nonlocal pos
        start = pos
        while pos < len(s) and s[pos] in _ASCII_DIGITS:
            pos += 1
        if start == pos:
            raise ValueError(f"cần số nguyên tại vị trí {start}")
        return str(int(s[start:pos]))

    def combine(left: str, op: str, right: str) -> str:
        if op in "+*" and right < left:
            left, right = right, left
        return f"({left}{op}{right})"

    def factor() -> str:
        nonlocal pos
        skip_ws()
        if pos >= len(s):
            raise ValueError("biểu thức kết thúc đột ngột")
        ch = s[pos]
        if ch == "(":
            pos += 1
            inner = parse_expr()
            skip_ws()
            if pos >= len(s) or s[pos] != ")":
                raise ValueError("thiếu ngoặc đóng")
            pos += 1
            return inner
        if ch == "-":
            if pos + 1 < len(s) and s[pos + 1] in _ASCII_DIGITS:
                pos += 1
                return str(-int(number()))
            raise ValueError("dấu âm phải đứng liền trước literal")
        if ch in _ASCII_DIGITS:
            return number()
        raise ValueError(f"ký tự không hợp lệ {ch!r} tại vị trí {pos}")

    def term() -> str:
        nonlocal pos
        left = factor()
        while True:
            skip_ws()
            if pos < len(s) and s[pos] == "*":
                pos += 1
                left = combine(left, "*", factor())
            else:
                return left

    def parse_expr() -> str:
        nonlocal pos
        left = term()
        while True:
            skip_ws()
            if pos < len(s) and s[pos] in "+-":
                op = s[pos]
                pos += 1
                left = combine(left, op, term())
            else:
                return left

    result = parse_expr()
    skip_ws()
    if pos != len(s):
        raise ValueError(f"thừa ký tự tại vị trí {pos}")
    return result


def _target_split(row: dict, heldout_families) -> str:
    return "heldout" if row["family"] in heldout_families else row["split"]


def _validate_task_row(row, heldout_families) -> None:
    if not isinstance(row, dict):
        raise ValueError("mỗi dòng phải là dict")
    for key in ("id", "family"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"{key} phải là str khác rỗng")
    if not isinstance(row.get("expr"), str):
        raise ValueError("expr phải là str")
    try:
        expr_fingerprint(row["expr"])
    except (TypeError, ValueError) as error:
        raise ValueError(f"expr không hợp lệ ở {row['id']}: {error}") from error
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
        raise ValueError("prompt phải là danh sách message (dict)")
    split = row.get("split")
    if split not in _SPLITS:
        raise ValueError(f"split không hợp lệ: {split!r}")
    if row["family"] not in heldout_families and split not in ("train_pool", "dev"):
        raise ValueError(f"họ {row['family']} phải có split train_pool hoặc dev")


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if isinstance(heldout_families, str):
        heldout_families = (heldout_families,)
    heldout_families = frozenset(heldout_families)
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là danh sách")
    for row in rows:
        _validate_task_row(row, heldout_families)

    def order(row: dict):
        return (row["id"], _SPLIT_PRIORITY[_target_split(row, heldout_families)],
                json.dumps(row, ensure_ascii=False, sort_keys=True))

    seen_ids, seen_prompts, seen_fps = set(), set(), set()
    out: dict[str, list[dict]] = {name: [] for name in _SPLITS}
    for row in sorted(rows, key=order):
        p_hash = prompt_hash(row["prompt"])
        fp = expr_fingerprint(row["expr"])
        if row["id"] in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        out[_target_split(row, heldout_families)].append(dict(row))
    return out


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1]")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1")
    if G == 1 or p in (0, 1):
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _passrate_table(passrates) -> dict[str, dict]:
    """Kiểm tra từng dòng pass rate và trả dict id -> dòng; ID trùng gây ValueError."""
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là danh sách")
    table: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("mỗi dòng phải là dict")
        for key in ("id", "family"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"{key} phải là str khác rỗng")
        c = row.get("c")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"c phải là int trong [0, 8] ở {row['id']}")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"n phải bằng 8 ở {row['id']}")
        if row["id"] in table:
            raise ValueError(f"ID trùng: {row['id']}")
        table[row["id"]] = row
    return table


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("cần 0 <= lo <= hi <= 8 (int)")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool")
    table = _passrate_table(passrates)

    eligible = sorted((row for row in table.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"chỉ có {len(eligible)} dòng đủ điều kiện, cần {n}")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    groups: dict[str, list[str]] = {}
    for row in eligible:
        groups.setdefault(row["family"], []).append(row["id"])
    cursors = {family: 0 for family in groups}
    selected: list[str] = []
    while len(selected) < n:
        for family in sorted(groups):
            if cursors[family] < len(groups[family]):
                selected.append(groups[family][cursors[family]])
                cursors[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1")
    table = _passrate_table(passrates)
    if not isinstance(ids, (list, tuple)):
        raise ValueError("ids phải là danh sách")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có phần tử lặp")
    for task_id in ids:
        if task_id not in table:
            raise ValueError(f"không có ID {task_id!r} trong passrates")
    if not ids:
        return 0.0
    total = math.fsum(zero_std_prob(table[task_id]["c"] / 8, G) for task_id in ids)
    return total / len(ids)
