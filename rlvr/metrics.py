"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from fractions import Fraction

_QUANTILES = (Fraction(25, 1000), Fraction(975, 1000))  # 2.5% và 97.5%, tính chính xác bằng phân số
_SUMMARY_KEYS = ("greedy_accuracy", "format_rate", "truncation_rate", "mean_length")


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_name(value) -> bool:
    return isinstance(value, str) and bool(value)


def _mean(values) -> float:
    values = list(values)
    return math.fsum(values) / len(values)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int (không nhận bool)")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("cần 1 <= k <= n và 0 <= c <= n")
    if n - c < k:
        return 1.0  # không thể rút k mẫu mà toàn sai
    # 1 - P(k mẫu rút không hoàn lại đều sai)
    return float(1 - Fraction(math.comb(n - c, k), math.comb(n, k)))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    for data in (a, b, families):
        if not isinstance(data, dict):
            raise ValueError("a, b, families phải là dict")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("ba dict phải có cùng tập ID, ít nhất một ID")
    if not all(_is_name(task_id) for task_id in ids):
        raise ValueError("ID phải là str khác rỗng")
    if not all(_is_finite(a[i]) and _is_finite(b[i]) for i in ids):
        raise ValueError("a và b chỉ chứa số hữu hạn")
    if not all(_is_name(families[i]) for i in ids):
        raise ValueError("tên họ phải là str khác rỗng")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters phải là int dương")
    if not _is_int(seed):
        raise ValueError("seed phải là int")

    # Gom delta theo họ; sắp họ rồi ID để kết quả không phụ thuộc thứ tự dict đầu vào.
    by_family: dict[str, list[float]] = {}
    for task_id in sorted(ids):
        by_family.setdefault(families[task_id], []).append(a[task_id] - b[task_id])
    strata = [by_family[name] for name in sorted(by_family)]
    total = sum(len(deltas) for deltas in strata)
    point = math.fsum(d for deltas in strata for d in deltas) / total

    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = []
        for deltas in strata:  # lấy lại mẫu trong từng họ, cùng ID cho a và b (ghép cặp)
            m = len(deltas)
            drawn.extend(deltas[rng.randrange(m)] for _ in range(m))
        means.append(math.fsum(drawn) / total)
    means.sort()
    lo, hi = (means[math.ceil(p * iters) - 1] for p in _QUANTILES)  # nearest-rank, không nội suy
    return point, lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list")
    if isinstance(k_list, (str, bytes)) or not hasattr(k_list, "__iter__"):
        raise ValueError("k_list phải là dãy int dương")
    k_list = list(k_list)
    if not k_list or not all(_is_int(k) and k >= 1 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải là dãy int dương, không trùng")
    if not rows:
        return {}

    pairs: dict[tuple[str, str], dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("mỗi dòng phải là dict")
        for key in ("checkpoint", "family", "id"):
            if not _is_name(row.get(key)):
                raise ValueError(f"{key} phải là str khác rỗng")
        if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
            raise ValueError("sample_idx phải là int không âm")
        for key in ("greedy", "formatted", "truncated"):
            if not isinstance(row.get(key), bool):
                raise ValueError(f"{key} phải là bool")
        if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1")
        if not _is_int(row.get("length")) or row["length"] < 0:
            raise ValueError("length phải là int không âm")
        pair = pairs.setdefault((row["checkpoint"], row["id"]),
                                {"family": row["family"], "indices": set(), "greedy": 0, "sampled": []})
        if pair["family"] != row["family"]:
            raise ValueError(f"ID {row['id']} có nhiều họ trong checkpoint {row['checkpoint']}")
        if row["sample_idx"] in pair["indices"]:
            raise ValueError(f"trùng sample_idx ở {row['checkpoint']}/{row['id']}")
        pair["indices"].add(row["sample_idx"])
        if row["greedy"]:
            pair["greedy"] += 1
        else:
            pair["sampled"].append(row["correct"])
    for (checkpoint, task_id), pair in pairs.items():
        if pair["greedy"] != 1 or not pair["sampled"]:
            raise ValueError(f"{checkpoint}/{task_id} cần đúng một greedy và ít nhất một mẫu thường")
        if max(k_list) > len(pair["sampled"]):
            raise ValueError(f"k vượt số mẫu thường ở {checkpoint}/{task_id}")

    def block(subset_rows, subset_pairs) -> dict:
        result = {}
        for k in k_list:  # pass@k: trung bình đều theo ID, chỉ trên mẫu thường
            result[f"pass_at_{k}"] = _mean(pass_at_k(len(p["sampled"]), sum(p["sampled"]), k)
                                           for p in subset_pairs)
        result["greedy_accuracy"] = _mean(r["correct"] for r in subset_rows if r["greedy"])
        result["format_rate"] = _mean(float(r["formatted"]) for r in subset_rows)
        result["truncation_rate"] = _mean(float(r["truncated"]) for r in subset_rows)
        result["mean_length"] = _mean(r["length"] for r in subset_rows)
        return result

    summaries = {}
    for checkpoint in sorted({r["checkpoint"] for r in rows}):
        ck_rows = [r for r in rows if r["checkpoint"] == checkpoint]
        ck_pairs = {key: p for key, p in pairs.items() if key[0] == checkpoint}
        summary = block(ck_rows, ck_pairs.values())
        summary["by_family"] = {
            family: block([r for r in ck_rows if r["family"] == family],
                          [p for p in ck_pairs.values() if p["family"] == family])
            for family in sorted({r["family"] for r in ck_rows})
        }
        summaries[checkpoint] = summary
    return summaries
