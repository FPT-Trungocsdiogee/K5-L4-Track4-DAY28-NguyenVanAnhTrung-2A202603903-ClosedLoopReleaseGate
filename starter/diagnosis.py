"""CP4 · Đếm thành công đúng thống kê (Wilson CI, Quy tắc 3/N, Chạy cặp) và Chẩn đoán nút thắt (Oracle Substitution)."""
from __future__ import annotations

import math
import numpy as np


def rule_of_three_upper_bound(n_runs: int, alpha: float = 0.05) -> float:
    """Cận trên tin cậy (1 - alpha) của xác suất va chạm khi chạy `n_runs` lượt độc lập đều KHÔNG va chạm.

    Công thức chính xác: `p_max = 1 - alpha ** (1 / n_runs)` (xấp xỉ `3 / n_runs` khi alpha = 0.05).
    Ví dụ: `n_runs = 30`, `alpha = 0.05` -> `p_max ≈ 0.0950` (tức vẫn có thể tới ~9,5 % va chạm, không phải 0 %!).
    Ném `ValueError` nếu `n_runs <= 0`.
    """
    # --- 1. Kiểm tra đầu vào ---
    if n_runs <= 0:  # số lượt chạy phải dương
        raise ValueError("n_runs phải nguyên dương")  # báo lỗi đầu vào
    # --- 2. Cận trên chính xác (sửa B3) ---
    return float(1.0 - alpha ** (1.0 / n_runs))  # giải (1 - p)^N = alpha theo p


def wilson_interval(k_success: int, n_total: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson cho tỷ lệ thành công `k_success / n_total`.

    Công thức:
        denom = 1 + z^2 / N
        center = (p_hat + z^2 / (2N)) / denom
        half = (z / denom) * sqrt(p_hat * (1 - p_hat) / N + z^2 / (4 N^2))
    Trả về `(max(0.0, center - half), min(1.0, center + half))`. Ném `ValueError` nếu `n_total <= 0` hoặc `k_success` ngoài `[0, n_total]`.
    """
    # --- 1. Kiểm tra đầu vào ---
    if n_total <= 0 or not 0 <= k_success <= n_total:  # cỡ mẫu dương và số thành công nằm trong [0, N]
        raise ValueError(f"Đầu vào không hợp lệ: k={k_success}, n={n_total}")  # báo lỗi
    # --- 2. Các thành phần công thức ---
    p_hat = k_success / n_total  # tỷ lệ thành công quan sát được
    denom = 1.0 + z ** 2 / n_total  # mẫu số hiệu chỉnh
    center = (p_hat + z ** 2 / (2.0 * n_total)) / denom  # tâm khoảng tin cậy
    half = (z / denom) * math.sqrt(p_hat * (1.0 - p_hat) / n_total + z ** 2 / (4.0 * n_total ** 2))  # nửa độ rộng
    # --- 3. Kẹp vào [0, 1] ---
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))  # (cận dưới, cận trên)


def paired_rollout_diff(v1_pass: np.ndarray, v2_pass: np.ndarray) -> dict:
    """Lập bảng đối chiếu 2×2 khi chạy v1 và v2 trên đúng cùng N kịch bản/seed.

    Trả về dict:
        - "n_pairs"          : N
        - "both_pass"        : số cặp cả v1 và v2 đều đạt
        - "v1_only"          : số cặp v1 đạt nhưng v2 trượt (suy giảm!)
        - "v2_only"          : số cặp v1 trượt nhưng v2 đạt (cải thiện!)
        - "both_fail"        : số cặp cả hai cùng trượt
        - "discordant_pairs" : `v1_only + v2_only` (những cặp cần mở log ra xem)
        - "net_gain_rate"    : `(v2_only - v1_only) / N`
    """
    # --- 1. Chuẩn hoá đầu vào ---
    v1 = np.asarray(v1_pass, dtype=bool)  # kết quả đạt/trượt của v1
    v2 = np.asarray(v2_pass, dtype=bool)  # kết quả đạt/trượt của v2
    if v1.shape != v2.shape:  # ghép cặp đòi hỏi cùng bộ kịch bản
        raise ValueError("v1_pass và v2_pass phải cùng kích thước")  # báo lỗi
    # --- 2. Đếm bốn ô của bảng 2x2 ---
    n = int(v1.size)  # số cặp
    both_pass = int(np.sum(v1 & v2))  # cả hai đạt
    v1_only = int(np.sum(v1 & ~v2))  # chỉ v1 đạt (v2 suy giảm)
    v2_only = int(np.sum(~v1 & v2))  # chỉ v2 đạt (v2 cải thiện)
    both_fail = int(np.sum(~v1 & ~v2))  # cả hai trượt
    # --- 3. Trả kết quả ---
    return {  # gói kết quả
        "n_pairs": n,  # số cặp
        "both_pass": both_pass,  # cả hai đạt
        "v1_only": v1_only,  # suy giảm
        "v2_only": v2_only,  # cải thiện
        "both_fail": both_fail,  # cả hai trượt
        "discordant_pairs": v1_only + v2_only,  # số cặp bất đồng
        "net_gain_rate": float((v2_only - v1_only) / n) if n else 0.0,  # lãi ròng, tránh chia cho 0
    }  # hết dict kết quả


def oracle_bottleneck_attribution(base_rate: float, oracle_rates: dict[str, float]) -> dict:
    """Tìm nút thắt cổ chai lớn nhất bằng phép thay thế từng khối bằng đáp án chuẩn (Oracle Substitution).

    Tham số:
        base_rate    : tỷ lệ thành công vòng kín của cấu hình gốc (ví dụ 0.62).
        oracle_rates : dict `{tên_khối: tỷ_lệ_thành_công_khi_riêng_khối_đó_dùng_oracle}`.

    Trả về dict:
        - "gains"          : dict `{tên_khối: oracle_rate - base_rate}` được sắp xếp theo mức tăng GIẢM DẦN.
        - "top_bottleneck" : tên khối có mức tăng lớn nhất (nếu bằng nhau trong 1e-12 thì ưu tiên theo thứ tự chữ cái).
        - "top_gain"       : mức tăng của `top_bottleneck`.
    """
    # --- 1. Mức tăng khi thay từng khối bằng oracle ---
    raw = {name: float(rate - base_rate) for name, rate in oracle_rates.items()}  # oracle trừ gốc
    # --- 2. Sắp xếp giảm dần, hoà thì theo chữ cái ---
    ordered = sorted(raw, key=lambda name: (-round(raw[name], 12), name))  # làm tròn 12 chữ số để bỏ nhiễu số thực
    gains = {name: raw[name] for name in ordered}  # dict giữ đúng thứ tự đã sắp
    # --- 3. Khối gây nghẽn lớn nhất ---
    top = ordered[0]  # phần tử đầu là khối có mức tăng cao nhất
    return {"gains": gains, "top_bottleneck": top, "top_gain": gains[top]}  # trả kết quả


def scene_cluster_bootstrap_ci(
    ep_success: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 400,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Khoảng tin cậy Bootstrap theo cụm cảnh (Scene-Cluster Bootstrap).

    Khi nhiều lượt chạy/khung đến từ cùng một cảnh đường phố (`cluster_id`), chúng không độc lập.
    Quy tắc lấy mẫu lại:
        1. Lấy danh sách các mã cụm duy nhất đã sắp xếp `uniq = np.unique(cluster_ids)` (số cụm C).
        2. Dùng `rng = np.random.default_rng(seed)` lặp `n_boot` lần:
           chọn có hoàn lại C mã cụm (`rng.choice(uniq, size=C, replace=True)`), gom toàn bộ kết quả
           `ep_success` của các cụm được chọn và tính tỷ lệ thành công trung bình của lượt bootstrap đó.
        3. Trả về `(low, high)` là phân vị `100 * (alpha / 2)` và `100 * (1 - alpha / 2)` của `n_boot` tỷ lệ này.
    """
    # --- 1. Chuẩn hoá đầu vào ---
    success = np.asarray(ep_success, dtype=float)  # 1.0 đạt, 0.0 trượt
    ids = np.asarray(cluster_ids)  # mã cụm cảnh của từng lượt
    # --- 2. Gom lượt chạy theo cụm ---
    uniq = np.unique(ids)  # các mã cụm duy nhất, đã sắp xếp
    members = {c: success[ids == c] for c in uniq}  # kết quả của từng cụm
    # --- 3. Lấy mẫu lại theo cụm ---
    rng = np.random.default_rng(seed)  # bộ sinh số ngẫu nhiên cố định theo seed
    rates = np.empty(n_boot, dtype=float)  # tỷ lệ thành công của từng lượt bootstrap
    for b in range(n_boot):  # lặp n_boot lần
        chosen = rng.choice(uniq, size=len(uniq), replace=True)  # chọn C cụm có hoàn lại
        rates[b] = np.concatenate([members[c] for c in chosen]).mean()  # gộp cả cụm rồi lấy trung bình
    # --- 4. Lấy phân vị ---
    low = float(np.percentile(rates, 100.0 * (alpha / 2.0)))  # cận dưới
    high = float(np.percentile(rates, 100.0 * (1.0 - alpha / 2.0)))  # cận trên
    return (low, high)  # khoảng tin cậy
