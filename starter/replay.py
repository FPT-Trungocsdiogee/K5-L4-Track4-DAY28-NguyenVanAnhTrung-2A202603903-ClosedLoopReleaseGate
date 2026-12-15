"""CP1 · Phát lại nhật ký (Log Replay): thẻ kê khai, so khớp có dung sai, trễ thời gian thực và kiểm toán lát cắt."""
from __future__ import annotations

import numpy as np

REQUIRED_MANIFEST_KEYS = ("run_id", "log_sha256", "code_commit", "model_sha256", "calib_id", "seed")


def realtime_drop_rate(latencies_ms: np.ndarray, budget_ms: float = 33.3) -> float:
    """Tính tỷ lệ khung hình bị rớt (vượt ngân sách chu kỳ thời gian thực, mặc định 33.3 ms ở 30 Hz).

    Lưu ý: độ trễ trung bình 27 ms có thể vẫn dưới 33.3 ms, nhưng các khung đông người
    vọt lên 42 ms vẫn bị rớt khung khi phát theo thời gian thực!
    Ví dụ: latencies_ms = [20.0, 25.0, 40.0, 22.0] -> 1/4 khung vượt 33.3 ms -> trả về 0.25.
    """
    # --- 1. Chuẩn hoá đầu vào ---
    lat = np.asarray(latencies_ms, dtype=float).ravel()  # đưa độ trễ về mảng số thực 1 chiều
    # --- 2. Ca biên: không có khung nào ---
    if len(lat) == 0:  # mảng rỗng
        return 0.0  # không có khung thì không rớt khung
    # --- 3. Đếm từng khung vượt ngân sách (sửa B1) ---
    dropped = lat > budget_ms  # đánh dấu True cho từng khung chậm hơn ngân sách (không lấy trung bình trước)
    return float(np.mean(dropped))  # tỷ lệ True chính là tỷ lệ khung bị rớt


def validate_manifest(manifest: dict) -> dict:
    """Kiểm tra thẻ kê khai lần chạy (run manifest) có đủ 6 trường bắt buộc trong REQUIRED_MANIFEST_KEYS.

    Một trường được coi là thiếu nếu không có trong `manifest`, có giá trị `None`, hoặc là chuỗi rỗng sau `.strip()`.
    Trả về `{"valid": bool, "missing": list[str]}` (danh sách `missing` giữ đúng thứ tự trong REQUIRED_MANIFEST_KEYS).
    """
    # --- 1. Chuẩn bị danh sách trường thiếu ---
    missing = []  # tên các trường thiếu, theo đúng thứ tự bắt buộc
    # --- 2. Duyệt từng trường bắt buộc ---
    for key in REQUIRED_MANIFEST_KEYS:  # duyệt theo thứ tự khai báo
        value = manifest.get(key)  # không có khoá thì nhận None
        is_blank = isinstance(value, str) and not value.strip()  # chuỗi rỗng hoặc chỉ có khoảng trắng
        if value is None or is_blank:  # seed = 0 vẫn hợp lệ vì chỉ xét None và chuỗi trống
            missing.append(key)  # ghi nhận trường thiếu
    # --- 3. Trả kết quả ---
    return {"valid": not missing, "missing": missing}  # hợp lệ khi không thiếu trường nào


def compare_replay_outputs(
    ref_scores: np.ndarray,
    new_scores: np.ndarray,
    atol: float = 1e-4,
) -> dict:
    """So khớp hai lần phát lại cùng nhật ký có dung sai số thực `atol`.

    Trả về dict:
        - "within_tol"     : bool (True nếu mọi phần tử đều có |new - ref| <= atol).
        - "max_abs_diff"   : float (sai khác tuyệt đối lớn nhất; 0.0 nếu mảng rỗng).
        - "mismatch_ratio" : float (tỷ lệ phần tử có |new - ref| > atol).
    Nếu hai mảng khác kích thước thì ném `ValueError`.
    """
    # --- 1. Chuẩn hoá đầu vào ---
    ref = np.asarray(ref_scores, dtype=float)  # điểm của lần phát lại tham chiếu
    new = np.asarray(new_scores, dtype=float)  # điểm của lần phát lại mới
    # --- 2. Kiểm tra kích thước ---
    if ref.shape != new.shape:  # hai lần chạy phải cùng số phần tử
        raise ValueError(f"Khác kích thước: {ref.shape} và {new.shape}")  # không thể so khớp
    # --- 3. Ca biên: mảng rỗng ---
    if ref.size == 0:  # không có gì để so
        return {"within_tol": True, "max_abs_diff": 0.0, "mismatch_ratio": 0.0}  # coi như khớp
    # --- 4. So khớp có dung sai ---
    diff = np.abs(new - ref)  # sai khác tuyệt đối từng phần tử
    mismatch = ~(diff <= atol)  # phủ định của "<= atol" để NaN cũng bị tính là lệch
    # --- 5. Trả kết quả ---
    return {  # gói ba chỉ số
        "within_tol": bool(not mismatch.any()),  # True khi không phần tử nào lệch
        "max_abs_diff": float(diff.max()),  # sai khác lớn nhất
        "mismatch_ratio": float(mismatch.mean()),  # tỷ lệ phần tử lệch
    }  # hết dict kết quả


def perception_slice_diff(
    v1_recalls: dict[str, float],
    v2_recalls: dict[str, float],
    max_regression: float = 0.02,
) -> dict:
    """So sánh Recall từng lát cắt khi chỉ đổi khối nhận thức trên kho log phát lại.

    Trả về dict:
        - "deltas"           : dict {slice_name: float(v2 - v1)} trên các khoá chung.
        - "min_delta"        : giá trị delta nhỏ nhất (tệ nhất) qua các lát cắt.
        - "regressed_slices" : danh sách tên lát cắt (sắp xếp chữ cái) bị tụt quá ngưỡng (`delta < -max_regression`).
        - "mean_delta"       : trung bình cộng các delta.
    """
    # --- 1. Tính delta trên các lát cắt chung ---
    deltas = {name: float(v2_recalls[name] - v1_recalls[name]) for name in v1_recalls if name in v2_recalls}  # v2 trừ v1
    # --- 2. Lọc lát cắt suy giảm quá ngưỡng ---
    limit = -max_regression - 1e-12  # nới 1e-12 để sai số số thực không làm mức tụt đúng bằng ngưỡng bị tính là vượt
    regressed = sorted(name for name, d in deltas.items() if d < limit)  # tên các lát cắt tụt, theo chữ cái
    # --- 3. Thống kê tổng hợp ---
    values = list(deltas.values())  # gom các delta để tính min và trung bình
    return {  # gói kết quả
        "deltas": deltas,  # delta từng lát cắt
        "min_delta": float(min(values)) if values else 0.0,  # lát cắt tệ nhất (0.0 nếu không có lát chung)
        "regressed_slices": regressed,  # danh sách lát cắt bị suy giảm
        "mean_delta": float(np.mean(values)) if values else 0.0,  # trung bình delta
    }  # hết dict kết quả
