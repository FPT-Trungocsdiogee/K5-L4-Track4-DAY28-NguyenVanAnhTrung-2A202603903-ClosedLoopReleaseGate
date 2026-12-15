"""CP2 · Vòng hở (Open-Loop) so với Vòng kín (Closed-Loop) và hiện tượng đảo ngược bảng xếp hạng."""
from __future__ import annotations

import numpy as np


def closed_loop_score(episode: dict) -> float:
    """Tính điểm lái vòng kín của một lượt chạy theo quy tắc tiến độ nhân hệ số phạt.

    Công thức:
        - Nếu `episode["collided"]` là True: điểm bằng `0.0` (nhân hệ số 0, tuyệt đối không chỉ trừ điểm!).
        - Ngược lại:
          `score = progress * (0.7 ** stop_line_violations) * (0.8 ** near_misses) * (0.9 ** hard_brakes)`
          với `progress` trong [0, 1].

    Ví dụ: hoàn thành 90% lộ trình (`progress = 0.90`), vượt vạch dừng 1 lần (`stop_line_violations = 1`),
    không suýt va, không phanh gắt, không va chạm -> `0.90 * 0.7 = 0.63`.
    """
    # --- 1. Va chạm nhân hệ số 0 (sửa B2) ---
    if bool(episode.get("collided", False)):  # lượt chạy có va chạm
        return 0.0  # điểm bằng 0 tuyệt đối, không chỉ trừ điểm
    # --- 2. Đọc tiến độ và số lỗi ---
    prog = float(np.clip(episode.get("progress", 0.0), 0.0, 1.0))  # tiến độ kẹp trong [0, 1]
    stop_v = int(episode.get("stop_line_violations", 0))  # số lần vượt vạch dừng
    near_m = int(episode.get("near_misses", 0))  # số lần suýt va
    hard_b = int(episode.get("hard_brakes", 0))  # số lần phanh gắt
    # --- 3. Nhân các hệ số phạt ---
    penalty = (0.7 ** stop_v) * (0.8 ** near_m) * (0.9 ** hard_b)  # mỗi lỗi nhân thêm một hệ số nhỏ hơn 1
    return float(prog * penalty)  # điểm cuối = tiến độ x hệ số phạt


def open_loop_ade(pred_trajs: np.ndarray, gt_trajs: np.ndarray) -> float:
    """Tính sai số dịch chuyển trung bình vòng hở (L2 / ADE) qua N cửa sổ và H mốc thời gian (1, 2, 3 s).

    Với quỹ đạo dọc 1 chiều (N, H), khoảng cách L2 tại mỗi mốc h chính là `|pred[i, h] - gt[i, h]|`
    (nếu đầu vào 2 chiều (N, H, 2) thì là chuẩn Euclid dọc trục cuối). Hàm hỗ trợ cả (N, H) và (N, H, D).
    """
    # --- 1. Chuẩn hoá đầu vào ---
    pred = np.asarray(pred_trajs, dtype=float)  # quỹ đạo dự đoán (N, H) hoặc (N, H, D)
    gt = np.asarray(gt_trajs, dtype=float)  # quỹ đạo thật trong nhật ký
    # --- 2. Kiểm tra kích thước ---
    if pred.shape != gt.shape:  # hai mảng phải khớp nhau
        raise ValueError(f"Khác kích thước: {pred.shape} và {gt.shape}")  # tránh numpy tự broadcast ra kết quả sai
    # --- 3. Khoảng cách L2 tại từng mốc thời gian ---
    diff = pred - gt  # độ lệch từng mốc
    dist = np.linalg.norm(diff, axis=-1) if diff.ndim == 3 else np.abs(diff)  # 2D+: chuẩn Euclid; 1D: trị tuyệt đối
    # --- 4. Lấy trung bình ---
    return float(dist.mean())  # ADE = trung bình trên mọi cửa sổ và mọi mốc


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Gán hạng 1..K theo giá trị tăng dần (xử lý giá trị trùng bằng hạng trung bình)."""
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(values[order[j + 1]] - values[order[i]]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks


def rank_reversal_summary(
    open_loop_l2: dict[str, float],
    closed_loop_scores: dict[str, float],
) -> dict:
    """Đối chiếu bảng xếp hạng vòng hở (L2 nhỏ nhất = hạng 1) với vòng kín (điểm lớn nhất = hạng 1).

    Trả về dict:
        - "open_loop_ranking"   : danh sách tên planner từ tốt nhất đến tệ nhất theo vòng hở (L2 tăng dần).
        - "closed_loop_ranking" : danh sách tên planner từ tốt nhất đến tệ nhất theo vòng kín (score giảm dần).
        - "open_loop_winner"    : phần tử đầu của open_loop_ranking.
        - "closed_loop_winner"  : phần tử đầu của closed_loop_ranking.
        - "winner_reversed"     : bool (`open_loop_winner != closed_loop_winner`).
        - "spearman_goodness_corr" : tương quan hạng Spearman trong [-1, 1] giữa độ tốt vòng hở (hạng 1 tốt nhất)
                                     và độ tốt vòng kín (hạng 1 tốt nhất). Giá trị âm hoặc gần 0 cho thấy hai bảng lệch nhau!
    """
    # --- 1. Chọn planner có ở cả hai bảng ---
    names = sorted(n for n in open_loop_l2 if n in closed_loop_scores)  # sắp chữ cái để kết quả cố định
    # --- 2. Xếp hạng hai bảng ---
    open_rank_list = sorted(names, key=lambda n: open_loop_l2[n])  # vòng hở: L2 nhỏ nhất đứng đầu
    closed_rank_list = sorted(names, key=lambda n: -closed_loop_scores[n])  # vòng kín: điểm lớn nhất đứng đầu
    # --- 3. Hạng số, cùng quy ước 1 = tốt nhất ---
    open_ranks = _average_ranks(np.array([open_loop_l2[n] for n in names], dtype=float))  # L2 tăng dần
    closed_ranks = _average_ranks(np.array([-closed_loop_scores[n] for n in names], dtype=float))  # đảo dấu điểm
    # --- 4. Tương quan Spearman (Pearson trên hạng) ---
    if len(names) > 1 and np.ptp(open_ranks) > 0 and np.ptp(closed_ranks) > 0:  # cần ít nhất 2 hạng khác nhau
        rho = float(np.corrcoef(open_ranks, closed_ranks)[0, 1])  # hệ số tương quan giữa hai dãy hạng
    else:  # không đủ dữ liệu biến thiên
        rho = 0.0  # tương quan không xác định, quy về 0
    # --- 5. Trả kết quả ---
    return {  # gói kết quả
        "open_loop_ranking": open_rank_list,  # thứ tự vòng hở
        "closed_loop_ranking": closed_rank_list,  # thứ tự vòng kín
        "open_loop_winner": open_rank_list[0],  # quán quân vòng hở
        "closed_loop_winner": closed_rank_list[0],  # quán quân vòng kín
        "winner_reversed": bool(open_rank_list[0] != closed_rank_list[0]),  # quán quân có bị đảo không
        "spearman_goodness_corr": rho,  # độ đồng thuận giữa hai bảng
    }  # hết dict kết quả
