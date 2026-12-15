"""CP3 · Chỉ số nguy hiểm TTC, độ bao phủ ô miền vận hành (Coverage) và tác nhân phản ứng (Reactive Agents)."""
from __future__ import annotations

import numpy as np


def min_ttc(gaps_m: np.ndarray, ego_speeds: np.ndarray, lead_speeds: np.ndarray) -> float:
    """Tính thời gian đến va chạm nhỏ nhất (minimum Time-To-Collision, giây) dọc theo một lượt chạy.

    Quy tắc:
        - Nếu mảng rỗng: trả `float("inf")`.
        - Nếu có bất kỳ thời điểm nào `gaps_m <= 0.0`: đã chạm, trả `0.0`.
        - Tại các thời điểm tốc độ tiếp cận `v_close = ego_speeds - lead_speeds > 1e-6`:
          `ttc = gaps_m / v_close`. Các thời điểm không tiến lại gần (`v_close <= 1e-6`) có `ttc = inf`.
        - Trả về giá trị nhỏ nhất của `ttc`.

    Ví dụ: gap = [4.0, 3.0], ego = [2.0, 2.0], lead = [0.5, 0.5] -> v_close = 1.5 -> min_ttc = 3.0 / 1.5 = 2.0 s.
    """
    # --- 1. Chuẩn hoá đầu vào ---
    gaps = np.asarray(gaps_m, dtype=float)  # khoảng hở theo thời gian
    v_close = np.asarray(ego_speeds, dtype=float) - np.asarray(lead_speeds, dtype=float)  # tốc độ tiếp cận
    # --- 2. Ca biên ---
    if gaps.size == 0:  # không có mẫu nào
        return float("inf")  # không có nguy cơ
    if np.any(gaps <= 0.0):  # đã chạm ít nhất một lần
        return 0.0  # TTC bằng 0
    # --- 3. Chỉ xét lúc đang tiến lại gần ---
    closing = v_close > 1e-6  # mặt nạ các thời điểm đang áp sát
    if not np.any(closing):  # không lúc nào áp sát
        return float("inf")  # TTC vô cùng
    # --- 4. TTC nhỏ nhất ---
    return float(np.min(gaps[closing] / v_close[closing]))  # khoảng hở chia tốc độ tiếp cận


def scenario_grid_coverage(
    log_params: np.ndarray,
    gap_bins: np.ndarray,
    speed_bins: np.ndarray,
) -> dict:
    """Đo độ bao phủ miền vận hành theo số ô tham số có dữ liệu, không đếm tổng số đoạn log.

    Tham số:
        log_params : mảng (N, 2) gồm các cặp `(gap_m, speed_mps)` khai thác từ nhật ký.
        gap_bins   : mảng tăng dần dài G + 1 định nghĩa G khoảng dọc trục khoảng hở.
        speed_bins : mảng tăng dần dài S + 1 định nghĩa S khoảng dọc trục tốc độ.
                     (Dùng quy ước `np.histogram2d`: ô cuối cùng gồm cả biên phải).

    Trả về dict:
        - "total_cells"    : G * S
        - "covered_cells"  : số ô có ít nhất 1 sự kiện trong log
        - "empty_cells"    : số ô chưa có sự kiện nào (cần dựng thêm bằng mô phỏng)
        - "coverage_ratio" : covered_cells / total_cells
    """
    # --- 1. Chuẩn hoá đầu vào ---
    params = np.asarray(log_params, dtype=float).reshape(-1, 2)  # mỗi dòng là (gap_m, speed_mps)
    # --- 2. Đếm sự kiện theo ô 2 chiều ---
    hist, _, _ = np.histogram2d(params[:, 0], params[:, 1], bins=[gap_bins, speed_bins])  # bảng G x S
    # --- 3. Đếm số ô có dữ liệu ---
    total = int(hist.size)  # tổng số ô
    covered = int(np.count_nonzero(hist))  # số ô có ít nhất một sự kiện
    # --- 4. Trả kết quả ---
    return {  # gói kết quả
        "total_cells": total,  # tổng số ô
        "covered_cells": covered,  # số ô đã phủ
        "empty_cells": total - covered,  # số ô còn trống
        "coverage_ratio": float(covered / total),  # tỷ lệ phủ
    }  # hết dict kết quả


def compare_agent_modes(replay_episodes: list[dict], reactive_episodes: list[dict]) -> dict:
    """So sánh kết luận vòng kín khi xe/người phía sau phát lại cứng (replay) so với biết phản ứng (reactive).

    Mỗi phần tử trong danh sách là kết quả trả về từ `lib.sim.run_episode`.
    Trả về dict:
        - "n_episodes"                   : tổng số lượt
        - "replay_total_collisions"      : số lượt có `collided == True` ở chế độ replay
        - "replay_rear_collisions"       : số lượt có `rear_collision == True` ở chế độ replay
        - "reactive_total_collisions"    : số lượt có `collided == True` ở chế độ reactive
        - "reactive_rear_collisions"     : số lượt có `rear_collision == True` ở chế độ reactive
        - "false_rear_collisions_removed": `replay_rear_collisions - reactive_rear_collisions`
    """
    # --- 1. Hàm phụ đếm số lượt có cờ bật ---
    def count(episodes: list[dict], key: str) -> int:  # đếm theo tên cờ
        return sum(1 for ep in episodes if ep[key])  # cộng 1 cho mỗi lượt có cờ True
    # --- 2. Đếm va chạm đuôi ở hai chế độ ---
    replay_rear = count(replay_episodes, "rear_collision")  # va chạm đuôi khi phát lại cứng
    reactive_rear = count(reactive_episodes, "rear_collision")  # va chạm đuôi khi tác nhân biết phản ứng
    # --- 3. Trả kết quả ---
    return {  # gói kết quả
        "n_episodes": len(replay_episodes),  # tổng số lượt
        "replay_total_collisions": count(replay_episodes, "collided"),  # mọi va chạm ở replay
        "replay_rear_collisions": replay_rear,  # va chạm đuôi ở replay
        "reactive_total_collisions": count(reactive_episodes, "collided"),  # mọi va chạm ở reactive
        "reactive_rear_collisions": reactive_rear,  # va chạm đuôi ở reactive
        "false_rear_collisions_removed": replay_rear - reactive_rear,  # số va chạm đuôi giả đã loại
    }  # hết dict kết quả


def find_failure_boundary(
    planner: str,
    gaps_grid: np.ndarray,
    delays_ms: np.ndarray,
    run_episode_fn,
) -> dict:
    """Quét lưới kịch bản 2 chiều `(delay_ms × gap_cut)` trực tiếp trên trình mô phỏng để tìm biên an toàn.

    Với mỗi mức độ trễ `d_ms` trong `delays_ms` và mỗi khoảng hở `g` trong `gaps_grid` (đã sắp xếp tăng dần):
        Chạy `run_episode_fn(planner, {"v_init": 1.85, "t_cut": 2.0, "gap_cut": float(g), "v_lead": 0.05}, extra_delay_s=d_ms / 1000.0)`.
    Định nghĩa **biên khoảng hở an toàn tối thiểu `gap_crit(d_ms)`**:
        Là giá trị `g` NHỎ NHẤT trong `gaps_grid` sao cho TẤT CẢ các ô có khoảng hở `>= g` ở cùng mức `d_ms`
        đều không va chạm (`collided == False`). Nếu ngay cả khoảng hở lớn nhất cũng va chạm thì ghi `float("inf")`.

    Trả về dict:
        - "crash_matrix"   : mảng (len(delays_ms), len(gaps_grid)) gồm 1.0 (va chạm) và 0.0 (an toàn)
        - "crash_rate"     : tỷ lệ ô va chạm trên toàn lưới
        - "critical_gaps"  : list[float] dài len(delays_ms) chứa `gap_crit` ứng với từng mức trễ
    """
    # --- 1. Khởi tạo lưới ---
    gaps = np.asarray(gaps_grid, dtype=float)  # các khoảng hở, đã sắp tăng dần
    delays = np.asarray(delays_ms, dtype=float)  # các mức trễ (ms)
    crash = np.zeros((len(delays), len(gaps)), dtype=float)  # 1.0 là va chạm, 0.0 là an toàn
    # --- 2. Chạy mô phỏng từng ô ---
    for i, d_ms in enumerate(delays):  # mỗi hàng là một mức trễ
        for j, gap in enumerate(gaps):  # mỗi cột là một khoảng hở
            scenario = {"v_init": 1.85, "t_cut": 2.0, "gap_cut": float(gap), "v_lead": 0.05}  # ca cắt ngang chuẩn
            result = run_episode_fn(planner, scenario, extra_delay_s=float(d_ms) / 1000.0)  # đổi ms sang giây
            crash[i, j] = 1.0 if result["collided"] else 0.0  # ghi kết quả ô
    # --- 3. Tìm biên an toàn cho từng mức trễ ---
    critical = []  # gap_crit ứng với từng mức trễ
    for row in crash:  # xét từng hàng
        gap_crit = float("inf")  # mặc định: khoảng hở lớn nhất cũng va chạm
        for j in range(len(gaps) - 1, -1, -1):  # duyệt từ khoảng hở lớn về nhỏ
            if row[j] > 0.0:  # gặp ô va chạm đầu tiên
                break  # các khoảng nhỏ hơn không còn được coi là an toàn
            gap_crit = float(gaps[j])  # cả đoạn từ đây trở lên đều an toàn
        critical.append(gap_crit)  # lưu biên của mức trễ này
    # --- 4. Trả kết quả ---
    return {"crash_matrix": crash, "crash_rate": float(crash.mean()), "critical_gaps": critical}  # ma trận, tỷ lệ, biên
