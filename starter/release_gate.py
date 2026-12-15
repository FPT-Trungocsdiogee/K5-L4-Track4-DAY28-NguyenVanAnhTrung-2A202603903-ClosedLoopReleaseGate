"""CP5 · Cổng phát hành tự động 6 quy tắc, kiểm định suy giảm độ trễ và thiết kế lá chắn an toàn."""
from __future__ import annotations

import numpy as np


def stress_degradation_drop(success_0ms: float, success_200ms: float) -> float:
    """Tính mức suy giảm tỷ lệ thành công khi tăng thêm 200 ms độ trễ toàn chuỗi.

    Giá trị DƯƠNG nghĩa là hệ thống bị tụt hiệu năng dưới áp lực độ trễ (ví dụ 0.90 -> 0.58 => drop = +0.32).
    """
    # --- 1. Mức tụt = trước trừ sau (sửa B4) ---
    return float(success_0ms) - float(success_200ms)  # dương nghĩa là hiệu năng bị tụt khi thêm trễ


def evaluate_release_gate(evidence: dict, thresholds: dict) -> dict:
    """Chấm một gói ứng viên qua cổng phát hành 6 quy tắc đã chốt trước khi đo.

    Các trường trong `evidence`:
        - `manifest_valid`          (bool)
        - `replay_within_tol`       (bool)
        - `frame_drop_rate`         (float)
        - `min_slice_delta`         (float, ví dụ -0.07 nghĩa là có lát cắt tụt 7 điểm %)
        - `closed_loop_wilson_low`  (float, cận dưới 95 % Wilson của tỷ lệ thành công vòng kín)
        - `reactive_grid_crash_rate`(float, tỷ lệ ô va chạm trên lưới kịch bản với tác nhân phản ứng)
        - `stress_200ms_success`    (float, tỷ lệ thành công vòng kín khi cộng thêm 200 ms độ trễ)

    Sáu quy tắc cần kiểm tra (theo đúng tên khoá):
        - `R1_replay_reproducible`: `manifest_valid and replay_within_tol`
        - `R2_realtime_latency`   : `frame_drop_rate <= thresholds["max_frame_drop_rate"]`
        - `R3_slice_non_regression`: `min_slice_delta >= -thresholds["max_slice_regression"]`
        - `R4_closed_loop_wilson` : `closed_loop_wilson_low >= thresholds["min_wilson_low"]`
        - `R5_scenario_grid_safety`: `reactive_grid_crash_rate <= thresholds["max_grid_crash_rate"]`
        - `R6_latency_robustness` : `stress_200ms_success >= thresholds["min_stress_200ms_success"]`

    Quy tắc ra quyết định `decision`:
        1. `"ROLLBACK"` (chặn khẩn cấp) nếu suy giảm nghiêm trọng:
           `min_slice_delta < thresholds["rollback_slice_delta"]` HOẶC
           `reactive_grid_crash_rate > thresholds["rollback_crash_rate"]`.
        2. `"PROMOTE"` nếu không rơi vào ROLLBACK và **cả 6 quy tắc đều True**.
        3. `"HOLD"` trong các trường hợp còn lại (giữ lại để bổ sung dữ liệu / chạy bóng).

    Trả về `{"passed_all": bool, "rules": dict[str, bool], "failed_rules": list[str], "decision": str}`.
    """
    # --- 1. Chấm sáu quy tắc ---
    rules = {  # mỗi khoá là một quy tắc, True là đạt
        "R1_replay_reproducible": bool(evidence["manifest_valid"] and evidence["replay_within_tol"]),  # tái lập được
        "R2_realtime_latency": bool(evidence["frame_drop_rate"] <= thresholds["max_frame_drop_rate"]),  # ít rớt khung
        "R3_slice_non_regression": bool(evidence["min_slice_delta"] >= -thresholds["max_slice_regression"] - 1e-12),  # không lát nào tụt quá ngưỡng (nới sai số số thực)
        "R4_closed_loop_wilson": bool(evidence["closed_loop_wilson_low"] >= thresholds["min_wilson_low"]),  # cận dưới Wilson đủ cao
        "R5_scenario_grid_safety": bool(evidence["reactive_grid_crash_rate"] <= thresholds["max_grid_crash_rate"]),  # lưới kịch bản an toàn
        "R6_latency_robustness": bool(evidence["stress_200ms_success"] >= thresholds["min_stress_200ms_success"]),  # chịu được thêm 200 ms
    }  # hết bảng quy tắc
    # --- 2. Tổng hợp quy tắc trượt ---
    failed = [name for name, ok in rules.items() if not ok]  # tên các quy tắc không đạt
    passed_all = not failed  # đạt hết khi danh sách trượt rỗng
    # --- 3. Điều kiện chặn khẩn cấp (xét trước) ---
    severe_slice = evidence["min_slice_delta"] < thresholds["rollback_slice_delta"]  # lát cắt tụt nghiêm trọng
    severe_crash = evidence["reactive_grid_crash_rate"] > thresholds["rollback_crash_rate"]  # va chạm quá nhiều
    # --- 4. Ra quyết định ---
    if severe_slice or severe_crash:  # chỉ cần một điều kiện nghiêm trọng
        decision = "ROLLBACK"  # chặn khẩn cấp
    elif passed_all:  # không nghiêm trọng và đạt cả sáu
        decision = "PROMOTE"  # cho phát hành
    else:  # còn lại
        decision = "HOLD"  # giữ lại để bổ sung bằng chứng
    return {"passed_all": passed_all, "rules": rules, "failed_rules": failed, "decision": decision}  # trả kết quả


def choose_release_plan(candidate_reports: dict[str, dict]) -> dict:
    """Chọn phương án phát hành từ bảng kết quả cổng của các ứng viên.

    Mỗi mục `candidate_reports[name]` có dạng:
        `{"gate": <kết quả từ evaluate_release_gate>, "closed_loop_wilson_low": float}`.

    Quy tắc:
        - Nhóm đạt cổng (`promoted`): các ứng viên có `gate["decision"] == "PROMOTE"`.
        - Nếu có ít nhất 1 ứng viên đạt cổng: chọn ứng viên có `closed_loop_wilson_low` cao nhất
          (nếu bằng nhau trong 1e-12 thì ưu tiên theo thứ tự chữ cái tên ứng viên), đặt `action = "PROMOTE"`.
        - Nếu KHÔNG có ứng viên nào đạt cổng: giữ nguyên bản đang chạy `selected_candidate = "keep_v1"`,
          đặt `action = "HOLD_ALL"`.

    Trả về dict:
        `{"selected_candidate": str, "action": str, "promoted_candidates": list[str], "blocked_candidates": list[str]}`.
    """
    # --- 1. Phân nhóm ứng viên ---
    promoted = [n for n, r in candidate_reports.items() if r["gate"]["decision"] == "PROMOTE"]  # đạt cổng
    blocked = [n for n in candidate_reports if n not in promoted]  # bị chặn (HOLD hoặc ROLLBACK)
    # --- 2. Chọn ứng viên tốt nhất hoặc giữ bản cũ ---
    if promoted:  # có ít nhất một ứng viên đạt
        best_low = max(candidate_reports[n]["closed_loop_wilson_low"] for n in promoted)  # cận dưới Wilson cao nhất
        tied = [n for n in promoted if candidate_reports[n]["closed_loop_wilson_low"] >= best_low - 1e-12]  # nhóm hoà
        selected, action = min(tied), "PROMOTE"  # hoà thì lấy tên đứng trước theo chữ cái
    else:  # không ứng viên nào đạt
        selected, action = "keep_v1", "HOLD_ALL"  # giữ bản đang chạy
    # --- 3. Trả kết quả ---
    return {  # gói kết quả
        "selected_candidate": selected,  # phương án được chọn
        "action": action,  # hành động
        "promoted_candidates": promoted,  # danh sách đạt
        "blocked_candidates": blocked,  # danh sách bị chặn
    }  # hết dict kết quả


def tune_safety_shield(tuning_scenarios: list[dict], run_episode_fn) -> dict:
    """Tinh chỉnh tham số lá chắn an toàn vòng kín `(shield_ttc_s, shield_brake)` bọc quanh `PercMLP` trên tập tuning.

    Mục tiêu thực chiến: `PercMLP` bị trần phanh yếu nên va chạm ở các ca cắt ngang sát.
    Thay vì bỏ hẳn `PercMLP`, hãy chọn cặp `(shield_ttc_s, shield_brake)` trên tập `tuning_scenarios`
    sao cho khi chạy `run_episode_fn("PercMLP", sc, follower_mode="reactive", shield_ttc_s=ttc, shield_brake=brk)`:
        1. Tỷ lệ va chạm (`collision_rate`) thấp nhất (lý tưởng = `0.0`).
        2. Trong các cặp đạt `collision_rate` nhỏ nhất, tối đa hoá điểm trung bình (`mean_score`, trong đó
           mỗi lượt không va chạm tính `progress * (0.8 ** near_misses) * (0.9 ** hard_brakes)` và va chạm = `0.0`)
           để tránh đặt `shield_ttc_s` quá lớn làm robot phanh gắt liên tục!

    Gợi ý không gian tìm kiếm: `shield_ttc_s` trong `[0.8, 1.1, 1.4, 1.8, 2.4]`, `shield_brake` trong `[1.6, 2.0, 2.3]`.
    Quy tắc hoà: nếu hai cặp có cùng `collision_rate` và cùng `mean_score` (chênh không quá `1e-9`), giữ cặp xuất hiện
    TRƯỚC khi duyệt lưới (vòng ngoài `shield_ttc_s` tăng dần, vòng trong `shield_brake` tăng dần).

    Sự thật về mô phỏng (đọc từ `lib/sim.py`, `run_episode`), để bạn không phải đoán:
        - Lá chắn chỉ chạy khi bộ nhận thức đang thấy vật cản; TTC cảm nhận = `obs_gap / (v_ego - obs_v_lead)`.
          Khi TTC cảm nhận `< shield_ttc_s`, lệnh gia tốc bị ép `min(lệnh, -shield_brake)` (m/s²).
        - Lệnh còn đi qua hàng đợi độ trễ (mặc định cơ sở 0,10 s) trước khi robot thực thi.
        - Một lượt bị tính 1 lần `hard_brake` mỗi khi gia tốc thực thi xuống dưới `-1.95` m/s² (chuỗi bước liên tục
          chỉ tính 1 lần); do đó `shield_brake` = 1.6 không bao giờ gây `hard_brake`, còn 2.0 và 2.3 thì có.
        - Một lượt bị tính 1 lần `near_miss` khi tốc độ áp sát `> 0` và `khoảng hở thật / tốc độ áp sát < 0.75` s.
        - Tham số `shield_brake` mặc định của `run_episode` là `2.2`, không nằm trong lưới `[1.6, 2.0, 2.3]`.
        - Mỗi lượt chạy dài 220 bước (11,0 s, dt = 0,05 s); đích `x_goal = 12.5` m; `success` cần `progress >= 0.78`.
    Trả về dict:
        `{"shield_ttc_s": float, "shield_brake": float, "tuning_collision_rate": float, "tuning_mean_score": float}`.
    """
    # --- 1. Không gian tìm kiếm (tăng dần để quy tắc hoà đúng) ---
    ttc_grid = [0.8, 1.1, 1.4, 1.8, 2.4]  # ngưỡng TTC (giây)
    brake_grid = [1.6, 2.0, 2.3]  # lực phanh khẩn (m/s²)
    best = None  # cấu hình tốt nhất tìm được
    # --- 2. Duyệt toàn bộ lưới ---
    for ttc in ttc_grid:  # vòng ngoài: ngưỡng TTC
        for brake in brake_grid:  # vòng trong: lực phanh
            crashes, scores = [], []  # kết quả từng kịch bản của cặp này
            for sc in tuning_scenarios:  # chạy trên tập tuning
                ep = run_episode_fn("PercMLP", sc, follower_mode="reactive", shield_ttc_s=ttc, shield_brake=brake)  # mô phỏng
                crashes.append(1.0 if ep["collided"] else 0.0)  # ghi va chạm
                score = ep["progress"] * (0.8 ** ep["near_misses"]) * (0.9 ** ep["hard_brakes"])  # tiến độ nhân hệ số phạt
                scores.append(0.0 if ep["collided"] else score)  # va chạm thì 0 điểm
            rate, mean = float(np.mean(crashes)), float(np.mean(scores))  # tỷ lệ va chạm và điểm trung bình
            # --- 3. So với cấu hình tốt nhất ---
            safer = best is None or rate < best["tuning_collision_rate"] - 1e-12  # ưu tiên ít va chạm hơn
            same_rate = best is not None and abs(rate - best["tuning_collision_rate"]) <= 1e-12  # cùng tỷ lệ va chạm
            if safer or (same_rate and mean > best["tuning_mean_score"] + 1e-9):  # hoà điểm thì giữ cặp xuất hiện trước
                best = {"shield_ttc_s": ttc, "shield_brake": brake, "tuning_collision_rate": rate, "tuning_mean_score": mean}  # cập nhật
    # --- 4. Trả cấu hình tốt nhất ---
    return best  # dict gồm tham số và số đo


def safe_policy_action(obs: dict) -> float:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế hàm điều khiển vòng kín an toàn cho robot.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói kịch bản ẩn (`t4d28-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống thực tế khắc nghiệt ngoài phân phối mẫu: mặt đường ướt giảm hiệu lực phanh, độ trễ
        tín hiệu cao & dao động, nhiễu đo khoảng cách, rớt khung cảm biến, người đi bộ dừng đột ngột giữa đường,
        và hành lang dài yêu cầu giữ đúng tốc độ tiến độ (không được đi bò rùa để né va chạm!).

    Đầu vào `obs` (dict tại mỗi bước 0,05 s):
        - `v_ego`        : float, vận tốc hiện tại của robot (m/s)
        - `v_cruise`     : float, vận tốc hành trình mục tiêu (m/s)
        - `obs_gap`      : float | None, khoảng hở đo được tới vật cản phía trước (m), `None` nếu đường trống
        - `obs_v_lead`   : float | None, vận tốc ước lượng của vật cản phía trước (m/s)
        - `obs_age_s`    : float, tuổi của khung cảm biến gần nhất (s; > 0 nếu vừa bị rớt khung)
        - `est_delay_s`  : float, độ trễ hệ thống ước lượng (s)
        - `road_wet`     : bool, True nếu mặt đường đang ướt (hiệu lực phanh thực tế bị giảm)
        - `base_perc_cmd`: float, lệnh gia tốc mà `PercMLP` đề xuất

    Đầu ra:
        - `a_cmd` (float) trong đoạn `[-2.4, +1.0]` m/s² (giá trị ngoài đoạn bị cắt về đoạn này).

    Sự thật về mô phỏng (đọc từ `lib/sim.py`, `run_custom_policy_episode`; không phải lời giải):
        - Lệnh đi qua hàng đợi độ trễ `est_delay_s` rồi mới thực thi; lệnh phanh (âm) bị nhân với `brake_eff`
          của kịch bản (mặc định `1.0`; nhỏ hơn 1 nghĩa là phanh thực tế yếu đi, `road_wet` chỉ là cờ báo cho bạn).
        - `hard_brake` được tính 1 lần mỗi khi gia tốc THỰC THI (sau nhân `brake_eff`) xuống dưới `-1.95` m/s².
        - `near_miss` được tính 1 lần mỗi khi tốc độ áp sát `> 0` và `khoảng hở thật / tốc độ áp sát < 0.70` s.
        - Mỗi lượt dài 220 bước (11,0 s, dt = 0,05 s); `x_goal` mặc định 12.5 m; `success` cần `progress >= 0.80`.

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        Không va chạm + hoàn thành tiến độ lộ trình + hạn chế suýt va (`near_miss`) và phanh giật (`hard_brake`).
    """
    # --- 1. Đọc quan sát ---
    v = float(obs["v_ego"])  # vận tốc hiện tại
    gap = obs["obs_gap"]  # khoảng hở đo được, None nếu đường trống
    wet = bool(obs["road_wet"])  # mặt đường ướt
    # --- 2. Đường trống: bám tốc độ hành trình để giữ tiến độ ---
    a_free = min(1.5 * (float(obs["v_cruise"]) - v), 1.0)  # bộ điều khiển tỷ lệ, chặn trần gia tốc
    if gap is None:  # không thấy vật cản
        return float(a_free)  # chạy theo tốc độ hành trình
    # --- 3. Bù độ trễ và tuổi khung cảm biến ---
    v_lead = max(float(obs["obs_v_lead"] or 0.0), 0.0)  # vận tốc vật cản, không âm
    v_close = v - v_lead  # tốc độ áp sát
    lag = float(obs["est_delay_s"]) + float(obs["obs_age_s"])  # thời gian trước khi lệnh có tác dụng
    gap_pred = float(gap) - max(v_close, 0.0) * lag  # khoảng hở dự đoán tại lúc lệnh được thực thi
    # --- 4. Bám đường cong phanh êm ---
    v_safe = v_lead + np.sqrt(2.0 * 1.0 * max(gap_pred - 1.3, 0.0))  # tốc độ còn dừng kịp, chừa đệm 1.3 m, giảm tốc 1.0 m/s²
    a_cmd = min(a_free, 1.5 * (v_safe - v), 1.0)  # không vượt tốc độ hành trình lẫn tốc độ an toàn
    # --- 5. Phanh khẩn cấp khi phanh êm không đủ ---
    need = v_close ** 2 / (2.0 * max(gap_pred - 0.2, 0.05)) if v_close > 0 else 0.0  # giảm tốc tối thiểu để không chạm
    if need > 1.9 * (0.85 if wet else 1.0):  # vượt khả năng phanh êm, đường ướt thì kích hoạt sớm hơn
        return -2.4  # phanh hết cỡ, chấp nhận một lần hard_brake để tránh va chạm
    # --- 6. Giới hạn lực phanh thường để tránh phanh giật ---
    floor = -2.3 if wet else -1.9  # đường ướt giảm hiệu lực phanh nên được phép lệnh mạnh hơn
    return float(max(a_cmd, floor))  # lệnh gia tốc cuối cùng
