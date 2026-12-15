# Báo cáo & Phiếu phát hành v2 · Lab Day 28 (Buổi 13)

- **MSHV:** 2A202603903
- **Họ và tên:** Nguyễn Văn Anh Trung
- **Lớp (L3/L4):** L3 - Track 4

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Bộ nhận thức `det-v2` có độ trễ trung bình ~27 ms (nhỏ hơn ngân sách 33,3 ms ở 30 Hz). Khi phát lại theo thời gian thực trên cảnh đông người, tỷ lệ rớt khung có bằng 0 % không? | không |
| 2 | Planner `EgoMLP` chỉ đọc lịch sử tốc độ 1,5 s qua của chính robot (không nhìn vật cản) sẽ xếp hạng cao hay thấp trên sai số L2 vòng hở? Và chuyện gì xảy ra khi cho tự cầm lái vòng kín? |Xếp hạng thấp trên sai số L2 vòng hở, tăng xếp hạng trên sai số L2 vòng hở|
| 3 | Nếu giữ nguyên chuyển động đã ghi của xe bám đuôi trong log (phát lại không phản ứng), planner an toàn phanh sớm trước người đi bộ sẽ gặp hiện tượng gì? | Robot có thể trượt vào vị trí sát người |
| 4 | Chạy thử 30 lượt đêm mưa không xảy ra va chạm nào (`0/30`): có đủ bằng chứng kết luận xác suất va chạm dưới 1 % ở mức tin cậy 95 % không? | Không |
| 5 | Khi huấn luyện bù dữ liệu vòng kín bằng thuật toán DAgger (`PercMLP_plus`), sai số L2 vòng hở so với nhật ký người lái sẽ giảm (tốt hơn) hay tăng (kém hơn) so với `PercMLP`? | Giảm|

## 2. Phát lại nhật ký và kiểm toán lát cắt (CP1 · Chặng 1 của Phiếu phát hành)

- Trường còn thiếu trong thẻ kê khai lỗi (`incomplete_manifest`): `model_sha256` — hậu quả nếu thiếu trường này: không biết chính xác trọng số nào đã sinh ra kết quả phát lại, nên không tái lập được và không thể gán lỗi hay cải thiện cho đúng mô hình.
- Độ trễ trung bình của `det-v2` = 27,39 ms, nhưng tỷ lệ rớt khung thời gian thực `v2_frame_drop_rate` = 0,167 (16,7 %).
- Lát cắt bị suy giảm trên `det-v2`: `day_occluded` (mức thay đổi Recall = −0,079 (0,775 → 0,696)).

## 3. Vòng hở so với Vòng kín (CP2 · Chặng 2)

- Hạng 1 vòng hở (L2 thấp nhất): `EgoMLP` (`ADE` = 0,032 m) · Hạng 1 vòng kín: `PercMLP_plus` (`score` = 0,953).
- Hệ số tương quan hạng Spearman `spearman_goodness_corr` = −0,60. Giải thích cơ chế shortcut của `EgoMLP` và lệch phân phối trạng thái (*covariate shift*) của `PercMLP` (đối chiếu `results/fig_cp2_open_vs_closed.png`):
  - **`EgoMLP` (shortcut):** chỉ dùng lịch sử tốc độ của chính robot, không nhìn vật cản. Trong gói dữ liệu này, quỹ đạo người lái vòng hở được sinh bằng một công thức gần giống hệt (`data/generate.py`), nên `ADE` rất thấp. Khi tự cầm lái, nó không phanh trước người cắt ngang: tỷ lệ va chạm 98,3 %, điểm 0,012.
  - **`PercMLP` (covariate shift):** có nhìn vật cản, nhưng học từ nhật ký êm nên lệnh phanh bị chặn ở 0,68 m/s². Ca cắt ngang sát đưa robot vào trạng thái nhật ký hầu như không có: với tốc độ áp sát khoảng 1,5 m/s cần gần 1,9 m để tránh chạm, trong khi khoảng cắt chỉ 1,35–2,03 m. Kết quả: va chạm 78,3 %, điểm 0,177.
  - Vì vậy xếp hạng `ADE` không dự báo được độ an toàn vòng kín.

## 4. Kịch bản và Tác nhân phản ứng (CP3 · Chặng 4–5)

- Số va chạm đuôi giả được loại bỏ khi chuyển từ `replay` sang `reactive`: 60 lượt.
- Độ bao phủ miền vận hành của 90 đoạn log tự nhiên: 9 / 20 ô (`coverage_ratio` = 0,45).
- Tỷ lệ ô va chạm trên lưới cắt ngang 30 biến thể: `PercMLP` = 1,00 (100 %) so với `PercMLP_plus` = 0,00 (0 %) (`results/fig_cp3_cutin_grid.png`).

## 5. Thống kê Wilson, Oracle Substitution và Cổng phát hành (CP4–CP5 · Chặng 3, 6 và 7)

- Khoảng tin cậy Wilson 95 % trên 60 kịch bản ghép cặp: `v1` = 0,850 [0,739; 0,919], `v2_monolith` = 0,100 [0,047; 0,201], `v2_staged_patch` = 0,983 [0,911; 0,997]; khoảng **Scene-Cluster Bootstrap 95 %** của `v2_staged_patch` = [0,950; 1,000]; số cặp bất đồng (`discordant_pairs`) = 10.
- Cận trên xác suất va chạm khi 0/30 lượt lỗi (`rule_of_three_upper_bound`) = 0,095 (9,5 %).
- Kết quả **Oracle Substitution** trên dữ liệu MSHV của bạn: nút thắt số 1 là khối `planner` (mức tăng thành công +0,85).
- Tham số **lá chắn an toàn (`tune_safety_shield`)** bọc `PercMLP`: `shield_ttc_s` = 1,1 s, `shield_brake` = 1,6 m/s² → tỷ lệ va chạm trên 36 kịch bản kiểm tra tách riêng (*held-out*) giảm xuống 0,00 (0 %) (điểm vòng kín = 0,989).
- **Quyết định cuối cùng của Cổng phát hành 6 quy tắc (`results/release_sheet.json`):**
  - `v2_monolith`: quyết định = `ROLLBACK`, các quy tắc bị chặn = `R2_realtime_latency`, `R3_slice_non_regression`, `R4_closed_loop_wilson`, `R5_scenario_grid_safety`, `R6_latency_robustness`.
  - `v2_dagger_only`: quyết định = `HOLD`, các quy tắc bị chặn = `R2_realtime_latency`, `R3_slice_non_regression`.
  - `v2_staged_patch`: quyết định = `PROMOTE`, các quy tắc bị chặn = không có.
  - Phương án được chọn triển khai `selected_candidate` = `v2_staged_patch` (`action` = `PROMOTE`).
- Đường cong `latency_stress_curve` trong `results/cp5_release_gate.json` (thành công của `v1`, `v2` chưa vá và `v2` đã vá ở `0 / 100 / 200 ms`) bạn đo được là: `v1` = 0,850 / 0,850 / 0,850; `v2` chưa vá = 0,950 / 0,950 / 0,950; `v2` đã vá = 0,983 / 0,983 / 0,983 (mức giảm `v2` chưa vá từ 0 đến 200 ms = 0,000). Đường cong này phẳng hay có tụt, và vì sao (gợi ý: so với độ trễ nhận diện và việc bỏ sót vật cản)? Phẳng, vì ở +0 đến +200 ms mọi ca trượt đều do bỏ sót vật cản (`v1` 9/9, `v2` chưa vá 3/3, `v2` đã vá 1/1): vật cản không được thấy thì độ trễ không đổi kết quả, còn các ca được phát hiện vẫn đủ biên để dừng. Quy tắc `R6` đạt có đủ để kết luận hệ thống chịu được độ trễ lớn hơn không? Không. `R6` chỉ kiểm tra một mức +200 ms. Đo thêm (`python stretch/report_checks.py`) cho `v2_staged_patch`: +400 ms còn 0,917; +600 ms còn 0,467 (dưới ngưỡng 0,72); +1000 ms còn 0,000. `v2` chưa vá, với độ trễ nhận diện 0,15 s thay vì 0,05 s, tụt sớm hơn (0,700 ở +400 ms).
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã sửa ở đâu và nếu để sót sẽ làm sai lệch phiếu phát hành thế nào?
  - **`B1`** (`realtime_drop_rate`, `starter/replay.py`): so độ trễ trung bình với ngân sách thay vì đếm từng khung. Trung bình 27,39 ms < 33,3 ms nên tỷ lệ rớt khung của `v2` sẽ là 0 thay vì 16,7 %; `v2_monolith` và `v2_dagger_only` được qua `R2` sai.
  - **`B2`** (`closed_loop_score`, `starter/open_vs_closed.py`): va chạm chỉ bị trừ 0,25 thay vì về 0. Điểm của planner hay va chạm bị thổi phồng (`PercMLP` 0,177 → 0,308; `EgoMLP` 0,012 → 0,154; `ConstVel` 0,000 → 0,178), Spearman thành −0,70 thay vì −0,60.
  - **`B3`** (`rule_of_three_upper_bound`, `starter/diagnosis.py`): trả về 0, tức khẳng định sai rằng 0/30 lượt va chạm nghĩa là không có rủi ro; đúng ra cận trên là 9,5 %.
  - **`B4`** (`stress_degradation_drop`, `starter/release_gate.py`): dấu bị ngược, hiệu năng tụt sẽ trông như cải thiện. Trên dữ liệu này mức giảm bằng 0 nên lỗi không lộ ra.
  - Với dữ liệu này, phương án được chọn vẫn là `v2_staged_patch`, nhưng `B1` che mất một vi phạm thời gian thực.

## 6. Đối chiếu dự đoán, giải thích và lộ trình khắc phục

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. **Đúng.** Tỷ lệ rớt khung là 16,7 % dù độ trễ trung bình 27,39 ms, vì trung bình che các khung vọt cao.
  2. **Câu dự đoán ghi chưa rõ ý** (lặp "vòng hở" hai lần, không nói rõ chuyện gì xảy ra ở vòng kín). Kết quả: `EgoMLP` có sai số vòng hở thấp nhất (hạng 1, `ADE` 0,032 m) nhưng gần như luôn va chạm khi tự lái (98,3 %, hạng 4/5).
  3. **Lệch.** Hiện tượng đo được không phải robot áp sát người mà là xe bám đuôi tông vào robot khi nó phanh: 60/60 lượt.
  4. **Đúng.** Cận trên 95 % của 0/30 là 9,5 %, lớn hơn nhiều so với 1 %; muốn kết luận dưới 1 % cần ít nhất 299 lượt độc lập không va chạm.
  5. **Đúng trên dữ liệu này.** `ADE` giảm từ 0,883 m (`PercMLP`) xuống 0,615 m (`PercMLP_plus`): `PercMLP_plus` muốn giữ khoảng cách lớn hơn nên tăng tốc ít hơn, gần hơn với người lái đang giảm tốc nhẹ. Dù vậy `ADE` này vẫn kém xa `EgoMLP`.
- Giải thích vì sao phát lại cứng (`replay`) có thể loại nhầm cả planner an toàn, và giới hạn lực phanh của `PercMLP` ảnh hưởng thế nào đến kết quả:
  - **Phát lại cứng:** xe phía sau giữ nguyên tốc độ đã ghi, không biết robot đang phanh. `SafeRule` phanh cho người cắt ngang thì bị tông đuôi ở 60/60 lượt, trong khi với tác nhân phản ứng là 0/60. Nếu chấm bằng `replay`, một planner an toàn sẽ bị loại vì lỗi của môi trường đánh giá.
  - **Lực phanh của `PercMLP`:** trần 0,68 m/s² không đủ cho ca cắt ngang sát, nên `v2_monolith` chỉ thành công 10 %, va chạm 100 % trên lưới và bị `ROLLBACK`. Oracle Substitution cho thấy thay planner tăng +0,85 còn thay perception tăng 0. Lá chắn TTC 1,1 s với phanh 1,6 m/s² đưa va chạm trên 36 kịch bản held-out về 0.
- Giải thích vì sao 90 đoạn log tự nhiên chỉ phủ chưa tới nửa miền vận hành, và ý nghĩa của số cặp bất đồng (`discordant_pairs`):
  - **Độ phủ 45 %:** nhật ký tự nhiên chỉ có khoảng hở 3,49–7,82 m và tốc độ 0,56–1,92 m/s, nên 8 ô có khoảng hở dưới 3,4 m và 3 ô tốc độ 2,0–2,5 m/s trống. Cả 60 kịch bản kiểm thử cắt ngang ở 1,35–2,03 m, tức nằm trọn trong một ô không có dữ liệu log. Thêm số đoạn log cùng kiểu không lấp được các ô này.
  - **10 cặp bất đồng:** 9 ca đêm mưa `v1` trượt còn `v2_staged_patch` đạt, và 1 ca che khuất (kịch bản #0) `v1` đạt còn `v2_staged_patch` trượt do detector đã vá vẫn bỏ sót. Lãi ròng +0,133 không nói lên ca suy giảm này, nên phải mở log từng cặp.
- Lộ trình khắc phục đề xuất trước lần phát hành tiếp theo (cần thu thêm dữ liệu lát cắt nào, chạy thử song song ở chế độ bóng *shadow mode* ra sao, và khi nào mới cần lo về độ trễ truyền lệnh):
  1. **Dữ liệu:** thu và gán nhãn thêm cảnh ban ngày bị che khuất (`day_occluded`, Recall của `det-v2` 0,696), bắt đầu từ ca kịch bản #0; bổ sung các ô cắt ngang gần (< 3,4 m) và tốc độ cao (2,0–2,5 m/s) bằng mô phỏng hoặc thử có kiểm soát.
  2. **Đo thật bản vá:** tỷ lệ rớt khung 0,005 và thay đổi Recall −0,005 của `v2_staged_patch` đang là giá trị khai sẵn trong `candidates.json`; phải đo lại trước khi dựa vào `R2`, `R3`.
  3. **Shadow mode:** chạy `v2_staged_patch` song song với `v1` trên cùng luồng cảm biến nhưng không điều khiển; ghi mọi chỗ hai bản khác nhau (phát hiện vật cản, quyết định phanh) và rà từng ca. Chỉ chuyển sang thử phạm vi hẹp khi các ngưỡng cổng vẫn đạt trên dữ liệu shadow. Shadow mode không cho thấy hậu quả vòng kín nên vẫn giữ kiểm thử mô phỏng phản ứng; giữ `v1` để quay lui.
  4. **Độ trễ:** chưa phải vấn đề ở +200 ms. Cần đo và chạy lại cổng khi thay đổi mô hình hoặc đường truyền có thể làm trễ thêm quá 200 ms; bản vá đã giảm thành công ở +400 ms và xuống dưới ngưỡng ở +600 ms.

## Phụ lục · Số đo còn lại từ `results/`

### A. Phát lại nhật ký (`cp1_replay.json`)

| Phép so khớp (`atol` = 1e-4) | `within_tol` | `max_abs_diff` | `mismatch_ratio` |
|---|---|---|---|
| Chạy lại trên GPU | đạt | 0,00004 | 0,000 |
| Lỗi thứ tự thông điệp | không đạt | 0,22 | 0,027 |

| Phiên bản | Độ trễ trung bình (ms) | Tỷ lệ rớt khung |
|---|---|---|
| `v1` | 18,66 | 0,000 |
| `v2` | 27,39 | 0,167 |

| Lát cắt | Recall `v1` | Recall `v2` | Thay đổi |
|---|---|---|---|
| `day_clear` | 0,938 | 0,932 | −0,006 |
| `day_occluded` | 0,775 | 0,696 | −0,079 |
| `night_clear` | 0,716 | 0,792 | +0,076 |
| `night_rain` | 0,370 | 0,867 | +0,497 |

Thay đổi Recall trung bình: +0,122.

### B. Vòng hở và vòng kín (`cp2_open_vs_closed.json`)

| Planner | ADE vòng hở (m) | Điểm vòng kín | Tỷ lệ va chạm | Hạng hở | Hạng kín |
|---|---|---|---|---|---|
| `EgoMLP` | 0,032 | 0,012 | 0,983 | 1 | 4 |
| `ConstVel` | 0,257 | 0,000 | 1,000 | 2 | 5 |
| `SafeRule` | 0,371 | 0,894 | 0,000 | 3 | 2 |
| `PercMLP_plus` | 0,615 | 0,953 | 0,000 | 4 | 1 |
| `PercMLP` | 0,883 | 0,177 | 0,783 | 5 | 3 |

### C. Kịch bản và tác nhân phản ứng (`cp3_scenarios.json`)

| `SafeRule`, 60 kịch bản | `replay` | `reactive` |
|---|---|---|
| Tổng số va chạm | 60 | 0 |
| Va chạm đuôi | 60 | 0 |

- Phân vị 10 % của TTC nhỏ nhất (`SafeRule`, `reactive`): 0,787 s.
- Độ bao phủ: 9 ô có dữ liệu, 11 ô trống.

| Trễ thêm (ms) | 0 | 75 | 150 | 225 | 300 |
|---|---|---|---|---|---|
| Biên khoảng hở an toàn `PercMLP` (m) | ∞ | ∞ | ∞ | ∞ | ∞ |
| Biên khoảng hở an toàn `PercMLP_plus` (m) | 1,4 | 1,4 | 1,4 | 1,4 | 1,4 |

∞ nghĩa là va chạm cả ở khoảng hở lớn nhất đã thử (3,4 m); tệp JSON ghi là `1000000000.0`. Giá trị 1,4 m là khoảng hở nhỏ nhất của lưới.

### D. Thống kê và Oracle Substitution (`cp4_diagnosis.json`)

| Ghép cặp `v1` và `v2_staged_patch` (60 cặp) | Số cặp |
|---|---|
| Cả hai đạt | 50 |
| Chỉ `v1` đạt | 1 |
| Chỉ `v2_staged_patch` đạt | 9 |
| Cả hai trượt | 0 |

Lãi ròng (`net_gain_rate`): +0,133.

| Khối thay bằng oracle | Mức tăng tỷ lệ thành công (gốc 0,100) |
|---|---|
| `planner` | +0,85 |
| `delay` | +0,10 |
| `perception` | 0,00 |

### E. Cổng phát hành (`cp5_release_gate.json`)

| Số đo | Ngưỡng | `v2_monolith` | `v2_dagger_only` | `v2_staged_patch` |
|---|---|---|---|---|
| Tỷ lệ rớt khung (R2) | ≤ 0,02 | 0,167 | 0,167 | 0,005 \* |
| Thay đổi Recall lát cắt tệ nhất (R3) | ≥ −0,02 | −0,079 | −0,079 | −0,005 \* |
| Cận dưới Wilson (R4) | ≥ 0,80 | 0,047 | 0,863 | 0,911 |
| Tỷ lệ va chạm trên lưới (R5) | ≤ 0,12 | 1,000 | 0,000 | 0,000 |
| Thành công khi trễ thêm 200 ms (R6) | ≥ 0,72 | 0,000 | 0,950 | 0,983 |
| Quyết định | | `ROLLBACK` | `HOLD` | `PROMOTE` |

\* Giá trị khai sẵn trong `candidates.json` của gói dữ liệu (`frame_drop_rate_override`, `min_slice_delta_override`), không phải số đo lại.

Cả ba ứng viên đều có `manifest_valid` và `replay_within_tol` đạt (R1). Ngưỡng chặn khẩn cấp: thay đổi lát cắt < −0,12 hoặc tỷ lệ va chạm trên lưới > 0,40.

Tập tuning của lá chắn an toàn (24 kịch bản): tỷ lệ va chạm 0,000, điểm trung bình 0,975.
