# Phản tư và khai báo sử dụng AI · Lab Day 28 (Buổi 13)

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Claude Code
- Mục đích sử dụng: Gợi ý code, tổng hợp số liệu, gợi ý template tìm thông tin kiểm chứng cho báo cáo, viết `stretch/report_checks.py`.
  - **Lý do có `stretch/report_checks.py`:** một số số liệu trong `REPORT.md` không có sẵn trong `results/`: kết quả khi trễ thêm trên 200 ms, số ca trượt do bỏ sót vật cản, chỉ số các cặp bất đồng, điểm vòng kín nếu còn lỗi `B2`, và miền tham số của log so với 60 kịch bản. Script đo lại các số này từ `data/my_data/` bằng `lib/sim.py` để người đọc tự chạy kiểm tra được (`python stretch/report_checks.py`), thay vì phải tin vào con số ghi trong báo cáo.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc quy tắc cổng bạn đã tự kiểm chứng bằng số đo / kiểm thử đơn vị (nếu AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  - **Kết quả cần kiểm chứng:** `v2_frame_drop_rate` = 0,167 dù độ trễ trung bình chỉ 27,39 ms (nhỏ hơn 33,3 ms), nên `v2_monolith` và `v2_dagger_only` trượt `R2` (ngưỡng 0,02).
  - **Cách kiểm chứng:** đếm trực tiếp trên log thô, không gọi hàm trong `starter/`: `.venv\Scripts\python.exe -c "import numpy as np; x=np.load('data/my_data/replay_logs.npz')['latencies_v2_ms']; print((x>33.3).sum(), len(x), x.mean())"`. Số khung vượt ngân sách chia cho tổng số khung phải khớp báo cáo (50 / 300 = 0,167).
  - **Kết quả tôi tự chạy và nhận xét:** Chạy lệnh trên, đếm được 50/300 khung vượt 33,3 ms (16,7 %), khớp báo cáo; độ trễ trung bình 27,39 ms nên nếu chỉ nhìn trung bình sẽ bỏ lọt vi phạm này.


