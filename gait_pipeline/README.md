# Parkinson's Gait Regularity & Short-Range Dynamics Pipeline

Pipeline độc lập, tự chứa, đọc trực tiếp từ `parkinson_raw_01.zip` (gồm cả `documentation/demographics.txt`).

## Các thành phần phương pháp chính

1. **Tiền xử lý thích nghi không giám sát (`preprocessing.py`):**
   - Ngưỡng kép có độ trễ theo lực từng bàn chân: $T_{\text{ON}} = \max(15\,\text{N}, 0.05 F_{95})$, $T_{\text{OFF}} = \max(10\,\text{N}, 0.02 F_{95})$.
   - Lọc chống rung tối thiểu `0.08 s` và giới hạn sinh lý: `stride` $\in [0.40, 2.50]\,\text{s}$, `stance` $\ge 0.15\,\text{s}$, `swing` $\ge 0.15\,\text{s}$.
   - Tự động phát hiện cặp bản ghi trùng byte khác nhãn (`JuCo26`/`JuPt01`) bằng SHA-256; tập phân tích chính $n = 163$ (giữ tập đủ $n = 165$ để kiểm tra độ nhạy).
2. **Mô hình hóa động lực trên thang vật lý (`modeling.py`):**
   - Tính riêng từng chân trái/phải rồi lấy trung bình song phương ở cấp người.
   - Yêu cầu chuỗi tối thiểu `10` chu kỳ kết hợp hiệu chỉnh sai lệch mẫu hữu hạn Marriott–Pope/Kendall.
   - Ước lượng AR(1) và ánh xạ OU trên thang thời gian vật lý (giây), tách biệt $\kappa$ và $\sigma$.
   - Kiểm tra tương thích quan sát–mô phỏng không thiên lệch (300 lần lặp, trừ trung bình mẫu đúng một lần) và DFA với lưới scale logarit.
3. **Suy luận thống kê (`statistics.py`):**
   - Hiệu chỉnh Holm thống nhất trên 4 chỉ số đều đặn chính; hồi quy OLS–HC3 hiệu chỉnh nghiên cứu nguồn, tuổi, giới tính và tốc độ đi (`Speed_01`).
   - Tương quan mức độ nặng lâm sàng (Hoehn–Yahr, UPDRS) trong nhóm Parkinson kèm khoảng tin cậy bootstrap 95%.

## Cách chạy

```powershell
# Chạy toàn bộ pipeline
.\.venv\Scripts\python.exe -m gait_pipeline.run_all

# Sinh 5 biểu đồ báo cáo
.\.venv\Scripts\python.exe -m gait_pipeline.visualize

# Chạy bộ kiểm thử đơn vị
.\.venv\Scripts\python.exe -m unittest tests/test_gait_pipeline.py -v
```
