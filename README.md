# Tính đều đặn và động lực học của dáng đi ở người mắc Parkinson

Dự án học phần **Mô hình toán sinh thái** — Khoa Toán – Cơ – Tin học, Trường Đại học Khoa học Tự nhiên, Đại học Quốc gia Hà Nội.

**Nhóm thực hiện:** Đào Ngọc Bảo (23001500), Đồng Quốc Đại (23001513)  
**Giảng viên hướng dẫn:** Nguyễn Trọng Hiếu

---

## 1. Giới thiệu

Nghiên cứu phân tích tính đều đặn và động lực học ngắn hạn của dáng đi ở người mắc bệnh Parkinson thông qua chuỗi thời gian chu kỳ bước chân (*stride interval*) trích xuất từ tín hiệu phản lực mặt đất theo phương thẳng đứng (VGRF) trong cơ sở dữ liệu công khai [Gait in Parkinson's Disease (PhysioNet)](https://physionet.org/content/gaitpdb/1.0.0/).

- **Tiền xử lý thích nghi:** Ngưỡng kép có độ trễ theo từng bàn chân ($T_{\mathrm{ON}} = \max(15\,\mathrm{N}, 0.05 F_{95})$, $T_{\mathrm{OFF}} = \max(10\,\mathrm{N}, 0.02 F_{95})$), lọc chống rung tối thiểu `0.08 s`, giới hạn sinh lý (`stride` $\in [0.40, 2.50]\,\mathrm{s}$, pha trụ $\ge 0.15\,\mathrm{s}$, pha vung $\ge 0.15\,\mathrm{s}$) và loại cặp bản ghi trùng byte khác nhãn (`JuCo26`/`JuPt01`).
- **Tập phân tích chính:** 163 người (71 đối chứng, 92 Parkinson), 31 819 chu kỳ bước trong 675 chuỗi liên tục (bộ đủ 165 người được giữ để kiểm tra độ nhạy).
- **Mô hình & thống kê:** Tính riêng chân trái/phải rồi lấy trung bình song phương ở cấp người; hồi quy OLS–HC3 hiệu chỉnh nghiên cứu nguồn, tuổi, giới tính và tốc độ đi (`Speed_01`); hiệu chỉnh Holm; mô hình AR(1) hiệu chỉnh Kendall ánh xạ có điều kiện sang quá trình Ornstein–Uhlenbeck (OU) trên thang vật lý; kiểm tra tương thích quan sát–mô phỏng (300 lần lặp); liên hệ mức độ nặng lâm sàng (Hoehn–Yahr, UPDRS) và DFA thăm dò.

---

## 2. Cấu trúc thư mục

```text
Parkinson/
├── gait_pipeline/               # Mã nguồn xử lý, mô hình hóa, thống kê và vẽ biểu đồ
│   ├── preprocessing.py         # Tách chu kỳ bước thích nghi, lọc sinh lý, đọc demographics.txt
│   ├── modeling.py              # AR(1) hiệu chỉnh Kendall, ánh xạ OU thang vật lý, DFA, mô phỏng
│   ├── statistics.py            # Kiểm định Welch/MW, Holm, OLS-HC3, tương quan lâm sàng
│   ├── visualize.py             # Sinh 5 biểu đồ báo cáo (300 DPI)
│   └── run_all.py               # Điểm chạy toàn bộ quy trình phân tích
├── tests/
│   └── test_gait_pipeline.py    # Bộ kiểm thử đơn vị (9 test cases)
├── analysis_outputs/
│   └── results/                 # Bảng kết quả CSV, báo cáo tổng hợp và 5 biểu đồ PNG
├── report_latex/                # Mã nguồn LaTeX hoàn chỉnh của báo cáo (biên dịch bằng XeLaTeX)
├── Bao_cao_Parkinson_LaTeX_Final.zip  # Gói LaTeX sạch sẵn sàng tải lên Overleaf / Prism
└── requirements.txt             # Thư viện Python cần thiết
```

---

## 3. Hướng dẫn chạy lại

### Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Chạy kiểm thử đơn vị
```bash
python -m unittest tests/test_gait_pipeline.py -v
```

### Chạy lại toàn bộ phân tích & vẽ biểu đồ
Đặt tệp dữ liệu gốc tải từ PhysioNet (`parkinson_raw_01.zip`) tại thư mục gốc dự án, sau đó chạy:
```bash
python -m gait_pipeline.run_all
python -m gait_pipeline.visualize
```

### Biên dịch báo cáo LaTeX
Tải tệp `Bao_cao_Parkinson_LaTeX_Final.zip` (hoặc thư mục `report_latex/`) lên **Overleaf** / **Prism** và biên dịch `main.tex` với trình biên dịch **XeLaTeX**.
