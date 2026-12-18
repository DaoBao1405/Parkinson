# Tính đều đặn và động lực học của dáng đi ở người mắc Parkinson

Mã nguồn phân tích chuỗi thời gian chu kỳ bước chân (*stride interval*) trích xuất từ tín hiệu phản lực mặt đất thẳng đứng (VGRF) trong bộ dữ liệu công khai [Gait in Parkinson's Disease (PhysioNet)](https://physionet.org/content/gaitpdb/1.0.0/).

**Nhóm thực hiện:** Đào Ngọc Bảo (23001500), Đồng Quốc Đại (23001513)  
**Học phần:** Mô hình toán sinh thái — Khoa Toán – Cơ – Tin học, Trường ĐH KHTN, ĐHQGHN

---

## 1. Cấu trúc mã nguồn

```text
Parkinson/
├── gait_pipeline/               # Mã nguồn tiền xử lý, mô hình hóa, thống kê và vẽ biểu đồ
│   ├── preprocessing.py         # Ngưỡng kép thích nghi, lọc chống rung, chặn sinh lý, đọc demographics.txt
│   ├── modeling.py              # AR(1) hiệu chỉnh Kendall, ánh xạ OU thang vật lý, DFA, kiểm định mô phỏng
│   ├── statistics.py            # Kiểm định Welch/MW, Holm, hồi quy OLS-HC3, tương quan lâm sàng
│   ├── visualize.py             # Sinh 5 biểu đồ kết quả (300 DPI)
│   └── run_all.py               # Chạy toàn bộ quy trình phân tích
├── tests/
│   └── test_gait_pipeline.py    # Bộ kiểm thử đơn vị (9 test cases)
├── analysis_outputs/
│   └── results/                 # Bảng kết quả CSV, JSON, tóm tắt số liệu và 5 biểu đồ PNG
└── requirements.txt             # Thư viện Python cần thiết
```

---

## 2. Hướng dẫn chạy

### Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Chạy kiểm thử đơn vị
```bash
python -m unittest tests/test_gait_pipeline.py -v
```

### Chạy lại toàn bộ phân tích và vẽ biểu đồ
Đặt tệp dữ liệu gốc tải từ PhysioNet (`parkinson_raw_01.zip`) tại thư mục gốc dự án, sau đó chạy:
```bash
python -m gait_pipeline.run_all
python -m gait_pipeline.visualize
```
