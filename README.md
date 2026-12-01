# AFDA — Airline Flight Delay Analysis (Đồ án Môn Dữ Liệu Lớn — Đề tài 7)

Hệ thống lưu trữ, xử lý, phân tích và dự báo tình trạng trễ/hủy chuyến bay trên dữ liệu hàng không Hoa Kỳ giai đoạn **2009–2018 (~58.6 triệu bản ghi, ~7–8 GB CSV)** bằng **Apache Hadoop (HDFS) + Apache Spark (PySpark / Spark SQL / Spark MLlib) + Streamlit**.

---

## 1. Bộ dữ liệu sử dụng (Đã được GVHD phê duyệt)

- **Dữ liệu chính:** [Airline Delay and Cancellation Data, 2009–2018 (`yuanyuwendymu`)](https://www.kaggle.com/datasets/yuanyuwendymu/airline-delay-and-cancellation-data-2009-2018)
  - Gồm 10 file CSV (`2009.csv` … `2018.csv`), cùng một schema chuẩn US DOT/BTS.
  - Có đầy đủ **5 cột nguyên nhân delay** (`CARRIER_DELAY`, `WEATHER_DELAY`, `NAS_DELAY`, `SECURITY_DELAY`, `LATE_AIRCRAFT_DELAY`) và **4 mã hủy chuyến** (`A/B/C/D`) xuyên suốt 10 năm.
- **Dữ liệu tra cứu bổ trợ (< 50 KB):** `airports.csv` (tọa độ Lat/Lon, bang, thành phố) & `airlines.csv` (tên hãng đầy đủ) từ [usdot/flight-delays](https://www.kaggle.com/datasets/usdot/flight-delays).

---

## 2. Kiến trúc hệ thống End-to-End

```text
[CSV 2009-2018 (~7.8 GB) + airports.csv + airlines.csv]
                         │  (hdfs/load_data.sh)
                         ▼
[HDFS Cluster — 1 NameNode + 2 DataNodes, replication = 2]
  ├── /data/raw/flights/2009.csv ... 2018.csv
  └── /data/raw/lookup/{airports.csv, airlines.csv}
                         │  (spark/jobs/01_clean.py)
                         ▼
[HDFS Clean Layer: /data/clean/flights/ — Parquet partition theo year]
          ┌──────────────┴──────────────┐
          ▼                             ▼
[02_aggregate.py — Spark SQL]   [03_model.py — Spark MLlib]
 • Broadcast Join lookup         • Dự đoán Delay > 15p (LR / RF / GBT)
 • 5 nguyên nhân delay (10 năm)  • Dự đoán Sự kiện nghiêm trọng (>=60p hoặc Hủy)
 • Điểm nóng sân bay/tuyến bay   • K-Means phân cụm rủi ro sân bay
          │                             │
          ▼                             ▼
[exports/analytics/*.csv]       [exports/models/ + metrics.json]
          └──────────────┬──────────────┘
                         ▼
      [app/streamlit_app.py — Dashboard & Live Demo]
```

---

## 3. Data Contract (Tầng Clean `/data/clean/flights/`)

- Loại bỏ cột rác `Unnamed: 27`, chuẩn hóa tên cột về `snake_case`.
- Giữ nguyên chuyến hủy (`cancelled == 1`) và chuyển hướng (`diverted == 1`), không drop các bản ghi có `arr_delay` là `null`.
- Bổ sung các cột dẫn xuất: `year`, `month`, `day_of_week` (ISO `1..7`), `dep_hour` (`0..23`), `is_delayed_15` (`arr_delay >= 15`), `is_severe_event` (`cancelled == 1 OR arr_delay >= 60`).
- **Quy tắc chống Data Leakage cho ML:** Chỉ sử dụng các trường thông tin biết trước giờ khởi hành (`month`, `day_of_week`, `dep_hour`, `op_carrier`, `origin`, `dest`, `distance`, `crs_elapsed_time` và thống kê lịch sử trên tập train).

---

## 4. Khởi động nhanh (Quickstart)

1. Đặt 10 file `2009.csv`–`2018.csv` vào `hdfs/data/kaggle/` và `airports.csv`, `airlines.csv` vào `hdfs/data/lookup/`.
2. Copy cấu hình Spark theo máy: `cp spark/.env.example spark/.env` (chỉnh theo RAM máy 8 GB hay 16–32 GB).
3. Khởi động hạ tầng và nạp dữ liệu:
   ```bash
   cd hdfs && docker compose up -d && bash load_data.sh
   cd ../spark && docker compose up -d
   ```
4. Chạy smoke test (chi tiết xem thêm tại `hdfs/README.md` và `spark/README.md`).

---

## 5. Cấu trúc thư mục & Quy trình làm việc nhóm (4 thành viên)

```text
AFDA/
├── hdfs/               # Docker Compose HDFS (1 NameNode + 2 DataNode) & script nạp liệu
├── spark/              # Docker Compose Spark 4.2.1 (1 Master + 2 Worker) & PySpark jobs
├── app/                # Streamlit Dashboard & Live Demo
├── exports/            # Dữ liệu mẫu (sample_clean.parquet), CSV analytics & model artifacts
└── docs/               # Tài liệu báo cáo & slide (local/gitignored raw files)
```

Quy trình Git theo 4 nhánh chức năng:
- `feat/infra-benchmark`: Hạ tầng Docker, Benchmark CSV vs Parquet & Spark vs Pandas.
- `feat/analytics`: Spark SQL phân tích nguyên nhân delay, điểm nóng & sự kiện cực đoan (`02_aggregate.py`).
- `feat/ml-models`: Spark MLlib dự đoán trễ chuyến, sự kiện nghiêm trọng & K-Means (`03_model.py`).
- `feat/dashboard-report`: Streamlit Dashboard tương tác (`app/`) + Báo cáo Word & Slide PPT.
