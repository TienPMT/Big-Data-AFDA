# AFDA — Airline Flight Delay Analysis

Hệ thống lưu trữ, xử lý, phân tích và dự báo tình trạng trễ và hủy chuyến bay nội địa Hoa Kỳ giai đoạn 2009–2018 với quy mô 61,556,964 bản ghi trên nền tảng Apache Hadoop HDFS, Apache Spark 4.2.1 và Streamlit.

---

## 1. Bộ dữ liệu sử dụng

- **Dữ liệu chính:** [Airline Delay and Cancellation Data, 2009–2018](https://www.kaggle.com/datasets/yuanyuwendymu/airline-delay-and-cancellation-data-2009-2018) gồm 10 tệp CSV từ `2009.csv` đến `2018.csv` theo chuẩn thống kê US DOT/BTS, tổng dung lượng 7.1 GB. Dữ liệu bao gồm đầy đủ 5 nhóm nguyên nhân trễ chuyến và 4 mã lý do hủy chuyến xuyên suốt 10 năm.
- **Dữ liệu tra cứu bổ trợ:** Hai tệp `airports.csv` và `airlines.csv` từ [usdot/flight-delays](https://www.kaggle.com/datasets/usdot/flight-delays) cung cấp tọa độ sân bay và tên đầy đủ của các hãng hàng không.

---

## 2. Kiến trúc hệ thống

```text
[10 tệp CSV 2009–2018 (~7.1 GB) + airports.csv + airlines.csv]
                         │  hdfs/load_data.sh
                         ▼
[Cụm HDFS — 1 NameNode + 2 DataNode, replication = 2]
  ├── /data/raw/flights/2009.csv ... 2018.csv
  └── /data/raw/lookup/{airports.csv, airlines.csv}
                         │  spark/jobs/01_clean.py
                         ▼
[Tầng Clean trên HDFS: /data/clean/flights/ — Parquet phân vùng theo year]
          ┌──────────────┴──────────────┐
          ▼                             ▼
[02_aggregate.py — Spark SQL]   [03_model.py — Spark MLlib]
 • Broadcast Join bảng lookup    • Dự đoán trễ >= 15 phút
 • Thống kê 5 nguyên nhân trễ    • Dự đoán sự cố nghiêm trọng
 • Điểm nóng sân bay và tuyến    • So sánh Logistic Regression và GBT
          │                             │
          ▼                             ▼
[exports/analytics/*.csv]       [exports/models/ + inference_bundle.json]
          └──────────────┬──────────────┘
                         ▼
      [app/streamlit_app.py — Dashboard và Live Demo]
```

---

## 3. Data Contract tầng Clean

- Loại bỏ cột trống thừa `Unnamed: 27` và chuẩn hóa toàn bộ tên cột sang dạng `snake_case`.
- Định nghĩa schema tường minh bằng `StructType`, ép kiểu chính xác và tách khung giờ khởi hành `dep_hour` từ `0` đến `23`.
- Giữ nguyên toàn bộ bản ghi hủy chuyến với `cancelled = 1` và chuyển hướng với `diverted = 1`, không xóa nhầm các dòng có `arr_delay` rỗng.
- Bổ sung các cột dẫn xuất: `year`, `month`, `day_of_month`, `day_of_week`, `dep_hour`, `is_delayed_15` và `is_severe_event` đánh dấu chuyến hủy hoặc trễ từ 60 phút trở lên.
- **Quy tắc chống rò rỉ dữ liệu cho ML:** Mô hình chỉ sử dụng thông tin biết trước giờ khởi hành gồm `month`, `day_of_week`, `dep_hour`, `op_carrier`, `origin`, `dest`, `distance`, `crs_elapsed_time` và các tỷ lệ trễ lịch sử tính riêng trên tập huấn luyện `2016–2017`.

---

## 4. Khởi động nhanh

### Bước 1: Chuẩn bị mã nguồn và dữ liệu

```bash
git clone https://github.com/TienPMT/Big-Data-AFDA.git
cd Big-Data-AFDA
cp spark/.env.example spark/.env
```

Đặt 10 tệp `2009.csv`–`2018.csv` vào `hdfs/data/kaggle/` và hai tệp `airports.csv`, `airlines.csv` vào `hdfs/data/lookup/`. Nếu chạy trên laptop 8 GB RAM, giữ nguyên cấu hình mặc định trong `spark/.env`; nếu máy 16–32 GB RAM, mở comment profile máy trạm để nâng tài nguyên worker.

### Bước 2: Khởi động HDFS và nạp dữ liệu

```bash
cd hdfs
docker compose up -d
bash load_data.sh
```

### Bước 3: Khởi động Spark và chạy toàn bộ pipeline

```bash
cd ../spark
docker compose up -d --build
```

Chạy lần lượt các job theo hướng dẫn chi tiết trong `spark/README.md`: `00_smoke.py` → `01_clean.py` → `02_aggregate.py` → `03_model.py` → `04_benchmark.py` (so sánh Spark Parquet, Spark CSV thô và Pandas).

### Bước 4: Khởi chạy giao diện Dashboard

```bash
cd ../app
pip install -r requirements.txt
streamlit run streamlit_app.py --server.port 8501
```

Truy cập giao diện tại `http://localhost:8501`.

---

## 5. Kết quả Core PoC đã kiểm chứng

- **ETL toàn bộ 2009–2018:** Xử lý sạch **61,556,964** chuyến bay; tỷ lệ trễ từ 15 phút là **18.80%**, tỷ lệ hủy chuyến là **1.58%**, sự kiện nghiêm trọng chiếm **7.18%**.
- **Hiệu quả nén lưu trữ trên HDFS:** Dữ liệu giảm từ **7.1 GB** CSV gốc xuống **1.4 GB** Snappy Parquet, tiết kiệm gần 5 lần dung lượng.
- **Phân tích nguyên nhân trễ:** Máy bay chặng trước đến trễ chiếm **39.98%**, lỗi nội bộ hãng chiếm **30.60%**, không lưu NAS chiếm **24.73%**, thời tiết chiếm **4.56%** và an ninh chiếm **0.13%**.
- **Huấn luyện MLlib trên tập Train 2016–2017 và Test 2018:** Logistic Regression đạt ROC-AUC **0.6363** cho bài toán trễ 15 phút và **0.6585** cho bài toán sự cố nghiêm trọng, nhỉnh hơn nhẹ so với cấu hình cơ sở của GBTClassifier.
- **Benchmark sau warm-up trên cụm 2 worker × 2 core × 1 GB:** Với toàn bộ 2009–2018 (61,556,964 dòng), Spark đọc Snappy Parquet đếm dòng trong **1.04 s** và nhóm tỷ lệ trễ theo hãng/năm trong **5.75 s**, nhanh hơn Spark đọc CSV thô **24.1 lần** và **12.5 lần**; dữ liệu sạch chỉ **1.52 GB** so với **7.62 GB** CSV (nén 5 lần). Riêng 2018 (7.21M dòng): Parquet **0.36 s / 0.76 s** so với CSV **2.97 s / 10.32 s**. Pandas đọc 2018.csv theo chunk 1 triệu dòng (đỉnh RAM **734 MB**) mất **28.11 s / 13.35 s**, tức chậm hơn Spark Parquet toàn 10 năm **27.0 lần** khi đếm dòng; đọc trọn file một lần bị OOM-kill trên Docker VM 3.5 GB.

---

## 6. Cấu trúc thư mục và quy trình làm việc nhóm

```text
Big-Data-AFDA/
├── hdfs/               # Cụm Docker HDFS và script nạp dữ liệu
├── spark/              # Dockerfile, Compose Spark 4.2.1 và các job PySpark
├── app/                # Giao diện Streamlit và bộ suy luận MLlib
├── exports/            # Dữ liệu mẫu, CSV tổng hợp và metrics đầu ra
└── docs/               # Thư mục lưu tài liệu báo cáo và slide
```

Thành viên phát triển tính năng mới trên nhánh riêng và mở Pull Request về `main`:
- `feature/infra-benchmark`: Hoàn thiện hạ tầng, benchmark hiệu năng CSV so với Parquet và Spark so với Pandas.
- `feat/analytics`: Đào sâu phân tích Spark SQL, hiệu ứng trễ dây chuyền và rút ra khuyến nghị ứng dụng.
- `feat/ml-models`: Mở rộng thuật toán Random Forest, tinh chỉnh siêu tham số và bổ sung K-Means phân cụm sân bay.
- `feat/dashboard-report`: Nâng cấp giao diện Dashboard, tổng hợp báo cáo Word và slide trình chiếu.
