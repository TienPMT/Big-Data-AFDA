# Spark — Giai đoạn xử lý dữ liệu & MLlib (Đồ án 7 — AFDA)

Cụm Spark standalone **1 master + 2 worker**, dùng chung mạng Docker với cụm HDFS
(`plantdelay-hdfs_hdfs-net`), đọc/ghi HDFS qua `hdfs://namenode:9000` và xuất file gọn
ra thư mục chung `../exports` (mount vào `/opt/spark/work-dir/exports`).

| Thành phần | Cổng host | Địa chỉ |
|---|---|---|
| Spark Master UI | 8080 (hoặc `SPARK_MASTER_UI_PORT`) | http://localhost:8080 |
| Worker 1 / 2 UI | 8081 / 8082 | http://localhost:8081, :8082 |
| Cluster RPC | 7077 | spark://localhost:7077 |
| App UI (job đang chạy) | 4040 | http://localhost:4040 |

## 1. Cấu hình tài nguyên theo máy (`.env`)

Copy `spark/.env.example` thành `spark/.env` (file `.env` đã nằm trong `.gitignore`):
- **Laptop 8 GB RAM:** giữ mặc định (`SPARK_WORKER_CORES=2`, `SPARK_WORKER_MEMORY=1g`).
- **Máy 16–32 GB RAM:** nâng lên `SPARK_WORKER_CORES=4`, `SPARK_WORKER_MEMORY=4g`.
- Nếu cổng `8080` trên Windows đang bận, thêm `SPARK_MASTER_UI_PORT=8088` vào `spark/.env`.

> **Lưu ý cổng 8082:** Kiểm tra không có tiến trình nào chiếm cổng `8082` trước khi bật `spark-worker-2`.

## 2. Thứ tự khởi động

```bash
cd ../hdfs && docker compose up -d           # 1. HDFS phải chạy trước (tạo network + namenode)
cd ../spark && docker compose up -d --build  # 2. Build image kèm numpy cho MLlib & join network
```

Kiểm tra: http://localhost:8080 phải thấy **2 workers ALIVE**.

## 3. Chạy job

Ví dụ chạy smoke test trên `2018.csv` (hoặc truyền đường dẫn HDFS khác làm tham số):

```bash
docker compose exec spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  --conf spark.driver.host=spark-master \
  --conf spark.executor.memory=2g \
  --conf spark.executor.cores=2 \
  --conf spark.sql.shuffle.partitions=16 \
  /opt/spark/work-dir/jobs/00_smoke.py
```

*(Nếu dùng laptop 8 GB RAM, giảm xuống `--conf spark.executor.memory=512m --conf spark.executor.cores=1 --conf spark.sql.shuffle.partitions=4`.)*

- `spark.driver.host=spark-master` là bắt buộc: driver nằm trong container, executor phải gọi ngược lại được (client mode).
- `jobs/` mount vào `/opt/spark/work-dir/jobs` (`:ro`), `../exports` mount vào `/opt/spark/work-dir/exports` (`rw`).

## 4. Các job chính (bộ Kaggle 2009–2018)

| File | Nội dung |
|---|---|
| `00_smoke.py` | Kiểm tra Spark đọc được CSV từ HDFS (`hdfs://namenode:9000/data/raw/flights/...`). |
| `01_clean.py` | Đọc `/data/raw/flights/*.csv` với `StructType` tường minh; bỏ cột `Unnamed: 27`; tách `year`, `month`, `day_of_week`, `dep_hour`; giữ chuyến hủy (`CANCELLED=1`, không drop null `ARR_DELAY`); tạo nhãn `is_delayed_15` và `is_severe_event`; ghi Parquet phân vùng theo `year` vào `/data/clean/flights/` + mẫu 100k dòng ra `exports/sample_clean.parquet`. |
| `02_aggregate.py` | Đọc Parquet sạch + **Broadcast Join** với `/data/raw/lookup/{airports.csv, airlines.csv}`; thống kê xu hướng 10 năm, tỷ trọng 5 nguyên nhân delay (`CARRIER`, `WEATHER`, `NAS`, `SECURITY`, `LATE_AIRCRAFT`), điểm nóng sân bay/tuyến bay, mã hủy A/B/C/D; xuất bảng gọn ra `/data/analytics/` và `exports/analytics/`. |
| `03_model.py` | Time-based split (`2016–2017` train, `2018` test), lọc features biết trước giờ bay (chống data leakage); chạy Spark MLlib `Pipeline` so sánh `LogisticRegression`, `RandomForest`, `GBTClassifier` cho 2 bài toán (`is_delayed_15`, `is_severe_event`) + K-Means phân cụm sân bay; lưu model & `metrics.json`. |

## Lỗi thường gặp

- **`Connection refused` tới namenode** → HDFS chưa chạy hoặc Spark lên trước; chạy lại `docker compose up -d`.
- **`networks.hdfs-net ... not found`** → cụm HDFS chưa từng được tạo; lên HDFS trước.
- **`Caused by: java.net.UnknownHostException: spark-master`** ở executor → thiếu `--conf spark.driver.host=spark-master`.
- **Container bị kill (OOM)** → giảm `spark.executor.memory` / `SPARK_WORKER_MEMORY`, giảm `shuffle.partitions` hoặc test trước trên 1 năm (`2018.csv`).
- **`hdfs: command not found`** → lệnh HDFS phải chạy trong container `namenode`, không chạy trực tiếp trên Windows.
