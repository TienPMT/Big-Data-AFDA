# Apache Spark bằng Docker — AFDA

Cụm Spark 4.2.1 Standalone gồm **1 Master và 2 Worker**, dùng chung mạng Docker `plantdelay-hdfs_hdfs-net` với cụm HDFS để đọc ghi dữ liệu qua `hdfs://namenode:9000` và xuất bảng kết quả gọn ra thư mục chung `../exports`.

| Thành phần | Cổng host | Địa chỉ |
|---|---|---|
| Spark Master UI | 8080 hoặc `SPARK_MASTER_UI_PORT` | http://localhost:8080 |
| Worker 1 và Worker 2 UI | 8081 và 8082 | http://localhost:8081, :8082 |
| Cluster RPC | 7077 | spark://localhost:7077 |
| Spark App UI | 4040 | http://localhost:4040 |

## 1. Cấu hình tài nguyên theo máy

Sao chép `spark/.env.example` thành `spark/.env`:
- **Laptop 8 GB RAM:** Giữ mặc định `SPARK_WORKER_CORES=2`, `SPARK_WORKER_MEMORY=1g`.
- **Máy trạm 16–32 GB RAM:** Nâng lên `SPARK_WORKER_CORES=4`, `SPARK_WORKER_MEMORY=4g`.
- Nếu cổng `8080` trên Windows đang bị dịch vụ khác chiếm, đặt `SPARK_MASTER_UI_PORT=8088` trong `spark/.env`.

Kiểm tra cổng `8082` trống trước khi khởi chạy `spark-worker-2`.

## 2. Khởi động cụm Spark

HDFS phải đang chạy trước khi bật Spark để tồn tại mạng Docker `plantdelay-hdfs_hdfs-net`.

```bash
cd ../hdfs && docker compose up -d
cd ../spark && docker compose up -d --build
```

Tham số `--build` giúp build image `plantdelay-spark:4.2.1` kèm thư viện `numpy` phục vụ Spark MLlib. Sau khi bật, mở trang Master UI và xác nhận hiển thị **2 workers ALIVE**.

## 3. Thứ tự chạy các job PySpark

Trên máy 16–32 GB RAM có thể dùng cấu hình executor `3g / 3 cores`; trên laptop 8 GB RAM hạ xuống `512m / 1 core` và `spark.sql.shuffle.partitions=4`.

### Kiểm tra kết nối HDFS

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
  --conf spark.executor.memory=2g --conf spark.executor.cores=2 \
  /opt/spark/work-dir/jobs/00_smoke.py
```

### Làm sạch dữ liệu và xuất Parquet phân vùng

Với máy có RAM giới hạn, chạy tách từng nhóm năm bằng cờ `--years` rồi chạy `--audit-only` ở bước cuối:

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
  --conf spark.executor.memory=3g --conf spark.executor.cores=3 \
  --conf spark.driver.memory=1g --conf spark.sql.shuffle.partitions=16 \
  /opt/spark/work-dir/jobs/01_clean.py --years 2018

docker compose exec -T spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
  --conf spark.executor.memory=3g --conf spark.executor.cores=3 \
  --conf spark.driver.memory=1g --conf spark.sql.shuffle.partitions=16 \
  /opt/spark/work-dir/jobs/01_clean.py --audit-only
```

Đầu ra gồm `/data/clean/flights/` trên HDFS, `exports/etl_audit.json` và tệp mẫu 100,000 dòng `exports/sample_clean.parquet`.

### Phân tích thống kê và Broadcast Join

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
  --conf spark.executor.memory=3g --conf spark.executor.cores=3 \
  --conf spark.driver.memory=1g --conf spark.sql.shuffle.partitions=16 \
  /opt/spark/work-dir/jobs/02_aggregate.py
```

Đầu ra gồm 7 bảng Parquet trên HDFS `/data/analytics/` và 7 tệp CSV sạch trong `exports/analytics/`.

### Huấn luyện và đánh giá mô hình MLlib

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
  --conf spark.executor.memory=3g --conf spark.executor.cores=3 \
  --conf spark.driver.memory=1g --conf spark.sql.shuffle.partitions=16 \
  /opt/spark/work-dir/jobs/03_model.py --target delay15 --train-sample-frac 0.12 --test-sample-frac 0.35

docker compose exec -T spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
  --conf spark.executor.memory=3g --conf spark.executor.cores=3 \
  --conf spark.driver.memory=1g --conf spark.sql.shuffle.partitions=16 \
  /opt/spark/work-dir/jobs/03_model.py --target severe --train-sample-frac 0.12 --test-sample-frac 0.35
```

Đầu ra gồm mô hình tốt nhất trên HDFS `/data/models/`, báo cáo đánh giá `exports/models/metrics.json` và gói suy luận `exports/models/inference_bundle.json`.

## 4. Xử lý lỗi thường gặp

- **`Connection refused` tới namenode:** Cụm HDFS chưa chạy; bật cụm HDFS trước rồi khởi động lại Spark.
- **`networks.hdfs-net not found`:** Chưa tạo mạng Docker của HDFS; cần chạy `docker compose up -d` trong `hdfs/` trước.
- **`UnknownHostException: spark-master`:** Thiếu cấu hình `--conf spark.driver.host=spark-master` trong lệnh `spark-submit`.
- **Container bị dừng do tràn bộ nhớ:** Giảm `spark.executor.memory`, giảm `--train-sample-frac` hoặc chạy `01_clean.py` theo từng lô 2–3 năm.
