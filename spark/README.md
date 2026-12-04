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

> **Bắt buộc hiểu đúng giới hạn RAM trên laptop 8 GB.** Docker Desktop (WSL2) chỉ cấp khoảng 50% RAM vật lý cho toàn bộ container, tức khoảng **3.5 GB** trên máy 8 GB, dùng chung cho NameNode, 2 DataNode, Master, 2 Worker và driver. Vì vậy `--conf spark.executor.memory` **không được lớn hơn `SPARK_WORKER_MEMORY`** (mặc định `1g`). Nếu đặt `2g` hoặc `3g`, worker không đủ tài nguyên để cấp executor và job treo mãi với cảnh báo `Initial job has not accepted any resources; check your cluster UI to ensure that workers are registered and have sufficient resources` (đã kiểm chứng thực tế trên máy 8 GB).

Kiểm tra cổng `8082` trống trước khi khởi chạy `spark-worker-2`.

## 2. Khởi động cụm Spark

HDFS phải đang chạy trước khi bật Spark để tồn tại mạng Docker `plantdelay-hdfs_hdfs-net`.

```bash
cd ../hdfs && docker compose up -d
cd ../spark && docker compose up -d --build
```

Tham số `--build` giúp build image `plantdelay-spark:4.2.1` kèm thư viện `numpy` (cho Spark MLlib) và `pandas` (cho job benchmark `04_benchmark.py`). Sau khi bật, mở trang Master UI và xác nhận hiển thị **2 workers ALIVE**.

## 3. Thứ tự chạy các job PySpark

Mọi lệnh bên dưới dùng cấu hình **laptop 8 GB RAM** (`executor 512m / 1 core`, `driver 512m`, `spark.sql.shuffle.partitions=4`) khớp với `spark/.env` mặc định. Trên máy 16–32 GB RAM, sau khi nâng `SPARK_WORKER_CORES=4` và `SPARK_WORKER_MEMORY=4g` trong `spark/.env`, thay đồng loạt phần `--conf` bằng `--conf spark.executor.memory=3g --conf spark.executor.cores=3 --conf spark.driver.memory=1g --conf spark.sql.shuffle.partitions=16`.

### Kiểm tra kết nối HDFS

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
  --conf spark.executor.memory=512m --conf spark.executor.cores=1 \
  /opt/spark/work-dir/jobs/00_smoke.py
```

### Làm sạch dữ liệu và xuất Parquet phân vùng

Với máy có RAM giới hạn, chạy tách từng nhóm năm bằng cờ `--years` rồi chạy `--audit-only` ở bước cuối:

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
  --conf spark.executor.memory=512m --conf spark.executor.cores=1 \
  --conf spark.driver.memory=512m --conf spark.sql.shuffle.partitions=4 \
  /opt/spark/work-dir/jobs/01_clean.py --years 2018

docker compose exec -T spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
  --conf spark.executor.memory=512m --conf spark.executor.cores=1 \
  --conf spark.driver.memory=512m --conf spark.sql.shuffle.partitions=4 \
  /opt/spark/work-dir/jobs/01_clean.py --audit-only
```

Đầu ra gồm `/data/clean/flights/` trên HDFS, `exports/etl_audit.json` và tệp mẫu 100,000 dòng `exports/sample_clean.parquet`.

### Phân tích thống kê và Broadcast Join

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
  --conf spark.executor.memory=512m --conf spark.executor.cores=1 \
  --conf spark.driver.memory=512m --conf spark.sql.shuffle.partitions=4 \
  /opt/spark/work-dir/jobs/02_aggregate.py
```

Đầu ra gồm 7 bảng Parquet trên HDFS `/data/analytics/` và 7 tệp CSV sạch trong `exports/analytics/`.

### Huấn luyện và đánh giá mô hình MLlib

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
  --conf spark.executor.memory=512m --conf spark.executor.cores=1 \
  --conf spark.driver.memory=512m --conf spark.sql.shuffle.partitions=4 \
  /opt/spark/work-dir/jobs/03_model.py --target delay15 --train-sample-frac 0.12 --test-sample-frac 0.35

docker compose exec -T spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
  --conf spark.executor.memory=512m --conf spark.executor.cores=1 \
  --conf spark.driver.memory=512m --conf spark.sql.shuffle.partitions=4 \
  /opt/spark/work-dir/jobs/03_model.py --target severe --train-sample-frac 0.12 --test-sample-frac 0.35
```

Đầu ra gồm mô hình tốt nhất trên HDFS `/data/models/`, báo cáo đánh giá `exports/models/metrics.json` và gói suy luận `exports/models/inference_bundle.json`.

### Benchmark Parquet/CSV/Pandas

```bash
docker compose exec -T spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 --conf spark.driver.host=spark-master \
  --conf spark.executor.memory=512m --conf spark.executor.cores=1 \
  --conf spark.cores.max=2 --conf spark.driver.memory=512m \
  --conf spark.sql.shuffle.partitions=4 \
  /opt/spark/work-dir/jobs/04_benchmark.py
```

Job đo 3 phương án cho cùng 2 tác vụ `count_rows` và `delay_rate_by_carrier_year`: Spark đọc Snappy Parquet tại `/data/clean/flights/`, Spark đọc CSV thô tại `/data/raw/flights/`, và Pandas đọc một năm dữ liệu mẫu (mặc định `2018.csv`, tải từ HDFS về máy local của driver rồi đo riêng thời gian đọc và RAM đỉnh). Kết quả ghi ra `exports/analytics/benchmark_results.csv` với các cột `method, dataset_scope, task_name, elapsed_sec, storage_gb, notes`. Job cần `/data/clean/flights/` đã tồn tại (chạy `01_clean.py` trước) và tự dừng với thông báo rõ ràng nếu thiếu.

> Trên laptop 8 GB RAM, job tự chạy xong phần Spark rồi `spark.stop()` để giải phóng executor JVM trước khi chạy Pandas; `spark.cores.max=2` giới hạn 2 executor. Phần Pandas đọc CSV theo chunk 1,000,000 dòng (RAM ~vài trăm MB) và vẫn tính trọn thời gian đọc cả file: đọc trọn 2018.csv một lần đã bị OOM-killer của Docker VM (~3.5 GB) giết tiến trình Python ở mức RSS 1.0–1.7 GB. Không tự viết job khác chạy Pandas song song với cụm Spark.

## 4. Xử lý lỗi thường gặp

- **`Connection refused` tới namenode:** Cụm HDFS chưa chạy; bật cụm HDFS trước rồi khởi động lại Spark.
- **`networks.hdfs-net not found`:** Chưa tạo mạng Docker của HDFS; cần chạy `docker compose up -d` trong `hdfs/` trước.
- **`UnknownHostException: spark-master`:** Thiếu cấu hình `--conf spark.driver.host=spark-master` trong lệnh `spark-submit`.
- **Container bị dừng do tràn bộ nhớ:** Giảm `spark.executor.memory`, giảm `--train-sample-frac` hoặc chạy `01_clean.py` theo từng lô 2–3 năm.
- **File Spark ghi ra bị `Under-replicated` (target 3, live 2):** `spark/conf/core-site.xml` phải khai báo `dfs.replication=2` (đã có sẵn trong repo) để khớp cụm 2 DataNode; nếu thiếu, mặc định Hadoop client ghi 3 bản sao và `hdfs fsck` sẽ báo under-replicated.
