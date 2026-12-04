# HDFS bằng Docker — AFDA

Cụm HDFS gồm **1 NameNode và 2 DataNode** với hệ số nhân bản `replication = 2`, chạy Hadoop 3.2.1 trong Docker để lưu trữ toàn bộ tập dữ liệu chuyến bay và kết quả phân tích.

| Thành phần | Cổng host | Địa chỉ |
|---|---|---|
| NameNode Web UI | 9870 | http://localhost:9870 |
| HDFS RPC | 8020 | hdfs://localhost:8020 |
| DataNode 1 UI | 9864 | http://localhost:9864 |
| DataNode 2 UI | 9865 | http://localhost:9865 |

## 1. Khởi động cụm

Bật Docker Desktop trước khi chạy lệnh bên dưới:

```bash
cd hdfs
docker compose pull
docker compose up -d --wait --wait-timeout 180
docker compose ps
```

`--wait` bắt buộc để lệnh `load_data.sh` chỉ chạy sau khi NameNode và cả 2 DataNode báo `healthy`; nếu bỏ qua, lần chạy đầu có thể gặp `Connection refused` vì NameNode còn đang format. Kỳ vọng kết quả `docker compose ps`: cả 3 container đều có trạng thái `Up ... (healthy)`.

Mở http://localhost:9870 và kiểm tra mục **Datanodes** phải hiển thị **2 node In Service**.

## 2. Chuẩn bị và nạp dữ liệu

| Nguồn | Tệp tin | Đường dẫn máy thật | Đường dẫn trên HDFS |
|---|---|---|---|
| Kaggle 2009–2018 | `2009.csv` … `2018.csv` | `hdfs/data/kaggle/` | `/data/raw/flights/` |
| Lookup bổ trợ | `airports.csv`, `airlines.csv` | `hdfs/data/lookup/` | `/data/raw/lookup/` |

Đặt đúng các tệp CSV vào thư mục tương ứng rồi chạy lệnh nạp tự động bằng Git Bash hoặc Linux shell:

```bash
bash load_data.sh
```

Script tự kiểm tra header hợp lệ của dữ liệu BTS, đẩy toàn bộ tệp lên HDFS và chạy `hdfs fsck` để xác nhận phân tán block qua 2 DataNode.

## 3. Kiểm tra dữ liệu trên HDFS

```bash
docker compose exec namenode hdfs dfs -ls -h /data/raw/flights
docker compose exec namenode hdfs dfs -ls -h /data/raw/lookup
docker compose exec namenode hdfs dfs -du -s -h /data/raw
docker compose exec namenode hdfs fsck /data/raw/flights -files -blocks -locations | tail -10
```

## 4. Dừng cụm

```bash
docker compose down        # Dừng container nhưng giữ lại dữ liệu trong Volume
docker compose down -v     # Dừng và xóa sạch toàn bộ dữ liệu HDFS
```

## 5. Xử lý lỗi thường gặp

- **`No FileSystem for scheme "C"`:** Git Bash tự động chuyển đổi đường dẫn Linux thành đường dẫn Windows. Khắc phục bằng lệnh `export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'`.
- **`port is already allocated`:** Cổng `9870`, `8020`, `9864` hoặc `9865` đang bị ứng dụng khác chiếm. Tắt ứng dụng đó hoặc đổi cổng host bên trái trong `docker-compose.yml`.
- **NameNode UI chưa truy cập được ngay:** Đợi 30–60 giây ở lần chạy đầu tiên để NameNode hoàn tất format.
- **Tab Datanodes trống:** Kiểm tra log bằng `docker compose logs datanode1 --tail 50`.
- **`hdfs: command not found`:** Lệnh HDFS phải gọi thông qua `docker compose exec namenode hdfs ...`.
