# HDFS bằng Docker — Đồ án 7 (AFDA — Airline Flight Delay Analysis)

Cụm HDFS tối giản để lưu dataset chuyến bay: **1 NameNode + 2 DataNode**, replication = 2
(Hadoop 3.2.1 trong container — lệnh `hdfs dfs` giống hệt lab Hadoop của môn).

| Thành phần | Cổng host | Địa chỉ |
|---|---|---|
| NameNode Web UI | 9870 | http://localhost:9870 |
| HDFS RPC (fs.defaultFS) | 8020 | hdfs://localhost:8020 |
| DataNode 1 UI | 9864 | http://localhost:9864 |
| DataNode 2 UI | 9865 | http://localhost:9865 |

## 1. Khởi động

```bash
# Bật Docker Desktop trước, đợi khởi động xong
cd hdfs
docker compose pull      # lần đầu ~1.5 GB
docker compose up -d
docker compose ps        # cả 3 service phải là running/healthy
```

Kiểm tra UI: mở http://localhost:9870 → tab **Datanodes** phải thấy **2 node In Service**.

## 2. Dataset chính thức (đã chốt với GVHD)

| Nguồn | File | Trên máy thật | Trên HDFS |
|---|---|---|---|
| Kaggle 2009–2018 (~58.6 triệu dòng, ~7–8 GB CSV, đủ 5 cột nguyên nhân delay) | `2009.csv` … `2018.csv` | `hdfs/data/kaggle/` | `/data/raw/flights/` |
| Lookup sân bay & hãng bay (< 50 KB, từ `usdot/flight-delays`) | `airports.csv`, `airlines.csv` | `hdfs/data/lookup/` | `/data/raw/lookup/` |

Link tải:
- **Dữ liệu chính:** https://www.kaggle.com/datasets/yuanyuwendymu/airline-delay-and-cancellation-data-2009-2018  
  (Download zip ~1.95 GB → giải nén lấy 10 file `2009.csv` … `2018.csv` đặt vào `hdfs/data/kaggle/`).
- **Dữ liệu tra cứu (tọa độ sân bay & tên hãng đầy đủ):** https://www.kaggle.com/datasets/usdot/flight-delays  
  (chỉ cần lấy 2 file `airports.csv` và `airlines.csv` đặt vào `hdfs/data/lookup/`).

Nạp tất cả lên HDFS bằng một lệnh (script tự kiểm tra header CSV, nạp và chạy `hdfs fsck`):

```bash
bash load_data.sh
```

> **Git Bash trên Windows:** script đã tự đặt `export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'`. Nếu gõ tay lệnh `docker compose exec namenode hdfs dfs ...` trong Git Bash, bạn phải export 2 biến này trước để `/data/...` không bị đổi thành `C:\...`. (PowerShell / CMD không bị lỗi này.)

## 3. Kiểm tra dữ liệu

```bash
docker compose exec namenode hdfs dfs -ls -h /data/raw/flights
docker compose exec namenode hdfs dfs -ls -h /data/raw/lookup
docker compose exec namenode hdfs dfs -du -h /data/raw/flights
# Xác nhận mỗi block có 2 bản sao nằm trên 2 DataNode khác nhau
docker compose exec namenode hdfs fsck /data/raw/flights -files -blocks -locations | tail -10
```

## 4. Dừng / xóa

```bash
docker compose down        # dừng, GIỮ dữ liệu HDFS (named volume)
docker compose down -v     # dừng và XÓA SẠCH dữ liệu HDFS + format lại NameNode
```

## Lỗi thường gặp

- **`No FileSystem for scheme "C"`** → Git Bash đang chuyển `/data` thành `C:\data`; chạy `export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'`.
- **Cổng 9000 bận** → file compose đã map RPC ra host **8020**; client ngoài Docker dùng `hdfs://localhost:8020`.
- **`port is already allocated`** → cổng 9870/8020/9864/9865 đang bị app khác dùng; tắt app đó hoặc đổi cổng trái trong `docker-compose.yml`.
- **NameNode UI mở không được ngay** → đợi ~30–60 s sau `up` (NameNode cần format lần đầu).
- **Datanodes tab trống** → `docker compose logs datanode1 --tail 50`, thường do chưa có mạng `hdfs-net` hoặc NameNode chưa healthy.
- **`hdfs: command not found`** → phải chạy qua `docker compose exec namenode hdfs ...`, không chạy trực tiếp trên Windows.
