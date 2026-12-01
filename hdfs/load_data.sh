#!/usr/bin/env bash
# Nạp dataset Kaggle 2009-2018 (~58.6M dòng) + lookup (airports, airlines) lên HDFS.
# Chạy từ thư mục hdfs/:  bash load_data.sh
set -euo pipefail
cd "$(dirname "$0")"

# Git Bash trên Windows sẽ đổi /data/... thành C:\... nếu không tắt
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'

die()  { echo "LỖI: $*" >&2; exit 1; }
warn() { echo "CẢNH BÁO: $*" >&2; }
step() { echo; echo "== $* =="; }

step "1/4 Kiểm tra file trên máy"
shopt -s nullglob
kaggle_files=(data/kaggle/*.csv)
lookup_files=(data/lookup/*.csv)
shopt -u nullglob

[ "${#kaggle_files[@]}" -gt 0 ] \
  || die "Chưa có CSV trong data/kaggle/ (đặt 2009.csv ... 2018.csv vào đó)"

first_kaggle="${kaggle_files[0]}"
header_line=$(head -1 "$first_kaggle")
echo "$header_line" | grep -q 'FL_DATE' \
  || die "$first_kaggle thiếu cột FL_DATE — kiểm tra lại file CSV BTS"
echo "$header_line" | grep -q 'CARRIER_DELAY' \
  || die "$first_kaggle thiếu cột CARRIER_DELAY — nhầm dataset?"

echo "OK: ${#kaggle_files[@]} file Kaggle trong data/kaggle/, ${#lookup_files[@]} file trong data/lookup/"

step "2/4 Nạp dữ liệu chuyến bay lên /data/raw/flights"
docker compose exec -T namenode hdfs dfs -mkdir -p /data/raw/flights /data/raw/lookup
for f in "${kaggle_files[@]}"; do
  name=$(basename "$f")
  echo "-- $name ($(du -h "$f" | cut -f1))"
  docker compose exec -T namenode hdfs dfs -put -f "/data/host/kaggle/$name" /data/raw/flights/
done

step "3/4 Nạp bảng tra cứu lên /data/raw/lookup"
if [ "${#lookup_files[@]}" -gt 0 ]; then
  for f in "${lookup_files[@]}"; do
    name=$(basename "$f")
    echo "-- $name ($(du -h "$f" | cut -f1))"
    docker compose exec -T namenode hdfs dfs -put -f "/data/host/lookup/$name" /data/raw/lookup/
  done
else
  warn "Chưa có file trong data/lookup/ (airports.csv, airlines.csv). Nhớ bổ sung trước khi chạy 02_aggregate.py!"
fi

step "4/4 Nghiệm thu"
docker compose exec -T namenode hdfs dfs -ls -h /data/raw/flights
if [ "${#lookup_files[@]}" -gt 0 ]; then
  docker compose exec -T namenode hdfs dfs -ls -h /data/raw/lookup
fi
echo "-- Tổng dung lượng logic (nhân 2 trên đĩa vì replication = 2):"
docker compose exec -T namenode hdfs dfs -du -s -h /data/raw
docker compose exec -T namenode hdfs fsck /data/raw 2>/dev/null | tail -3
