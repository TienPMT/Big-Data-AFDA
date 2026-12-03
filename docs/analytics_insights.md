# TỔNG HỢP PHÁT HIỆN VÀ KHUYẾN NGHỊ NGHIỆP VỤ (AFDA)

**Phạm vi dữ liệu:** 61,556,964 chuyến bay nội địa Hoa Kỳ (2009–2018) từ tầng Clean (`/data/clean/flights/`) và kết quả kiểm thử mẫu `sample_clean.parquet` (100,774 chuyến).  
**Người thực hiện:** Cường — Nhánh `feat/analytics`

---

## 1. Các phát hiện chính (Key Findings)

1. **Tổng quan 10 năm và năm đỉnh điểm rủi ro:**
   - Trong giai đoạn 2009–2018, tổng cộng có **61,556,964** chuyến bay sạch; trong đó **973,209** chuyến bị hủy (**1.58%**), **11,390,741** chuyến trễ từ 15 phút trở lên (**18.80%** tập không hủy), và **4,417,598** sự kiện nghiêm trọng (**7.18%**).
   - Năm **2014** ghi nhận mức độ bất ổn cao nhất thập kỷ với **21.79%** chuyến trễ ≥ 15 phút, **8.46%** sự kiện nghiêm trọng và trễ đến trung bình **7.33 phút**. Ngược lại, năm **2012** ổn định nhất (**16.87%** trễ ≥ 15 phút, **6.16%** sự kiện nghiêm trọng).

2. **Hiệu ứng trễ dây chuyền (`LateAircraft`) chiếm tỷ trọng lớn nhất:**
   - Xét tổng số phút trễ có nguyên nhân trong 10 năm: **Máy bay chặng trước đến trễ (`LateAircraft`) chiếm 39.98%**, đứng đầu toàn hệ thống; tiếp theo là **Lỗi nội bộ hãng bay (`Carrier`) 30.60%**, **Hệ thống không lưu quốc gia (`NAS`) 24.73%**, **Thời tiết (`Weather`) 4.56%** và **An ninh (`Security`) 0.13%**.

3. **Hiệu ứng domino tăng mạnh từ sáng sớm đến tối muộn (`domino_hourly`):**
   - Kiểm chứng trên dữ liệu mẫu theo 24 khung giờ (`dep_hour` 0–23) cho thấy: vào sáng sớm (**06h–07h**), trễ do máy bay chặng trước chỉ ở mức **0.47–0.49 phút**.
   - Càng về cuối ngày, độ trễ tích tụ càng lớn: tăng lên **3.06 phút** lúc 10h, **5.42 phút** lúc 15h, và đạt đỉnh **8.17–8.27 phút** vào khung giờ **18h–20h** (gấp hơn **16 lần** so với 06h sáng).

4. **Sự kiện thời tiết cực đoan tạo ra các ngày tê liệt diện rộng (`extreme_days`):**
   - Các ngày đứng đầu bảng sự kiện cực đoan khớp trực tiếp với các đợt bão tuyết mùa đông lịch sử tại Hoa Kỳ, nổi bật là **06/01/2014** (tỷ lệ sự kiện nghiêm trọng **53.57%**, hủy **17.86%** trên tập mẫu) và **03/01/2014** (`weather_delay_min` tăng vọt).
   - Điều này khẳng định dù `Weather` chỉ chiếm **4.56%** tổng phút trễ cả 10 năm, nhưng lại là tác nhân chính gây ra các ngày sụp đổ lịch bay cục bộ.

5. **Điểm nóng sân bay Hub lớn:**
   - Trong 5 sân bay đông nhất, **Chicago O'Hare (`ORD`)** có rủi ro cao nhất với **23.95%** chuyến trễ và **10.58%** sự kiện nghiêm trọng trên 3,001,285 chuyến.
   - **Atlanta (`ATL`)** khai thác lưu lượng lớn nhất (3,903,244 chuyến) nhưng kiểm soát tỷ lệ trễ tốt hơn ở mức **18.02%**.

6. **Chênh lệch độ ổn định giữa các hãng hàng không:**
   - **Delta Air Lines (`DL`)** duy trì hiệu suất vận hành ổn định hàng đầu với tỷ lệ trễ chỉ **15.07%** và tỷ lệ hủy **0.80%** trên 7,841,880 chuyến.

---

## 2. Khuyến nghị ứng dụng thực tế

### 2.1 Đối với Hãng hàng không
- **Tăng thời gian quay đầu (turnaround buffer) cho các chặng chiều–tối (16h–21h):** Vì `LateAircraft` chiếm 39.98% tổng phút trễ và tăng vọt vào cuối ngày, việc bố trí thêm thời gian đệm hoặc tàu bay dự phòng tại các sân bay Hub sẽ giúp cắt đứt chuỗi trễ dây chuyền.
- **Ưu tiên tối ưu quy trình nội bộ (`Carrier` 30.60%):** Tập trung vào bảo dưỡng nhanh và điều phối tổ bay ở các khung giờ cao điểm buổi chiều.

### 2.2 Đối với Ban điều hành Sân bay Hub (đặc biệt như `ORD`)
- **Phân bổ slot cất/hạ cánh hợp lý và cảnh báo sớm thời tiết:** Tại các Hub có mật độ cao và dễ chịu ảnh hưởng thời tiết mùa đông như `ORD`, cần kích hoạt quy trình điều phối không lưu (`NAS`) sớm trước 24–48 giờ khi có dự báo bão tuyết để giảm ùn ứ dây chuyền.

### 2.3 Đối với Hành khách đặt vé
- **Ưu tiên bay sáng sớm (05h–08h):** Đây là khung giờ ít chịu ảnh hưởng của hiệu ứng domino nhất (`avg_late_aircraft_min < 1.5 phút`).
- **Tránh nối chuyến sát giờ vào buổi tối (18h–21h) tại các Hub lớn:** Nên chọn thời gian nối chuyến tối thiểu 90–120 phút nếu bay qua `ORD` hoặc vào mùa đông (tháng 12–tháng 2), và ưu tiên các hãng có tỷ lệ hủy/trễ thấp như `DL`.
