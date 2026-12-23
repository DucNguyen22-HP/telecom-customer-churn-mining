# Đề xuất Chiến lược Giữ chân Khách hàng theo Phân nhóm Nguy cơ (Gói K — Bản Chính Thức)

**Mô hình nguồn:** `xgboost` · **Tập đánh giá:** Holdout Test (`data/processed/test.csv`, n = 1409, 374 ca churn) · **Phương pháp phân tầng:** `threshold`  
> Lưu ý: SHAP giải thích mức đóng góp của từng đặc trưng vào dự đoán của mô hình, không chứng minh quan hệ nhân quả.

## 1. Bảng chân dung 3 nhóm nguy cơ (Holdout Test)

| Nhóm rủi ro | Số KH | Tỷ trọng KH | Tỷ lệ churn thực tế | Tỷ trọng churn bắt được | Doanh thu tháng mất vì churn ($) | Tenure TB (tháng) | Cước tháng TB ($) | % Month-to-month | % Fiber optic | % Electronic check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Low** | 892 | 63.3% | 10.1% | 24.1% | 6,121.40 | 42.4 | 56.89 | 31.1% | 25.2% | 16.5% |
| **Medium** | 317 | 22.5% | 44.8% | 38.0% | 10,421.25 | 20.9 | 73.66 | 95.6% | 66.9% | 59.0% |
| **High** | 200 | 14.2% | 71.0% | 38.0% | 11,259.05 | 6.4 | 78.15 | 100.0% | 83.0% | 77.0% |

## 2. Kế hoạch hành động theo từng nhóm

### Nhóm Low Risk — P3 — Duy trì & tối ưu chi phí chăm sóc
- **Quy mô & rủi ro:** 892 khách hàng (63.3% tập test), tỷ lệ churn thực tế **10.1%** (chiếm **24.1%** tổng số ca churn).
- **Chân dung định lượng thực nghiệm:** tenure TB 42.4 tháng, cước TB $56.89/tháng, 31.1% hợp đồng Month-to-month, 25.2% Fiber optic, 16.5% Electronic check, 28.3% chưa có TechSupport.
- **Hành động đề xuất:** 1) Không phát ưu đãi giảm giá sâu (tránh lãng phí ngân sách); 2) Chương trình khách hàng thân thiết (loyalty points, tri ân mốc năm sử dụng); 3) Cross-sell/upsell nhẹ các dịch vụ giải trí hoặc nâng băng thông.
- **Kênh triển khai:** Tự động hóa chi phí thấp (App / Email định kỳ).
- **KPI theo dõi:** Chi phí giữ chân thấp, duy trì CLV và tỷ lệ gia hạn tự nhiên.

### Nhóm Medium Risk — P2 — Nuôi dưỡng & phòng ngừa rời bỏ
- **Quy mô & rủi ro:** 317 khách hàng (22.5% tập test), tỷ lệ churn thực tế **44.8%** (chiếm **38.0%** tổng số ca churn).
- **Chân dung định lượng thực nghiệm:** tenure TB 20.9 tháng, cước TB $73.66/tháng, 95.6% hợp đồng Month-to-month, 66.9% Fiber optic, 59.0% Electronic check, 76.7% chưa có TechSupport.
- **Hành động đề xuất:** 1) Gửi gói combo gia tăng gắn kết (bundle bảo mật/sao lưu mức giá ưu đãi); 2) Khảo sát nhanh mức độ hài lòng (CSAT/NPS) để phát hiện sớm rủi ro; 3) Khuyến khích chuyển sang thanh toán tự động giảm phí định kỳ.
- **Kênh triển khai:** Email marketing tự động + In-app notification + SMS.
- **KPI theo dõi:** Tỷ lệ nâng cấp gói dịch vụ, giảm tỷ lệ dịch chuyển sang nhóm High.

### Nhóm High Risk — P1 — Can thiệp ngay (Chủ động 1-1)
- **Quy mô & rủi ro:** 200 khách hàng (14.2% tập test), tỷ lệ churn thực tế **71.0%** (chiếm **38.0%** tổng số ca churn).
- **Chân dung định lượng thực nghiệm:** tenure TB 6.4 tháng, cước TB $78.15/tháng, 100.0% hợp đồng Month-to-month, 83.0% Fiber optic, 77.0% Electronic check, 96.0% chưa có TechSupport.
- **Hành động đề xuất:** 1) Gọi CSKH chủ động kiểm tra chất lượng đường truyền và điểm nghẽn dịch vụ; 2) Ưu đãi chuyển đổi sang hợp đồng 12 tháng (giảm 15–20% trong 3 tháng đầu); 3) Tặng dùng thử 3 tháng gói TechSupport + OnlineSecurity; 4) Tặng voucher khuyến khích chuyển sang thanh toán tự động (Auto-pay).
- **Kênh triển khai:** Outbound Call + Zalo/SMS cá nhân hóa + Email ưu đãi.
- **KPI theo dõi:** Tỷ lệ chuyển đổi hợp đồng dài hạn, tỷ lệ giữ chân sau 60–90 ngày.
