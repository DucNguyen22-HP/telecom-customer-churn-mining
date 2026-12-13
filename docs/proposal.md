# Đề xuất Đề tài (Project Proposal)

## 1. Thông tin chung
- **Tên đề tài (Tiếng Việt):** Khai phá dữ liệu khách hàng viễn thông nhằm dự đoán nguy cơ rời bỏ dịch vụ và phân tích các yếu tố ảnh hưởng
- **Tên đề tài (Tiếng Anh):** Telecom Customer Data Mining for Churn Prediction and Factor Analysis
- **Repository:** `telecom-customer-churn-mining`

## 2. Bối cảnh & Bài toán
Các doanh nghiệp viễn thông đối mặt với tỷ lệ khách hàng rời bỏ dịch vụ (customer churn) cao, trong khi chi phí thu hút khách hàng mới tốn kém hơn nhiều so với giữ chân khách hàng hiện tại.

Bài toán Data Mining của nhóm hướng tới **3 lớp nội dung**:
1. **Khai phá & phân tích dữ liệu (EDA & Statistical Analysis):** Phát hiện đặc điểm, xu hướng và mối liên hệ giữa hành vi khách hàng với tình trạng churn.
2. **Xây dựng mô hình dự đoán:** Huấn luyện và so sánh 4 mô hình phân loại (Logistic Regression, Decision Tree, Random Forest, XGBoost), kết hợp thực nghiệm xử lý mất cân bằng dữ liệu và tối ưu ngưỡng dự đoán.
3. **Diễn giải & đề xuất ứng dụng:** Sử dụng SHAP để xác định các yếu tố đóng góp vào dự đoán, phân nhóm rủi ro khách hàng (Low / Medium / High) và đề xuất chiến lược giữ chân.

## 3. Dữ liệu & Phạm vi
- **Dataset:** IBM Telco Customer Churn (~7.043 bản ghi, 21 thuộc tính, nhãn mục tiêu `Churn` Yes/No với tỷ lệ churn ~26,5%).
- **Phạm vi (Scope):**
  - Đây là dữ liệu dạng bảng tĩnh, **không** định vị hệ thống là dự báo real-time.
  - Kết quả SHAP giải thích mức đóng góp vào dự đoán của mô hình, **không** khẳng định quan hệ nhân quả.

## 4. Phương pháp đánh giá
- Chia train/test theo tỷ lệ 80/20 có `stratify=y` và cố định `RANDOM_STATE = 42`.
- Đánh giá bằng: **Precision, Recall, F1-score, ROC-AUC, PR-AUC (metric chính), Confusion Matrix**. Không dùng Accuracy làm tiêu chí duy nhất.
