# Mô hình Random Forest cho dự đoán khách hàng rời bỏ dịch vụ viễn thông

## 1. Thuật toán và lý do lựa chọn

Random Forest là phương pháp học kết hợp (ensemble) gồm nhiều cây quyết định được huấn luyện song song trên các mẫu bootstrap khác nhau; tại mỗi nút chia, cây chỉ xét một tập con đặc trưng ngẫu nhiên, sau đó kết quả được tổng hợp bằng bỏ phiếu (phân loại) hoặc lấy trung bình (xác suất). Cơ chế ngẫu nhiên kép này giúp giảm phương sai và hạn chế hiện tượng học thuộc so với một cây đơn lẻ. Với bài toán churn của bộ dữ liệu Telco, Random Forest phù hợp vì xử lý tốt tương tác phi tuyến giữa các biến, không nhạy với thang đo sau khi mã hóa One-Hot, chịu được nhiễu và ngoại lệ, đồng thời cung cấp độ quan trọng đặc trưng phục vụ giải thích mô hình. Mô hình được so sánh với Logistic Regression, Decision Tree và XGBoost của các thành viên cùng nhóm.

## 2. Tiền xử lý dùng chung

Toàn bộ mô hình sử dụng `build_preprocessor(scale_numeric=False)` trong `src/preprocess.py`: các biến số (`tenure`, `MonthlyCharges`, `TotalCharges` còn giá trị thiếu) được điền bằng trung vị, các biến phân loại được điền bằng giá trị phổ biến nhất rồi mã hóa One-Hot. Bộ biến đổi được ghép trong `imblearn.pipeline.Pipeline` để mọi phép cân bằng dữ liệu chỉ chạy trên fold huấn luyện, tránh rò rỉ thông tin sang fold kiểm định. Tập huấn luyện gồm 5634 dòng (80%), với tỷ lệ churn khoảng 26,5%; tập test được giữ kín cho đến bước đánh giá cuối.

## 3. Ba cấu hình cân bằng dữ liệu

Ba cách xử lý mất cân bằng được khảo sát: `none` (không xử lý), `weight` (gán `class_weight="balanced"`) và `smote` (sinh mẫu tổng hợp cho lớp thiểu số ngay trong pipeline). Ở cấu hình mặc định, `weight` nâng Recall từ 0,4763 lên 0,6341 trong khi Precision giảm từ 0,6263 xuống 0,5639; SMOTE gần như không cải thiện Recall (0,4890).

## 4. Không gian tìm kiếm và cách chọn

Mỗi cấu hình được tinh chỉnh bằng `RandomizedSearchCV` với 30 tổ hợp, kiểm định chéo StratifiedKFold 5 fold (shuffle, `random_state=42`), tối ưu theo PR-AUC (`average_precision`) và theo dõi thêm ROC-AUC, F1, Recall, Precision. Không gian gồm `n_estimators` ∈ {200, 300, 400, 600}, `max_depth` ∈ {None, 6, 8, 12, 16, 20}, `min_samples_leaf` ∈ {1, 2, 4, 8, 16}, `min_samples_split` ∈ {2, 5, 10, 20}, `max_features` ∈ {sqrt, log2, 0.3, 0.5}, riêng cấu hình `weight` thêm `class_weight` ∈ {balanced, balanced_subsample}.

## 5. Kết quả chính

Sau tinh chỉnh, PR-AUC đạt 0,6605 ± 0,0412 (`none`), 0,6602 ± 0,0418 (`weight`) và 0,6432 ± 0,0489 (`smote`), đều cải thiện khoảng 0,05 so với 0,6115 của baseline. Cấu hình `weight` có Recall cao nhất (0,7880) và F1 tốt nhất (0,6411) nhưng Precision thấp nhất (0,5408). Vì PR-AUC của `none` và `weight` chỉ chênh 0,0003, nằm trong phạm vi độ lệch chuẩn, nhóm chọn cấu hình đơn giản hơn là `none`, với bộ tham số `n_estimators=400, max_depth=12, min_samples_leaf=16, min_samples_split=5, max_features=0.3`, đạt ROC-AUC 0,8471 trên CV. [CẦN SỐ LIỆU: kết quả trên tập test]

## 6. Độ quan trọng đặc trưng

Theo độ quan trọng mặc định (impurity-based), các đặc trưng dẫn đầu là `Contract_Month-to-month` (0,181), `tenure` (0,159), `TotalCharges` (0,113), `OnlineSecurity_No` (0,075) và `MonthlyCharges` (0,071). Permutation importance trên tập kiểm định 20% cho thứ hạng tương tự: `Contract` (0,061), `tenure` (0,061), `InternetService` (0,051), `TotalCharges` (0,031) và `OnlineSecurity` (0,022); 9 trong 10 biến hàng đầu trùng nhau giữa hai cách tính. Kết quả nhất quán cho thấy loại hợp đồng, thời gian gắn bó và chi phí dịch vụ là các yếu tố quyết định hành vi rời bỏ.
