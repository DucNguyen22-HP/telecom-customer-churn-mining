# Chương: Phân tích khám phá dữ liệu (EDA)

Nguồn số liệu: `notebooks/eda.ipynb` (bước D1–D5) và các bảng trong `tables/`. Hình minh họa nằm trong `figures/`.

---

## Phát hiện chính

Xếp theo mức độ quan trọng.

1. **Loại hợp đồng là yếu tố phân loại liên hệ mạnh nhất với churn.**
   - Số liệu: churn ở hợp đồng tháng 42,84% (n=3.095) so với 11,04% ở hợp đồng một năm và 2,87% ở hợp đồng hai năm; Chi-square χ²=958,6, p≈7,1e−209, Cramér's V=0,41.
   - Hình: `eda_churn_Contract.png`
   - Hàm ý: thúc đẩy khách chuyển sang hợp đồng dài hạn (gia hạn, ưu đãi hợp đồng năm) là đòn bẩy giữ chân mạnh nhất trong dữ liệu.

2. **Thời gian gắn bó (tenure) phân tách hai nhóm mạnh nhất khi xét kích thước hiệu ứng.**
   - Số liệu: Mann-Whitney p≈1,0e−166, Cliff's delta = −0,479 (mức lớn); median tenure 10 tháng (nhóm rời đi) so với 37 tháng (nhóm ở lại); churn 47,38% ở nhóm 0–12 tháng giảm còn 9,35% ở nhóm 49–72 tháng.
   - Hình: `eda_churn_tenure_group.png`, `eda_boxplot_bien_so.png`
   - Hàm ý: rủi ro tập trung ở năm đầu; chương trình chăm sóc khách mới quyết định phần lớn churn.

3. **Cáp quang và thanh toán bằng séc điện tử là hai nhóm rủi ro cao.**
   - Số liệu: churn 41,60% (cáp quang, n=2.493) so với 7,46% (không dùng internet); 45,55% (Electronic check, n=1.877) so với 15,64% (thẻ tín dụng); Cramér's V với Churn 0,32 và 0,31.
   - Hình: `eda_churn_InternetService.png`, `eda_churn_PaymentMethod.png`
   - Hàm ý: cải thiện chất lượng dịch vụ cáp quang và khuyến khích thanh toán tự động có thể giảm churn.

4. **Khách có dịch vụ hỗ trợ kỹ thuật / bảo mật trực tuyến rời đi ít hơn rõ rệt.**
   - Số liệu: TechSupport "No" 41,74% so với "Yes" 14,75% (V=0,35); OnlineSecurity "No" 41,44% so với "Yes" 14,77% (V=0,34).
   - Hình: `eda_churn_TechSupport.png`, `eda_churn_OnlineSecurity.png`
   - Hàm ý: dịch vụ chăm sóc đi kèm vừa tăng doanh thu vừa là tín hiệu giữ chân.

5. **Phí hàng tháng cao đi kèm rời bỏ nhiều hơn, nhưng quan hệ không đơn điệu.**
   - Số liệu: median MonthlyCharges 79,60 USD (rời đi) so với 64,90 USD (ở lại), Cliff's delta = +0,235; churn theo phân vị tăng từ 9,53% lên 36,17% rồi giảm nhẹ còn 32,33% ở nhóm đắt nhất.
   - Hình: `eda_churn_mc_quintile.png`, `eda_scatter_monthly_vs_tenure.png`
   - Hàm ý: giá cao gắn với rủi ro, nhưng cần mô hình phi tuyến để bắt đúng dạng.

6. **Lớp Churn mất cân bằng.**
   - Số liệu: 1.495 khách rời đi (26,54%) so với 4.139 (73,46%).
   - Hình: `eda_churn_overall.png`
   - Hàm ý: dùng stratified CV và chỉ số phù hợp (F1, AUC, recall) thay vì accuracy.

7. **Chỉ hai biến phân loại không có liên hệ với churn.**
   - Số liệu: gender V=0,008 (p=0,241), PhoneService V=0 (p=0,510); cả hai vẫn không có ý nghĩa sau hiệu chỉnh BH.
   - Hình: `eda_churn_gender.png`
   - Hàm ý: có thể loại khỏi phần giải thích mà không mất thông tin.

---

## Giả thuyết cho mô hình hóa

1. **H1:** `Contract` sẽ là biến có ảnh hưởng lớn nhất trong Logistic Regression và xuất hiện trong SHAP top-3; hợp đồng tháng làm tăng xác suất churn mạnh nhất.
2. **H2:** `tenure` sẽ là biến quan trọng hàng đầu ở cả hai mô hình, với quan hệ giảm dần theo thời gian gắn bó (có thể phi tuyến, nên giả thuyết là cây sẽ tách nó thành nhiều điểm cắt ở khoảng 0–12 tháng).
3. **H3:** `InternetService` = Fiber optic làm tăng rủi ro churn đáng kể so với DSL và "No internet", kể cả khi đã kiểm soát MonthlyCharges.
4. **H4:** Nhóm dịch vụ phụ thuộc internet (TechSupport, OnlineSecurity, OnlineBackup, DeviceProtection) sẽ có SHAP importance bị "chia đều" giữa các biến do tương quan cấu trúc cao (Cramér's V 0,71–0,73) — tổng ảnh hưởng có thể lớn hơn từng biến riêng lẻ.
5. **H5:** `MonthlyCharges` sẽ có ảnh hưởng trung bình và dạng phi tuyến (tăng theo giá đến một mức rồi chững/giảm), yếu hơn `tenure` và `Contract`.

---

## Phân tích khám phá dữ liệu

### 1. Tổng quan dữ liệu

Tập dữ liệu phân tích là tập train (80%) của bộ Telco Customer Churn sau tiền xử lý: 5.634 dòng và 20 cột, không còn `customerID`. Biến mục tiêu `Churn` đã mã hóa 0/1 với 1.495 khách rời đi (26,54%) và 4.139 khách ở lại (73,46%) — mức mất cân bằng điển hình của bài toán dự báo churn, cần được tính đến khi chọn chỉ số đánh giá.

Về chất lượng dữ liệu: chỉ `TotalCharges` có giá trị thiếu, 10 dòng (0,18%). Cả 10 dòng đều có `tenure = 0` và `Churn = 0`, tức khách chưa có lịch sử tính phí chứ không phải lỗi ngẫu nhiên; không có cột nào khác thiếu giá trị. Có 14 dòng trùng lặp hoàn toàn cần thống nhất cách xử lý với phần tiền xử lý. Các cột phân loại sạch, chỉ chứa các giá trị cấu trúc như "No internet service" (luôn đúng 1.207 khách, bằng số khách không dùng internet) và "No phone service" (529 khách).

### 2. Phân tích biến phân loại

Tỷ lệ churn tổng thể được dùng làm mốc so sánh 26,54%.

[Hình: eda_churn_Contract.png]
Hợp đồng là biến phân biệt mạnh nhất: churn 42,84% ở hợp đồng tháng, 11,04% ở hợp đồng một năm và chỉ 2,87% ở hợp đồng hai năm.

[Hình: eda_churn_InternetService.png]
Khách dùng cáp quang rời đi 41,60%, DSL 19,03%, khách không dùng internet 7,46%.

[Hình: eda_churn_PaymentMethod.png]
Thanh toán bằng séc điện tử có churn 45,55%, cao nhất trong bốn phương thức; các phương thức tự động còn lại ở 15,64–19,29%.

[Hình: eda_churn_TechSupport.png]
[Hình: eda_churn_OnlineSecurity.png]
Khách không có hỗ trợ kỹ thuật rời đi 41,74% so với 14,75% khi có; con số tương tự cho bảo mật trực tuyến (41,44% so với 14,77%).

[Hình: eda_churn_tenure_group.png]
Churn giảm đơn điệu theo thời gian gắn bó: 47,38% (0–12 tháng), 28,89% (13–24), 20,52% (25–48), 9,35% (49–72 tháng).

[Hình: eda_churn_senior_label.png]
Khách lớn tuổi rời đi 41,96% so với 23,57% ở nhóm còn lại. Các nhóm rủi ro phụ khác: hóa đơn không giấy 33,52% so với 16,17%, không có người thân 32,97% so với 19,53%, không có người phụ thuộc 31,14% so với 15,96%. Giới tính gần như không phân biệt: 27,24% (nữ) so với 25,86% (nam).

### 3. Phân tích biến số

[Hình: eda_hist_bien_so.png]
[Hình: eda_boxplot_bien_so.png]

So sánh hai nhóm churn:

| Biến | Nhóm | Mean | Median | Std | Min | Max |
|---|---|---|---|---|---|---|
| tenure | Không rời | 37,55 | 37 | 24,14 | 0 | 72 |
| tenure | Rời đi | 17,96 | 10 | 19,54 | 1 | 72 |
| MonthlyCharges | Không rời | 61,62 | 64,90 | 31,08 | 18,40 | 118,75 |
| MonthlyCharges | Rời đi | 74,47 | 79,60 | 24,52 | 18,85 | 118,35 |
| TotalCharges | Không rời | 2.572,72 | 1.688,90 | 2.342,42 | 18,80 | 8.672,45 |
| TotalCharges | Rời đi | 1.529,88 | 712,75 | 1.885,86 | 18,85 | 8.684,80 |

Khách rời đi có median tenure ngắn hơn nhiều (10 so với 37 tháng) và trả phí tháng cao hơn (79,60 so với 64,90 USD). TotalCharges của nhóm rời đi thấp hơn vì phụ thuộc vào tenure tích lũy. Cả ba biến đều lệch phải; tenure lệch mạnh do nhiều khách mới, MonthlyCharges có nhiều đỉnh, TotalCharges lệch rất mạnh. Quy tắc IQR không phát hiện ngoại lai nào ở cả ba biến (0,00%), nên không cần cắt điểm ngoại lai trước khi kiểm định.

[Hình: eda_scatter_monthly_vs_tenure.png]
Scatter MonthlyCharges theo tenure tô màu theo churn cho thấy khách rời đi tập trung ở vùng tenure thấp đến trung bình với phí tháng trung bình đến cao, không có cụm tách biệt hoàn toàn.

[Hình: eda_churn_mc_quintile.png]
Theo 5 nhóm phân vị của MonthlyCharges, churn tăng từ 9,53% (nhóm rẻ nhất) lên 36,17% (nhóm 79,19–94,30 USD) rồi giảm nhẹ còn 32,33% ở nhóm đắt nhất.

### 4. Tương quan giữa các biến

[Hình: eda_spearman_heatmap.png]
Tương quan Spearman với Churn: tenure −0,37, TotalCharges −0,23, MonthlyCharges +0,18. Giữa các biến giải thích, tenure và TotalCharges tương quan rất mạnh (0,89), MonthlyCharges với TotalCharges 0,64, tenure với MonthlyCharges 0,28.

[Hình: eda_cramers_v_heatmap.png]
Cramér's V với Churn cao nhất ở Contract (0,41), TechSupport (0,35), OnlineSecurity (0,34), InternetService (0,32), PaymentMethod (0,31). Có 23 cặp biến liên hệ rất cao (V > 0,7 hoặc |Spearman| > 0,8), trong đó PhoneService–MultipleLines = 1,00, tenure–TotalCharges = 0,89, StreamingTV–StreamingMovies = 0,77, và một cụm ~18 cặp dịch vụ internet trong khoảng 0,71–0,73. Đây phần lớn là liên hệ cấu trúc: các cột dịch vụ internet cùng chia sẻ giá trị "No internet service" ở đúng 1.207 khách. Với Logistic Regression, đa cộng tuyến này làm hệ số không ổn định; Random Forest ít bị ảnh hưởng hơn nhưng importance (và SHAP) sẽ bị chia đều giữa các biến trùng thông tin.

### 5. Kiểm định thống kê

Mức ý nghĩa alpha = 0,05. Chi-square độc lập được dùng cho biến phân loại (H0: độc lập với Churn), Mann-Whitney U cho biến số (H0: phân phối giống nhau ở hai nhóm), vì Shapiro-Wilk trên mẫu con ngẫu nhiên (500/nhóm, random_state=42) cho W từ 0,788 đến 0,933 với mọi p-value < 1e−13, bác bỏ giả định chuẩn. Có 19 kiểm định nên p-value được hiệu chỉnh Benjamini-Hochberg để kiểm soát dương tính giả.

Điều kiện tần số kỳ vọng ≥ 5 của Chi-square được thỏa ở cả 16 biến (nhỏ nhất 140,4). Kết quả: 17/19 kiểm định có ý nghĩa trước hiệu chỉnh và vẫn 17/19 sau hiệu chỉnh BH. Không có ý nghĩa: gender (p=0,241 → 0,254) và PhoneService (p=0,510 → 0,510).

Kích thước hiệu ứng (Cramér's V cho Chi-square, Cliff's delta cho Mann-Whitney) cho thấy thứ tự mạnh nhất: tenure (|δ|=0,479, mức lớn), Contract (V=0,41), TechSupport (0,35), OnlineSecurity (0,34), InternetService (0,32), TotalCharges (|δ|=0,31), PaymentMethod (0,31), MonthlyCharges (|δ|=0,24). Có ý nghĩa thống kê không đồng nghĩa có ý nghĩa thực tiễn: MultipleLines có p=0,0054 nhưng V chỉ 0,04 — với n=5.634 kiểm định dễ phát hiện khác biệt cực nhỏ; ngược lại gender và PhoneService không khác biệt ở cả hai thước đo.

### 6. Tổng kết

Dữ liệu sạch về cấu trúc (chỉ 10 NaN có lý do rõ ràng, 14 dòng trùng lặp cần quyết định xử lý), và các yếu tố liên hệ với churn nhất quán qua cả biểu đồ, hệ số tương quan lẫn kiểm định có hiệu chỉnh: hợp đồng ngắn hạn, khách mới, cáp quang, thanh toán séc điện tử, phí tháng cao và thiếu dịch vụ hỗ trợ/bảo mật đều gắn với rời bỏ nhiều hơn. tenure và Contract vừa có ý nghĩa thống kê vừa có kích thước hiệu ứng lớn nhất, nên là các biến ưu tiên cho mô hình và phần giải thích SHAP.

---

## Hạn chế

- Dữ liệu một thời điểm (cross-sectional): chỉ là ảnh chụp tại một thời điểm, không theo dõi khách qua thời gian.
- Không có thông tin thời điểm rời đi: không biết khách rời lúc nào, nên không phân tích được xu hướng thời gian hay nguy cơ theo thời gian (survival analysis không thực hiện được với dữ liệu này).
- Chưa kiểm soát biến gây nhiễu: các kiểm định đơn biến (Chi-square, Mann-Whitney) không kiểm soát đồng thời các biến khác; ví dụ liên hệ của cáp quang với churn có thể bị lẫn với giá cao. Kết quả đa biến cần được xác nhận bằng mô hình.
- EDA chỉ trên tập train: mọi kết luận dựa trên 5.634 dòng train; tập test không được dùng ở bước này để tránh rò rỉ thông tin, nên các phát hiện cần được xem lại khi đánh giá trên test.
