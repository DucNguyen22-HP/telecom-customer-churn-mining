# Đánh giá mô hình, Diễn giải SHAP & Đề xuất Chiến lược Giữ chân (Gói I, J, K — Bản Chính Thức)

**Phụ trách:** Thành viên 5 (Bảo)  
**Trạng thái:** **Hoàn tất chính thức trên tập Holdout Test (`data/processed/test.csv`, 1.409 khách hàng, 374 ca churn = 26,54%)** cho đủ **4 mô hình chốt** từ TV2 (Cường), TV3 (Huy) và TV4 (Đạt) — sẵn sàng bàn giao cho TV1 ghép báo cáo tổng hợp.

---

## 1. Đánh giá tổng hợp 4 mô hình, Tối ưu ngưỡng & Kiểm định thống kê (Gói I)

### 1.1. Bốn mô hình cuối được đánh giá đồng bộ
Cả 4 mô hình đều dùng chung bộ tiền xử lý không rò rỉ dữ liệu `src.preprocess.build_preprocessor()` và tập chia cố định `data/processed/train.csv` (5.634 KH) / `test.csv` (1.409 KH):
1. **XGBoost (tuned, `none`) — TV4 (Đạt, Gói G):** `n_estimators=500, max_depth=2, learning_rate=0.02, min_child_weight=15, subsample=0.6, colsample_bytree=1.0, reg_lambda=1.0`.
2. **Random Forest (tuned, `none`) — TV3 (Huy, Gói F):** `n_estimators=400, max_depth=12, min_samples_leaf=16, min_samples_split=5, max_features=0.3`.
3. **Logistic Regression (baseline, `none`) — TV2 (Cường, Gói E):** `C=1.0, solver="lbfgs", max_iter=1000`, chuẩn hóa 3 biến số.
4. **Decision Tree (baseline, `none`) — TV2 (Cường, Gói E):** `max_depth=5, min_samples_leaf=20`.

> **Ghi chú minh bạch về thiết kế thực nghiệm:** Theo phân công nhóm, hai mô hình của TV2 (`Logistic Regression`, `Decision Tree`) là **mô hình nền (baseline, chưa tinh chỉnh siêu tham số)**, trong khi hai mô hình cây tổng hợp của TV3 (`Random Forest`) và TV4 (`XGBoost`) đã qua tinh chỉnh siêu tham số. Khoảng cách hiệu năng dưới đây phản ánh đúng cấu hình bàn giao thực tế của cả 4 thành viên. Hàm `build_final_team_pipelines()` trong `src/evaluation.py` tự động đọc cấu hình từ `tables/rf_cau_hinh_cuoi.csv` và `reports/results/xgboost_best_params.json` khi các tệp này có mặt trên nhánh tích hợp.

### 1.2. Xác nhận tái lập 5-Fold CV & Khóa mô hình / ngưỡng trên `train.csv` (Zero Test Peeking)

Việc **chọn mô hình thắng cuộc** và **khóa toàn bộ các ngưỡng quyết định** đều thực hiện **100% trên 5-Fold CV / Out-of-Fold (OOF) của `train.csv`** trước khi đánh giá tập holdout test hay chuyển sang Notebook 07 ([06_cv_nested_stability.csv](../reports/results/06_cv_nested_stability.csv)):

| Mô hình | CV PR-AUC (5-fold) | CV ROC-AUC (5-fold) | Nested OOF Threshold (`max_f1`) | Nested OOF F1 | Ngưỡng `max_f1` | Ngưỡng `min_recall=0,80` | Ngưỡng `max_profit` *(save=30%)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost (TV4)** | **0,6651 ± 0,0472** | **0,8487 ± 0,0190** | **0,348 ± 0,018** | 0,6361 | **0,35** | **0,26** | **0,26** |
| Random Forest (TV3) | 0,6605 ± 0,0461 | 0,8471 ± 0,0183 | 0,328 ± 0,044 | **0,6389** | 0,36 | 0,27 | 0,28 |
| Logistic Regression (TV2) | 0,6520 ± 0,0492 | 0,8449 ± 0,0192 | 0,314 ± 0,024 | 0,6253 | 0,30 | 0,26 | 0,27 |
| Decision Tree (TV2) | 0,6152 ± 0,0324 | 0,8301 ± 0,0179 | 0,316 ± 0,026 | 0,6183 | 0,33 | 0,24 | 0,32 |

- Toàn bộ kết quả 5-fold CV khớp chính xác đến 4 chữ số thập phân với báo cáo bàn giao của TV2, TV3 và TV4.
- **XGBoost** đứng đầu về 5-Fold CV PR-AUC (`0,6651`) lẫn CV ROC-AUC (`0,8487`), đồng thời có độ ổn định ngưỡng `max_f1` qua 5 fold tốt nhất (`±0,018`, nhỏ hơn gấp đôi Random Forest `±0,044`).
- Mô hình lợi ích ròng kỳ vọng (`max_expected_profit`) sử dụng giả định chiến dịch thực tế có **tỷ lệ giữ chân thành công `save_rate = 30%`**, giá trị giữ chân `value_tp = 300 USD` (giá trị kỳ vọng mỗi TP `90 USD`) và chi phí chăm sóc `cost_contact = 25 USD` (điểm hòa vốn lý thuyết ≈ `0,278`). Nhờ vậy ngưỡng tối ưu lợi nhuận hội tụ hợp lý về **`0,26–0,32`** thay vì dạt quá thấp.

### 1.3. Kết quả chính thức trên tập Holdout Test (`data/processed/test.csv`, n = 1.409, 374 ca churn)

Mọi ngưỡng dưới đây đều được **khóa từ OOF tập train** rồi áp dụng **1 lần duy nhất** lên tập test (chi tiết đầy đủ tại [reports/results/06_test_metrics.csv](../reports/results/06_test_metrics.csv)):

| Mô hình | Thiết lập ngưỡng | Ngưỡng | PR-AUC (95% CI) | ROC-AUC | Brier | Log-Loss | Precision | Recall | F1 | F2 | FN | FP | Gắn cờ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** | `default_0.50` | 0,50 | **0,6727** *(0,632–0,713)* | **0,8494** | **0,1343** | **0,4101** | 0,6342 | 0,5053 | 0,5625 | 0,5268 | 185 | 109 | 21,1% |
| **XGBoost** | `oof_max_f1` | **0,35** | **0,6727** | **0,8494** | **0,1343** | **0,4101** | 0,5699 | **0,7086** | **0,6317** | 0,6757 | 109 | 200 | 33,0% |
| **XGBoost** | `oof_min_recall_0.80` / `oof_max_profit` | **0,26** | **0,6727** | **0,8494** | **0,1343** | **0,4101** | 0,5232 | **0,8155** | **0,6374** | **0,7335** | **69** | 278 | 41,4% |
| **Random Forest** | `default_0.50` | 0,50 | 0,6661 *(0,627–0,709)* | 0,8464 | 0,1353 | 0,4119 | 0,6500 | 0,4866 | 0,5566 | 0,5124 | 192 | 98 | 19,9% |
| **Random Forest** | `oof_max_f1` | 0,36 | 0,6661 | 0,8464 | 0,1353 | 0,4119 | 0,5763 | 0,6765 | 0,6224 | 0,6537 | 121 | 186 | 31,2% |
| **Random Forest** | `oof_min_recall_0.80` | 0,27 | 0,6661 | 0,8464 | 0,1353 | 0,4119 | 0,5286 | 0,7914 | 0,6338 | 0,7198 | 78 | 264 | 39,7% |
| **Logistic Regression** | `default_0.50` | 0,50 | 0,6604 *(0,615–0,706)* | 0,8430 | 0,1371 | 0,4182 | 0,6352 | 0,5214 | 0,5727 | 0,5408 | 179 | 112 | 21,8% |
| **Logistic Regression** | `oof_max_f1` | 0,30 | 0,6604 | 0,8430 | 0,1371 | 0,4182 | 0,5393 | 0,7701 | 0,6344 | 0,7094 | 86 | 246 | 37,9% |
| **Decision Tree** | `default_0.50` | 0,50 | 0,6215 *(0,584–0,665)* | 0,8334 | 0,1411 | 0,4707 | 0,6074 | 0,5294 | 0,5657 | 0,5434 | 176 | 128 | 23,1% |
| **Decision Tree** | `oof_max_f1` | 0,33 | 0,6215 | 0,8334 | 0,1411 | 0,4707 | 0,5286 | 0,7406 | 0,6169 | 0,6856 | 97 | 247 | 37,2% |

*(Lưu ý bàn giao cho TV3 Huy điền chỗ `[CẦN SỐ LIỆU: kết quả trên tập test]` trong `docs/rf_mo_ta.md`: Random Forest trên Holdout Test đạt `PR-AUC = 0,6661`, `ROC-AUC = 0,8464`; ở ngưỡng `0,50`: `P = 0,6500, R = 0,4866, F1 = 0,5566`; ở ngưỡng tối ưu OOF `t = 0,36`: `P = 0,5763, R = 0,6765, F1 = 0,6224`; ở `t = 0,27`: `P = 0,5286, R = 0,7914, F1 = 0,6338`.)*

### 1.4. Kiểm định thống kê cặp (Holm–Bonferroni), Hiệu chỉnh xác suất & Gain/Lift
- **Thứ hạng trên Holdout Test khớp 100% với 5-fold CV** (`XGBoost > Random Forest > Logistic Regression > Decision Tree`), chứng minh không có hiện tượng quá khớp vào tập train.
- **Kiểm định cặp trên Holdout Test ([06_pairwise_stats.csv](../reports/results/06_pairwise_stats.csv), Paired Stratified Bootstrap 1.000 lượt + Exact McNemar, kèm hiệu chỉnh đa kiểm định Holm–Bonferroni cho 3 phép so sánh):**
  - **`XGBoost vs Decision Tree`:** vượt trội áp đảo và giữ nguyên ý nghĩa thống kê rất mạnh sau hiệu chỉnh Holm–Bonferroni trên **cả 4 tiêu chí** ($\Delta\text{PR-AUC} = +0{,}0511$, $p_{\text{raw}} < 0{,}001$, $p_{\text{Holm}} < 0{,}001$; $\Delta\text{ROC-AUC} = +0{,}0159$, $p_{\text{Holm}} = 0{,}006$; $\Delta\text{Brier} = -0{,}0068$, $p_{\text{Holm}} < 0{,}001$; McNemar $p_{\text{Holm}} = 0{,}0106$).
  - **`XGBoost vs Logistic Regression`:** trước hiệu chỉnh đạt ý nghĩa ở ROC-AUC ($+0{,}0063$, $p_{\text{raw}} = 0{,}038$), Brier ($-0{,}0028$, $p_{\text{raw}} = 0{,}048$) và McNemar ($p_{\text{raw}} = 0{,}0206$); **sau hiệu chỉnh Holm–Bonferroni**, khác biệt **McNemar vẫn có ý nghĩa thống kê ($p_{\text{Holm}} = 0{,}0412$)**, trong khi ROC-AUC ($p_{\text{Holm}} = 0{,}076$) và Brier ($p_{\text{Holm}} = 0{,}096$) ở mức cận biên ($< 0{,}10$), còn PR-AUC ($\Delta = +0{,}0123$, $p_{\text{Holm}} = 0{,}56$) chưa đủ ý nghĩa trên 1.409 mẫu test.
  - **`XGBoost vs Random Forest`:** hai mô hình cây tổng hợp rất sát nhau trên 1.409 mẫu test ($\Delta\text{PR-AUC} = +0{,}0066$, $p_{\text{raw}} = 0{,}31$, $p_{\text{Holm}} = 0{,}56$; $p_{\text{Holm}} \ge 0{,}23$ trên mọi tiêu chí). Nhóm chốt **XGBoost** dựa trên 5-Fold CV PR-AUC cao nhất, đồng thời dẫn đầu nhất quán trên toàn bộ thước đo tập test và ổn định ngưỡng tốt nhất (`±0,018`).
- **So sánh hai điểm vận hành khuyến nghị cho `XGBoost`:**
  - **Chế độ cân bằng ngân sách (`t = 0,35`, `oof_max_f1`):** Recall tăng mạnh từ `50,5% → 70,9%` (giảm `FN` từ `185 → 109`), `F1 = 0,632`, `Precision = 57,0%`, chỉ gắn cờ **33,0%** tập khách hàng (465/1.409 KH) — phù hợp khi đội ngũ CSKH giới hạn quy mô gọi ra.
  - **Chế độ mở rộng độ phủ & tối ưu lợi nhuận (`t = 0,26`, trùng khớp cả `oof_min_recall_0.80` lẫn `oof_max_profit` với `save_rate = 30%`):** Recall đạt **81,6%** (chỉ còn `69/374` ca `FN`), đạt **`F1 = 0,637`** (cao nhất toàn bảng) và **`F2 = 0,734`**, gắn cờ **41,4%** tập khách hàng (583/1.409 KH) — phù hợp khi doanh nghiệp muốn tối đa hóa số ca churn phát hiện được ở chi phí chăm sóc vừa phải.
- **Kiểm định Hiệu chỉnh Xác suất ([06_calibration_summary.csv](../reports/results/06_calibration_summary.csv), `06_calibration_curve.png`):**
  - Cả 4 mô hình cuối dùng chiến lược `none` đều hiệu chỉnh rất tốt (`XGBoost: Brier = 0,1343, ECE = 0,0318, calibration_ratio = 0,994`).
  - Đối chiếu biến thể **`xgb_class_weight (raw)`** của TV4 cho thấy trọng số lớp đẩy xác suất trung bình tăng vọt lên **0,407** (so với 0,265 thực tế, `ECE = 0,142`, `Brier = 0,161`); sau khi áp **`calibrate_pipeline(..., method="sigmoid")`** trên tập train, xác suất khôi phục chuẩn xác về `0,265` (`ECE = 0,038`, `Brier = 0,135`).
- **Decile Gain & Lift của XGBoost trên Holdout Test ([06_lift_table.csv](../reports/results/06_lift_table.csv), `06_gain_lift_curves.png`):**
  - **Top 10% KH rủi ro nhất (Decile 1):** tỷ lệ churn thực tế **77,3%** (**Lift = 2,91x**), bắt được **29,1%** tổng số ca churn.
  - **Top 20% KH:** bắt được **47,9%** tổng số ca churn (**Lift = 2,39x**).
  - **Top 30% KH:** bắt được **68,4%** tổng số ca churn (**Lift = 2,28x**).

### 1.5. Phân tích lỗi (Error Analysis) & Subgroup Error Slicing (`XGBoost`, `t = 0,35`, Holdout Test)

| Nhóm lỗi | Số KH | Tỷ trọng | Xác suất TB | Tenure TB (tháng) | Cước tháng TB (USD) | % Month-to-month | % Fiber optic | % Electronic check | % Không TechSupport |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **TP** (Bắt đúng churn) | 265 | 18,8% | 0,616 | 11,6 | 77,25 | 100,0% | 79,6% | 68,3% | 86,4% |
| **FN** (Bỏ sót churn) | 109 | 7,7% | 0,201 | **33,8** | 67,25 | **58,7%** | 45,0% | 32,1% | 49,5% |
| **FP** (Cảnh báo nhầm) | 200 | 14,2% | 0,529 | 16,4 | 74,33 | **98,5%** | 69,0% | 67,5% | 83,0% |
| **TN** (Đoán đúng ở lại) | 835 | 59,3% | 0,097 | 42,7 | 56,35 | 30,4% | 24,6% | 16,4% | 28,5% |

- **Subgroup Error Slicing ([06_subgroup_metrics.csv](../reports/results/06_subgroup_metrics.csv), `06_subgroup_recall.png`):**
  - XGBoost bắt rất chuẩn các phân khúc nóng: `tenure 0–12m` (`Recall = 86,8%`, `PR-AUC = 0,786`), `SeniorCitizen = 1` (`Recall = 82,1%`, `PR-AUC = 0,754`), `Fiber optic` (`Recall = 81,2%`, `PR-AUC = 0,743`), `Month-to-month` (`Recall = 80,5%`).
  - **Điểm mù:** Tại ngưỡng `t = 0,35`, nhóm `Contract = One year` (36 ca churn, `Recall = 0%`) và `Contract = Two year` (9 ca churn, `Recall = 0%`) cùng `tenure 49m+` (`Recall = 24,4%`) bị bỏ sót do hồ sơ tĩnh giống khách trung thành — nhấn mạnh sự cần thiết của dữ liệu hành vi động (khiếu nại, lịch sử sự cố, mốc sắp đáo hạn hợp đồng) khi triển khai thực tế.

---

## 2. Diễn giải mô hình thắng cuộc (`XGBoost`) bằng SHAP (Gói J)

> **Lưu ý khoa học bắt buộc:** SHAP giải thích **mức đóng góp của từng đặc trưng vào dự đoán của mô hình**, **không** chứng minh quan hệ nhân quả trong thực tế.

### 2.1. Cơ chế Explainer, Kiểm chứng cộng tính & Giải mã chênh lệch SHAP vs Native Gain
- **Cơ chế Explainer:** Mô hình cây (`XGBoost`, `Random Forest`) dùng `shap.TreeExplainer` ở chế độ **`tree_path_dependent`** (dựa trên phân phối nhánh cây đã huấn luyện trên `train.csv`); `Logistic Regression` dùng `shap.LinearExplainer` với nền `X_train` (5.634 KH).
- **Kiểm chứng cộng tính SHAP (`check_shap_additivity` trên `X_test`):**
  - `XGBoost` (`log-odds`): sai số tối đa **`7,36 × 10⁻⁶`** (`passed = True`).
  - `Random Forest` (`probability`): sai số tối đa **`3,00 × 10⁻¹⁵`** (`passed = True`).
  - `Logistic Regression` (`log-odds`): sai số tối đa **`2,66 × 10⁻¹⁵`** (`passed = True`).
- **Đối chiếu SHAP vs Native Feature Importance của XGBoost ([07_shap_vs_model_importance.csv](../reports/results/07_shap_vs_model_importance.csv)):**
  - Tương quan hạng tổng thể rất cao (**Spearman $\rho = 0{,}9550$**, $p = 7{,}53 \times 10^{-25}$), tuy nhiên tỷ trọng phần trăm có chênh lệch đáng chú ý ở các biến liên tục: `Contract_Month-to-month` chiếm **34,0%** theo Native Gain (vs **17,0%** theo SHAP), trong khi `tenure` chỉ chiếm **3,3%** (#6 Native Gain vs **16,9%** #2 SHAP) và `MonthlyCharges` chỉ **1,1%** (#16 Native Gain vs **7,5%** #4 SHAP).
  - *Nguyên nhân kỹ thuật:* `feature_importances_` mặc định của XGBoost tính **average gain trên mỗi lần tách nhánh** — ưu ái biến nhị phân tách mạnh ở gốc cây (`Contract_Month-to-month`) và làm loãng biến liên tục được tách nhiều lần ở các nhánh sâu với gain nhỏ mỗi nút (`tenure`, `MonthlyCharges`). Do đó, **SHAP phản ánh trung thực hơn đóng góp biên thực tế trên từng khách hàng**.

### 2.2. Top 10 đặc trưng gốc đóng góp mạnh nhất & Quy luật phi tuyến từ Dependence Plots

| Hạng (XGB) | Đặc trưng gốc | Mean \|SHAP\| (XGB, log-odds) | Tỷ trọng XGB | Tỷ trọng RF (Hạng) | Tỷ trọng LR (Hạng) | Chiều tác động & ngưỡng phi tuyến chính |
|---:|---|---:|---:|---:|---:|---|
| **1** | **`Contract`** | 0,633 | **21,2%** | 21,9% (#1) | 12,7% (#3) | `Month-to-month` đẩy rủi ro rất mạnh; `Two year` kéo giảm mạnh |
| **2** | **`tenure`** | 0,525 | **17,6%** | 13,7% (#2) | 30,7% (#1) | **Phi tuyến mạnh (`07_shap_dependence_top1.png`):** rủi ro tăng vọt trong 6 tháng đầu (`+0,6 → +1,1`), cắt mốc 0 quanh **tháng 16–17**, đi ngang tháng 24–45 và giảm sâu sau tháng 65 |
| **3** | **`InternetService`** | 0,287 | **9,6%** | 12,4% (#3) | 6,1% (#4) | `Fiber optic` đẩy rủi ro churn tăng mạnh, đặc biệt khi đi kèm `Month-to-month` |
| **4** | **`MonthlyCharges`** | 0,234 | **7,9%** | 5,2% (#8) | 3,4% (#10) | **Ngưỡng sốc giá (`07_shap_dependence_top2.png`):** ổn định âm dưới **75 USD/tháng**, dao động quanh 0 ở vùng 75–93 USD và **vọt thẳng lên `+0,2 → +0,65` log-odds từ mốc ~95 USD/tháng** |
| **5** | **`OnlineSecurity`** | 0,208 | **7,0%** | 9,1% (#4) | 4,0% (#8) | Không đăng ký bảo mật (`No`) đẩy rủi ro tăng, tương tác cộng hưởng với khách mới (`tenure < 12m`) |
| **6** | **`TechSupport`** | 0,187 | **6,3%** | 8,2% (#5) | 4,9% (#5) | Không có hỗ trợ kỹ thuật (`No`) đi kèm nguy cơ rời bỏ cao hơn |
| **7** | **`PaymentMethod`** | 0,171 | **5,7%** | 5,7% (#7) | 4,5% (#6) | `Electronic check` gắn liền với rủi ro churn cao hơn thanh toán tự động |
| **8** | **`PaperlessBilling`** | 0,151 | **5,1%** | 2,9% (#9) | 4,4% (#7) | Không dùng hóa đơn điện tử giảm rủi ro; dùng hóa đơn điện tử đi kèm rủi ro cao hơn |
| **9** | **`TotalCharges`** | 0,132 | **4,4%** | 6,8% (#6) | 13,4% (#2) | **Phi tuyến (`07_shap_dependence_top3.png`):** tổng chi tiêu tích lũy thấp (`< 200 USD`) đẩy mạnh rủi ro (`+0,2 → +0,55`), giảm ổn định âm khi vượt mốc `3.300 USD` (không bị đảo dấu đa cộng tuyến như LR) |
| **10** | **`MultipleLines`** | 0,131 | **4,4%** | 2,6% (#10) | 3,6% (#9) | Ảnh hưởng mức vừa phải liên quan gói nhiều đường dây |

- **Sự đồng thuận cao giữa 3 họ mô hình:** Cả **XGBoost** lẫn **Random Forest** đồng thuận tuyệt đối **Top 3** (`Contract` → `tenure` → `InternetService`), và **7/8 đặc trưng dẫn đầu** đều nằm trong Top 10 của cả 3 họ mô hình ([07_shap_cross_model_comparison.csv](../reports/results/07_shap_cross_model_comparison.csv)).

### 2.3. Diễn giải cục bộ (Local SHAP Waterfall trên 3 khách hàng thực tế thuộc Holdout Test)
- **High-Risk True Positive (`test_idx = 533`, `p = 0,916`, churn thật):** `tenure = 1 tháng` (`+0,97`), `Month-to-month` (`+0,47`), `MonthlyCharges = 101,45 USD` (`+0,46`), `TotalCharges = 101,45 USD` (`+0,27`), `Fiber optic` (`+0,27`), không `OnlineSecurity` (`+0,18`), `Electronic check` (`+0,18`), không `TechSupport` (`+0,16`) → đẩy từ mức nền `-1,02` lên `+2,386` log-odds (`91,6%`).
- **False Positive (`test_idx = 1035`, `p = 0,831`, ở lại):** Hồ sơ gần như đồng nhất ca TP (`tenure = 1 tháng`, `Month-to-month`, `Fiber optic`, `81,05 USD`, `Electronic check`, không `TechSupport`) — là nhóm khách nguy cơ cao tiềm ẩn cần chăm sóc phòng ngừa.
- **False Negative (`test_idx = 173`, `p = 0,013`, churn thật):** `tenure = 70 tháng`, hợp đồng `Two year`, `DSL`, `65,30 USD`, thanh toán `Credit card (automatic)`, có đủ `TechSupport` và `OnlineSecurity` → mọi đặc trưng tĩnh đều đẩy âm (`-4,335` log-odds), minh họa rõ giới hạn của dữ liệu tĩnh.

---

## 3. Phân nhóm nguy cơ, Ma trận Rủi ro × Giá trị & Chiến lược giữ chân (Gói K)

### 3.1. Bảng chân dung 3 nhóm nguy cơ (`XGBoost`, Holdout Test `n = 1.409`, 374 ca churn)
Do xác suất của XGBoost đã được hiệu chỉnh rất tốt (`ECE = 0,0318`, `calibration_ratio = 0,994`), phân tầng theo ngưỡng tuyệt đối `Low (< 0,30)`, `Medium (0,30–0,60)`, `High (>= 0,60)` cho kết quả chuẩn xác cả về phân tách rủi ro lẫn tổn thất doanh thu kỳ vọng:

- **Kiểm định thống kê phân tách 3 tầng rủi ro (Chi-square test):** **$\chi^2 = 380{,}74$ (`df = 2`, $p = 2{,}11 \times 10^{-83}$)** — khẳng định tỷ lệ churn giữa 3 nhóm khác biệt cực kỳ có ý nghĩa thống kê (`10,1% → 44,8% → 71,0%`, nhóm `High` cao gấp **7,0 lần** nhóm `Low`).

| Nhóm rủi ro | Số KH | Tỷ trọng KH | Xác suất TB | Tỷ lệ churn thực tế | Tỷ trọng churn bắt được | Tổn thất kỳ vọng/tháng (USD) | Doanh thu mất thực tế (USD) | Tenure TB (tháng) | Cước tháng TB (USD) | % Month-to-month | % Fiber optic | % Electronic check | % Không TechSupport |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Low** (`< 0,30`) | 892 | 63,3% | 9,7% | **10,1%** | 24,1% | 5.546,26 | 6.121,40 | 42,4 | 56,89 | 31,1% | 25,2% | 16,5% | 28,3% |
| **Medium** (`0,30–0,60`) | 317 | 22,5% | 44,8% | **44,8%** | **38,0%** | 10.511,80 | 10.421,25 | 20,9 | 73,66 | 95,6% | 66,9% | 59,0% | 76,7% |
| **High** (`≥ 0,60`) | 200 | 14,2% | 71,9% | **71,0%** | **38,0%** | **11.299,58** | **11.259,05** | **6,4** | **78,15** | **100,0%** | **83,0%** | **77,0%** | **96,0%** |

*(Đối chiếu chế độ phân vị `quantile` 60%/20%/20% tại [07_segment_profile_quantile.csv](../reports/results/07_segment_profile_quantile.csv): `Low = 9,1%`, `Medium = 41,8%`, `High (Top 20% = 282 KH) = 63,5%`, bắt tới **47,9%** tổng số ca churn và `14.223,60 USD/tháng` doanh thu rủi ro.)*

### 3.2. Ma trận ưu tiên 2 chiều: Rủi ro × Giá trị khách hàng (Risk × Value)
Để phân bổ ngân sách giữ chân hiệu quả hơn nữa (tránh đổ ngân sách lớn vào khách cước thấp), ta kết hợp 3 tầng rủi ro với 2 tầng giá trị theo trung vị `MonthlyCharges` (**`69,75 USD/tháng`**) và xếp hạng theo **tổn thất kỳ vọng trên mỗi khách hàng** (`P(Churn) × MonthlyCharges`, chi tiết tại [07_risk_value_matrix.csv](../reports/results/07_risk_value_matrix.csv)):

| Hạng ưu tiên | Nhóm rủi ro | Tầng giá trị | Số KH | Tỷ trọng KH | Tỷ lệ churn thực tế | Cước TB (USD) | Tổn thất kỳ vọng/KH (USD) | Tổng tổn thất kỳ vọng/tháng (USD) | Tỷ trọng tổn thất kỳ vọng |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **High** | **High Value** | **159** | **11,3%** | **74,8%** | 86,41 | **62,83** | **9.989,29** | **36,5%** |
| **2** | **Medium** | **High Value** | **208** | **14,8%** | **45,7%** | **90,04** | **40,86** | **8.498,63** | **31,1%** |
| **3** | **High** | Standard Value | 41 | 2,9% | 56,1% | 46,14 | 31,96 | 1.310,29 | 4,8% |
| **4** | **Medium** | Standard Value | 109 | 7,7% | 43,1% | 42,40 | 18,47 | 2.013,18 | 7,4% |
| **5** | **Low** | High Value | 339 | 24,1% | 13,9% | 91,69 | 10,85 | 3.676,46 | 13,4% |
| **6** | **Low** | Standard Value | 553 | 39,2% | 7,8% | 35,55 | 3,38 | 1.869,80 | 6,8% |

- **Phát hiện kinh doanh nổi bật:** Nhóm **`Medium Risk × High Value`** (208 KH, cước TB `90,04 USD`) có tổn thất kỳ vọng **`40,86 USD/KH` — cao hơn cả `High Risk × Standard Value` (`31,96 USD/KH`)**. Chỉ riêng 2 ô đầu bảng (**`High × High Value` + `Medium × High Value` = 367 KH, 26,0% tệp khách**) đã nắm **67,6% tổng tổn thất doanh thu kỳ vọng toàn công ty (`18.487,92 / 27.357,64 USD/tháng`)**!

### 3.3. Chiến lược giữ chân khách hàng đề xuất theo tầng ưu tiên
Chi tiết đầy đủ được xuất tự động tại [reports/results/07_retention_strategy.md](../reports/results/07_retention_strategy.md):
1. **Nhóm High Risk — Ưu tiên P1 (trọng tâm số 1: 159 KH `High × High Value`, Can thiệp chủ động 1-1):**  
   - *Chân dung:* 100% hợp đồng tháng, `tenure` rất ngắn (TB 6,4 tháng, trung vị 3 tháng), cước cao (`78,15 USD`, riêng tầng High Value `86,41 USD`), 83% dùng Fiber optic, 96% chưa có `TechSupport` & `OnlineSecurity`, 77% thanh toán `Electronic check`.
   - *Hành động:* (a) Gọi CSKH chủ động kiểm tra chất lượng đường truyền Fiber và hỗ trợ onboarding trong 6 tháng đầu; (b) Ưu đãi chuyển đổi sang hợp đồng 12 tháng (giảm 15–20% trong 3 tháng đầu, đặc biệt cho nhóm cước vượt ngưỡng sốc giá `~95 USD/tháng`); (c) Tặng dùng thử 3 tháng gói `TechSupport + OnlineSecurity`; (d) Khuyến khích chuyển sang thanh toán tự động kèm voucher nhỏ. *(Triển khai thí điểm A/B testing trước khi mở rộng để đo hiệu quả nhân quả thực tế).*
2. **Nhóm Medium Risk — Ưu tiên P2 (trọng tâm: 208 KH `Medium × High Value`, Nuôi dưỡng & phòng ngừa):**  
   - *Chân dung:* 95,6% hợp đồng tháng, `tenure` TB 20,9 tháng, cước `73,66 USD` (tầng High Value `90,04 USD`), 76,7% chưa có `TechSupport`.
   - *Hành động:* Gửi gói combo bảo mật/sao lưu ưu đãi qua Email/SMS/In-app (kèm CSKH chủ động riêng cho 208 KH High Value), khảo sát nhanh CSAT/NPS để phát hiện sớm bất mãn trước khi dịch chuyển lên nhóm High.
3. **Nhóm Low Risk — Ưu tiên P3 (Duy trì & tối ưu ngân sách):**  
   - *Chân dung:* Khách hàng gắn bó lâu (TB 42,4 tháng), tỷ lệ rời bỏ chỉ 10,1%.
   - *Hành động:* **Không** chạy khuyến mãi giảm giá sâu gây lãng phí ngân sách; chăm sóc tự động chi phí thấp (tích điểm loyalty, tri ân mốc năm sử dụng, upsell nhẹ).

---

## 4. Tái lập kết quả

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
- [notebooks/06_model_evaluation.ipynb](../notebooks/06_model_evaluation.ipynb) — Đánh giá chính thức 4 mô hình trên Holdout Test (Gói I).
- [notebooks/07_model_interpretation.ipynb](../notebooks/07_model_interpretation.ipynb) — SHAP toàn cục/cục bộ, đối chiếu 3 họ mô hình, Ma trận Risk × Value & Chiến lược giữ chân (Gói J & K).
