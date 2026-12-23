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

### 1.2. Xác nhận tái lập 5-Fold CV & Độ ổn định ngưỡng (Nested OOF trên `train.csv`)

| Mô hình | CV PR-AUC (5-fold) | CV ROC-AUC (5-fold) | Nested OOF Threshold (`max_f1`) | Nested OOF F1 | Ngưỡng khóa `max_f1` | Ngưỡng khóa `min_recall=0,80` |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost (TV4)** | **0,6651 ± 0,0472** | **0,8487 ± 0,0190** | **0,348 ± 0,018** | 0,6361 | **0,35** | **0,26** |
| Random Forest (TV3) | 0,6605 ± 0,0461 | 0,8471 ± 0,0183 | 0,328 ± 0,044 | **0,6389** | 0,36 | 0,27 |
| Logistic Regression (TV2) | 0,6520 ± 0,0492 | 0,8449 ± 0,0192 | 0,314 ± 0,024 | 0,6253 | 0,30 | 0,26 |
| Decision Tree (TV2) | 0,6152 ± 0,0324 | 0,8301 ± 0,0179 | 0,316 ± 0,026 | 0,6183 | 0,33 | 0,24 |

- Toàn bộ kết quả 5-fold CV khớp chính xác đến 4 chữ số thập phân với báo cáo bàn giao của TV2, TV3 và TV4.
- **XGBoost** có độ ổn định ngưỡng `max_f1` qua 5 fold tốt nhất (`±0,018`, nhỏ hơn gấp đôi Random Forest `±0,044`).

### 1.3. Kết quả chính thức trên tập Holdout Test (`data/processed/test.csv`, n = 1.409, 374 ca churn)

Mọi ngưỡng dưới đây đều được **khóa hoàn toàn trên OOF tập train** rồi áp dụng **1 lần duy nhất** lên tập test (chi tiết đầy đủ tại [reports/results/06_test_metrics.csv](../reports/results/06_test_metrics.csv)):

| Mô hình | Thiết lập ngưỡng | Ngưỡng | PR-AUC (95% CI) | ROC-AUC | Brier | Log-Loss | Precision | Recall | F1 | F2 | FN | FP | Gắn cờ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** | `default_0.50` | 0,50 | **0,6727** *(0,632–0,713)* | **0,8494** | **0,1343** | **0,4101** | 0,6342 | 0,5053 | 0,5625 | 0,5268 | 185 | 109 | 21,1% |
| **XGBoost** | `oof_max_f1` | **0,35** | **0,6727** | **0,8494** | **0,1343** | **0,4101** | 0,5699 | **0,7086** | **0,6317** | 0,6757 | 109 | 200 | 33,0% |
| **XGBoost** | `oof_min_recall_0.80` | **0,26** | **0,6727** | **0,8494** | **0,1343** | **0,4101** | 0,5232 | **0,8155** | **0,6374** | **0,7335** | **69** | 278 | 41,4% |
| **Random Forest** | `default_0.50` | 0,50 | 0,6661 *(0,627–0,709)* | 0,8464 | 0,1353 | 0,4119 | 0,6500 | 0,4866 | 0,5566 | 0,5124 | 192 | 98 | 19,9% |
| **Random Forest** | `oof_max_f1` | 0,36 | 0,6661 | 0,8464 | 0,1353 | 0,4119 | 0,5763 | 0,6765 | 0,6224 | 0,6537 | 121 | 186 | 31,2% |
| **Random Forest** | `oof_min_recall_0.80` | 0,27 | 0,6661 | 0,8464 | 0,1353 | 0,4119 | 0,5286 | 0,7914 | 0,6338 | 0,7198 | 78 | 264 | 39,7% |
| **Logistic Regression** | `default_0.50` | 0,50 | 0,6604 *(0,615–0,706)* | 0,8430 | 0,1371 | 0,4182 | 0,6352 | 0,5214 | 0,5727 | 0,5408 | 179 | 112 | 21,8% |
| **Logistic Regression** | `oof_max_f1` | 0,30 | 0,6604 | 0,8430 | 0,1371 | 0,4182 | 0,5393 | 0,7701 | 0,6344 | 0,7094 | 86 | 246 | 37,9% |
| **Decision Tree** | `default_0.50` | 0,50 | 0,6215 *(0,584–0,665)* | 0,8334 | 0,1411 | 0,4707 | 0,6074 | 0,5294 | 0,5657 | 0,5434 | 176 | 128 | 23,1% |
| **Decision Tree** | `oof_max_f1` | 0,33 | 0,6215 | 0,8334 | 0,1411 | 0,4707 | 0,5286 | 0,7406 | 0,6169 | 0,6856 | 97 | 247 | 37,2% |

*(Lưu ý bàn giao cho TV3 Huy điền chỗ `[CẦN SỐ LIỆU: kết quả trên tập test]` trong `docs/rf_mo_ta.md`: Random Forest trên Holdout Test đạt `PR-AUC = 0,6661`, `ROC-AUC = 0,8464`; ở ngưỡng `0,50`: `P = 0,6500, R = 0,4866, F1 = 0,5566`; ở ngưỡng tối ưu OOF `t = 0,36`: `P = 0,5763, R = 0,6765, F1 = 0,6224`; ở `t = 0,27`: `P = 0,5286, R = 0,7914, F1 = 0,6338`.)*

### 1.4. Kiểm định thống kê cặp, Hiệu chỉnh xác suất & Gain/Lift trên Holdout Test
- **Thứ hạng trên Holdout Test khớp 100% với thứ hạng 5-fold CV** (`XGBoost > Random Forest > Logistic Regression > Decision Tree`), chứng minh không có hiện tượng quá khớp vào tập train.
- **Kiểm định cặp (`06_pairwise_stats.csv`, Paired Stratified Bootstrap 1.000 lượt + Exact McNemar):**
  - `XGBoost vs Decision Tree`: vượt trội áp đảo và có ý nghĩa thống kê trên mọi tiêu chí ($\Delta\text{PR-AUC} = +0{,}0511$, $p < 0{,}001$; $\Delta\text{ROC-AUC} = +0{,}0159$, $p = 0{,}002$; $\Delta\text{Brier} = -0{,}0068$, $p < 0{,}001$; McNemar $p = 0{,}0035$).
  - `XGBoost vs Logistic Regression`: cải thiện có ý nghĩa thống kê về **ROC-AUC** ($+0{,}0063$, $p = 0{,}038$), **Brier Score** ($-0{,}0028$, $p = 0{,}048$) và **McNemar** ($p = 0{,}0206$); $\Delta\text{PR-AUC} = +0{,}0123$ ($p = 0{,}28$).
  - `XGBoost vs Random Forest`: hai mô hình ensemble cây đều rất mạnh và khá sát nhau trên 1.409 mẫu test ($\Delta\text{PR-AUC} = +0{,}0066$, $p = 0{,}31$). Nhóm chốt **XGBoost** làm mô hình chính thức vì dẫn đầu nhất quán trên **tất cả các thước đo** (CV PR-AUC, Test PR-AUC, Test ROC-AUC, Brier, Log-Loss, và độ ổn định ngưỡng Nested OOF `±0,018`).
- **Tác động của tối ưu ngưỡng trên XGBoost:**
  - Hạ ngưỡng từ mặc định `0,50` xuống `t = 0,35` (`oof_max_f1`) giúp **Recall tăng từ 50,5% → 70,9%** (+20,3 điểm %, giảm `FN` từ `185 → 109`), **F1 tăng mạnh từ `0,563` → `0,632`** trong khi chỉ gắn cờ 33,0% tập khách hàng.
  - Nếu doanh nghiệp ưu tiên không bỏ sót khách rời bỏ, chọn `t = 0,26` (`oof_min_recall_0.80`) giúp đạt **Recall = 81,6%**, **F1 = 0,637** (cao nhất toàn bảng), **F2 = 0,734**, giảm `FN` xuống chỉ còn **69/374 ca**!
- **Kiểm định Hiệu chỉnh Xác suất (`06_calibration_summary.csv`, `06_calibration_curve.png`):**
  - Cả 4 mô hình cuối dùng chiến lược `none` đều hiệu chỉnh rất tốt (`XGBoost: Brier = 0,1343, ECE = 0,0318, calibration_ratio = 0,994`).
  - Đối chiếu thực nghiệm với biến thể **`xgb_class_weight (raw)`** của TV4 cho thấy `class_weight` đẩy xác suất trung bình tăng vọt lên **0,407** (so với 0,265 thực tế, `ECE = 0,142`, `Brier = 0,161`); sau khi áp **`calibrate_pipeline(..., method="sigmoid")`** trên tập train, xác suất khôi phục chuẩn xác về `0,265` (`ECE = 0,038`, `Brier = 0,135`).
- **Decile Gain & Lift của XGBoost trên Holdout Test (`06_lift_table.csv`, `06_gain_lift_curves.png`):**
  - **Top 10% KH rủi ro nhất (Decile 1):** tỷ lệ churn thực tế **77,3%** (**Lift = 2,91x**), bắt được **29,1%** tổng số ca churn.
  - **Top 20% KH:** bắt được **47,9%** tổng số ca churn (**Lift = 2,39x**).
  - **Top 30% KH:** bắt được **68,4%** tổng số ca churn (**Lift = 2,28x**).

### 1.5. Phân tích lỗi (Error Analysis) & Subgroup Error Slicing (`XGBoost`, `t = 0,35`, Holdout Test)

| Nhóm lỗi | Số KH | Tỷ trọng | Xác suất TB | Tenure TB (tháng) | Cước tháng TB ($) | % Month-to-month | % Fiber optic | % Electronic check | % Không TechSupport |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **TP** (Bắt đúng churn) | 265 | 18,8% | 0,616 | 11,6 | 77,25 | 100,0% | 79,6% | 68,3% | 86,4% |
| **FN** (Bỏ sót churn) | 109 | 7,7% | 0,201 | **33,8** | 67,25 | **58,7%** | 45,0% | 32,1% | 49,5% |
| **FP** (Cảnh báo nhầm) | 200 | 14,2% | 0,529 | 16,4 | 74,33 | **98,5%** | 69,0% | 67,5% | 83,0% |
| **TN** (Đoán đúng ở lại) | 835 | 59,3% | 0,097 | 42,7 | 56,35 | 30,4% | 24,6% | 16,4% | 28,5% |

- **Subgroup Error Slicing (`06_subgroup_metrics.csv`, `06_subgroup_recall.png`):**
  - XGBoost bắt rất chuẩn các phân khúc nóng: `tenure 0–12m` (`Recall = 86,8%`, `PR-AUC = 0,786`), `SeniorCitizen = 1` (`Recall = 82,1%`, `PR-AUC = 0,754`), `Fiber optic` (`Recall = 81,2%`, `PR-AUC = 0,743`), `Month-to-month` (`Recall = 80,5%`).
  - **Điểm mù:** Tại ngưỡng `t = 0,35`, nhóm `Contract = One year` (36 ca churn, `Recall = 0%`) và `Contract = Two year` (9 ca churn, `Recall = 0%`) cùng `tenure 49m+` (`Recall = 24,4%`) bị bỏ sót do hồ sơ tĩnh giống khách trung thành — nhấn mạnh sự cần thiết của dữ liệu động (khiếu nại, lịch sử sự cố, mốc sắp đáo hạn hợp đồng) khi triển khai thực tế.

---

## 2. Diễn giải mô hình thắng cuộc (`XGBoost`) bằng SHAP (Gói J)

> **Lưu ý khoa học bắt buộc:** SHAP giải thích **mức đóng góp của từng đặc trưng vào dự đoán của mô hình**, **không** chứng minh quan hệ nhân quả trong thực tế.

### 2.1. Kiểm chứng toán học & Tương đồng liên mô hình
- **Kiểm chứng cộng tính SHAP (`check_shap_additivity` trên `X_test`):**
  - `XGBoost` (`TreeExplainer`, đơn vị `log-odds`): sai số tối đa **`7,36 × 10⁻⁶`** (`passed = True`).
  - `Random Forest` (`TreeExplainer`, đơn vị `probability`): sai số tối đa **`3,00 × 10⁻¹⁵`** (`passed = True`).
  - `Logistic Regression` (`LinearExplainer`, đơn vị `log-odds`): sai số tối đa **`2,66 × 10⁻¹⁵`** (`passed = True`).
- **Đối chiếu SHAP với Native Feature Importance của XGBoost:** Tương quan hạng Spearman đạt **$\rho = 0,9550$** ($p = 7,53 \times 10^{-25}$).

### 2.2. Top 10 đặc trưng gốc đóng góp mạnh nhất (gom nhóm cộng tính SHAP & đối chiếu 3 họ mô hình)

| Hạng (XGB) | Đặc trưng gốc | Mean \|SHAP\| (XGB, log-odds) | Tỷ trọng XGB | Tỷ trọng RF (Hạng) | Tỷ trọng LR (Hạng) | Chiều tác động chính (từ Beeswarm & Dependence) |
|---:|---|---:|---:|---:|---:|---|
| **1** | **`Contract`** | 0,633 | **21,2%** | 21,9% (#1) | 12,7% (#3) | `Month-to-month` tăng rủi ro rất mạnh; `Two year` kéo giảm mạnh |
| **2** | **`tenure`** | 0,525 | **17,6%** | 13,7% (#2) | 30,7% (#1) | Quan hệ **phi tuyến rõ rệt**: rủi ro cao vọt trong 6 tháng đầu (`+0,6 → +1,1`), rơi xuống 0 quanh tháng 16–17, đi ngang từ tháng 24–45 và giảm sâu sau tháng 65 |
| **3** | **`InternetService`** | 0,287 | **9,6%** | 12,4% (#3) | 6,1% (#4) | `Fiber optic` đẩy rủi ro churn tăng mạnh, đặc biệt khi đi kèm `Month-to-month` |
| **4** | **`MonthlyCharges`** | 0,234 | **7,9%** | 5,2% (#8) | 3,4% (#10) | Cước tháng cao đẩy tăng nguy cơ rời bỏ |
| **5** | **`OnlineSecurity`** | 0,208 | **7,0%** | 9,1% (#4) | 4,0% (#8) | Không đăng ký bảo mật (`No`) tăng rủi ro (tương tác tăng thêm với khách mới `tenure < 12m`) |
| **6** | **`TechSupport`** | 0,187 | **6,3%** | 8,2% (#5) | 4,9% (#5) | Không có hỗ trợ kỹ thuật (`No`) đẩy rủi ro churn tăng lên |
| **7** | **`PaymentMethod`** | 0,171 | **5,7%** | 5,7% (#7) | 4,5% (#6) | `Electronic check` gắn liền với rủi ro churn cao hơn thanh toán tự động |
| **8** | **`PaperlessBilling`** | 0,151 | **5,1%** | 2,9% (#9) | 4,4% (#7) | Không dùng hóa đơn điện tử giảm rủi ro; dùng hóa đơn điện tử đi kèm rủi ro cao hơn |
| **9** | **`TotalCharges`** | 0,132 | **4,4%** | 6,8% (#6) | 13,4% (#2) | Không còn bị đảo dấu đa cộng tuyến như Logistic Regression (tổng chi trả thấp = mới dùng → rủi ro cao) |
| **10** | **`MultipleLines`** | 0,131 | **4,4%** | 2,6% (#10) | 3,6% (#9) | Ảnh hưởng mức vừa phải liên quan gói nhiều đường dây |

- **Sự đồng thuận rất cao:** Cả **XGBoost** lẫn **Random Forest** đồng thuận tuyệt đối **Top 3** (`Contract` → `tenure` → `InternetService`), và **7/8 yếu tố dẫn đầu** đều xuất hiện nhất quán ở cả 3 họ mô hình.

### 2.3. Diễn giải cục bộ (Local SHAP Waterfall trên 3 khách hàng thực tế thuộc Holdout Test)
- **High-Risk True Positive (`test_idx = 533`, `p = 0,916`, churn thật):** `tenure = 1 tháng` (`+0,97`), `Month-to-month` (`+0,47`), `MonthlyCharges = $101,45` (`+0,46`), `TotalCharges = $101,45` (`+0,27`), `Fiber optic` (`+0,27`), không `OnlineSecurity` (`+0,18`), `Electronic check` (`+0,18`), không `TechSupport` (`+0,16`) → đẩy từ mức nền `-1,02` lên `+2,386` log-odds (`91,6%`).
- **False Positive (`test_idx = 1035`, `p = 0,831`, ở lại):** Hồ sơ giống hệt ca TP (`tenure = 1 tháng`, `Month-to-month`, `Fiber optic`, `$81,05`, `Electronic check`, không `TechSupport`) — là nhóm khách nguy cơ cao tiềm ẩn cần chăm sóc phòng ngừa.
- **False Negative (`test_idx = 173`, `p = 0,013`, churn thật):** `tenure = 70 tháng`, hợp đồng `Two year`, `DSL`, `$65,30`, thanh toán `Credit card (automatic)`, có đủ `TechSupport` và `OnlineSecurity` → mọi đặc trưng tĩnh đều đẩy âm (`-4,335` log-odds), minh họa rõ giới hạn của dữ liệu tĩnh.

---

## 3. Phân nhóm nguy cơ & Đề xuất chiến lược giữ chân (Gói K — Holdout Test)

### 3.1. Bảng chân dung 3 nhóm nguy cơ (`XGBoost`, Holdout Test `n = 1.409`, 374 ca churn)
Do xác suất của XGBoost đã được hiệu chỉnh rất tốt (`ECE = 0,0318`, `calibration_ratio = 0,994`), phân tầng theo ngưỡng tuyệt đối `Low (< 0,30)`, `Medium (0,30–0,60)`, `High (>= 0,60)` cho kết quả chuẩn xác cả về phân tách rủi ro lẫn khớp xác suất dự đoán:

| Nhóm rủi ro | Số KH | Tỷ trọng KH | Xác suất TB dự đoán | Tỷ lệ churn thực tế | Tỷ trọng churn bắt được | Doanh thu tháng mất vì churn ($) | Tenure TB (tháng) | Cước tháng TB ($) | % Month-to-month | % Fiber optic | % Electronic check | % Không TechSupport |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Low** (`< 0,30`) | 892 | 63,3% | 9,7% | **10,1%** | 24,1% | 6.121,40 | 42,4 | 56,89 | 31,1% | 25,2% | 16,5% | 28,3% |
| **Medium** (`0,30–0,60`) | 317 | 22,5% | 44,8% | **44,8%** | **38,0%** | 10.421,25 | 20,9 | 73,66 | 95,6% | 66,9% | 59,0% | 76,7% |
| **High** (`≥ 0,60`) | 200 | 14,2% | 71,9% | **71,0%** | **38,0%** | **11.259,05** | **6,4** | **78,15** | **100,0%** | **83,0%** | **77,0%** | **96,0%** |

*(Đối chiếu chế độ phân vị `quantile` 60%/20%/20% tại [07_segment_profile_quantile.csv](../reports/results/07_segment_profile_quantile.csv): `Low = 9,1%`, `Medium = 41,8%`, `High (Top 20% = 282 KH) = 63,5%`, bắt tới **47,9%** tổng số ca churn và **\$14.223,60/tháng** doanh thu rủi ro.)*

- **Tỷ lệ churn thực tế tăng đơn điệu mạnh (`10,1% → 44,8% → 71,0%`)** — nhóm `High` có nguy cơ rời bỏ cao gấp **7,0 lần** nhóm `Low`!
- **Hiệu quả tập trung nguồn lực:** Nhóm **High** chỉ chiếm **14,2%** khách hàng nhưng nắm **38,0%** tổng số ca churn và **40,5%** tổng doanh thu tháng bị mất do churn (\$11.259 / \$27.802). Gộp **High + Medium** (36,7% tệp khách) bao phủ **75,9%** tổng số ca churn và **78,0%** doanh thu tháng rủi ro.

### 3.2. Chiến lược giữ chân khách hàng đề xuất theo tầng ưu tiên
Chi tiết đầy đủ được xuất tự động tại [reports/results/07_retention_strategy.md](../reports/results/07_retention_strategy.md):
1. **Nhóm High Risk — Ưu tiên P1 (Can thiệp chủ động 1-1):**  
   - *Chân dung:* 100% hợp đồng tháng, `tenure` rất ngắn (TB 6,4 tháng, trung vị 3 tháng), cước cao (\$78,15), 83% dùng Fiber optic, 96% chưa có `TechSupport` & `OnlineSecurity`, 77% thanh toán `Electronic check`.
   - *Hành động:* (a) Gọi CSKH chủ động kiểm tra chất lượng đường truyền Fiber và hỗ trợ onboarding trong 6 tháng đầu; (b) Ưu đãi chuyển đổi sang hợp đồng 12 tháng (giảm 15–20% trong 3 tháng đầu); (c) Tặng dùng thử 3 tháng gói `TechSupport + OnlineSecurity` để tăng mức độ gắn kết; (d) Khuyến khích chuyển sang thanh toán tự động kèm voucher nhỏ. *(Triển khai thí điểm A/B testing trước khi mở rộng để đo hiệu quả nhân quả thực tế).*
2. **Nhóm Medium Risk — Ưu tiên P2 (Nuôi dưỡng & phòng ngừa):**  
   - *Chân dung:* 95,6% hợp đồng tháng, `tenure` TB 20,9 tháng, cước \$73,66, 76,7% chưa có `TechSupport`.
   - *Hành động:* Gửi gói combo bảo mật/sao lưu ưu đãi qua Email/SMS/In-app, khảo sát nhanh CSAT/NPS để phát hiện sớm bất mãn trước khi dịch chuyển lên nhóm High.
3. **Nhóm Low Risk — Ưu tiên P3 (Duy trì & tối ưu ngân sách):**  
   - *Chân dung:* Khách hàng gắn bó lâu (TB 42,4 tháng), tỷ lệ rời bỏ chỉ 10,1%.
   - *Hành động:* **Không** chạy khuyến mãi giảm giá sâu gây lãng phí ngân sách; chăm sóc tự động chi phí thấp (tích điểm loyalty, tri ân mốc năm sử dụng, upsell nhẹ).

---

## 4. Tái lập kết quả

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
- [notebooks/06_model_evaluation.ipynb](../notebooks/06_model_evaluation.ipynb) — Đánh giá chính thức 4 mô hình trên Holdout Test.
- [notebooks/07_model_interpretation.ipynb](../notebooks/07_model_interpretation.ipynb) — SHAP toàn cục/cục bộ, đối chiếu 3 họ mô hình & Phân nhóm nguy cơ Gói K.
