# Xử lý mất cân bằng dữ liệu trong Pipeline (Gói H)

## Thiết kế thực nghiệm

Dữ liệu huấn luyện IBM Telco (`data/processed/train.csv`) gồm **5.634 khách hàng**, trong đó có **1.495 ca rời bỏ dịch vụ (`Churn = 1`, 26,54%)** và **4.139 ca ở lại (`Churn = 0`, 73,46%)**. Tập test (`data/processed/test.csv`) được giữ nguyên hoàn toàn cho bước đánh giá cuối cùng.

Để so sánh công bằng với baseline của Gói E, [module `src/imbalance.py`](../src/imbalance.py) đánh giá 4 mô hình (`logistic_regression`, `decision_tree`, `random_forest`, `xgboost`) trên cùng **5 fold phân tầng** (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) với **3 cấu hình**:

1. **`none` (Không xử lý):** Giữ nguyên phân bố lớp gốc trong từng fold.
2. **`class_weight` (Trọng số lớp):** Gán `class_weight="balanced"` cho Logistic Regression, Decision Tree, Random Forest; với XGBoost tính `scale_pos_weight = số mẫu 0 / số mẫu 1` riêng trên phần train của từng fold.
3. **`smote` (Oversampling trong Pipeline):** Đặt `SMOTE(random_state=42)` bên trong `imblearn.pipeline.Pipeline` ngay sau bước tiền xử lý (`build_preprocessor`) để chỉ sinh thêm mẫu `Churn = 1` trên phần train của từng fold, tuyệt đối không đụng vào tập validation.

## Bảng kết quả so sánh 3 cấu hình trên tập train (5-fold CV)

Các giá trị được trình bày theo dạng **trung bình ± độ lệch chuẩn mẫu (`ddof=1`)** qua 5 fold.

| Mô hình | Chiến lược | AP (PR-AUC) | ROC-AUC | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | `none` | 0,652 ± 0,049 | 0,845 ± 0,019 | 0,663 ± 0,037 | 0,557 ± 0,031 | 0,605 ± 0,030 |
| Logistic Regression | `class_weight` | 0,650 ± 0,048 | 0,845 ± 0,019 | 0,517 ± 0,018 | 0,804 ± 0,014 | **0,629 ± 0,015** |
| Logistic Regression | `smote` | 0,649 ± 0,049 | 0,844 ± 0,019 | 0,520 ± 0,017 | 0,787 ± 0,011 | 0,626 ± 0,013 |
| Decision Tree | `none` | 0,615 ± 0,032 | 0,830 ± 0,018 | 0,619 ± 0,036 | 0,540 ± 0,097 | 0,573 ± 0,065 |
| Decision Tree | `class_weight` | 0,611 ± 0,033 | 0,830 ± 0,017 | 0,512 ± 0,023 | 0,802 ± 0,041 | **0,624 ± 0,023** |
| Decision Tree | `smote` | 0,550 ± 0,031 | 0,812 ± 0,017 | 0,593 ± 0,036 | 0,557 ± 0,041 | 0,574 ± 0,034 |
| Random Forest | `none` | 0,610 ± 0,048 | 0,818 ± 0,018 | 0,623 ± 0,041 | 0,472 ± 0,049 | 0,536 ± 0,045 |
| Random Forest | `class_weight` | 0,606 ± 0,052 | 0,820 ± 0,021 | 0,562 ± 0,030 | 0,636 ± 0,035 | **0,597 ± 0,030** |
| Random Forest | `smote` | 0,594 ± 0,052 | 0,817 ± 0,019 | 0,613 ± 0,045 | 0,492 ± 0,039 | 0,546 ± 0,041 |
| XGBoost | `none` | 0,593 ± 0,040 | 0,811 ± 0,021 | 0,598 ± 0,023 | 0,526 ± 0,038 | 0,559 ± 0,028 |
| XGBoost | `class_weight` | **0,596 ± 0,038** | 0,811 ± 0,017 | 0,558 ± 0,027 | 0,606 ± 0,039 | **0,580 ± 0,028** |
| XGBoost | `smote` | 0,594 ± 0,050 | 0,808 ± 0,022 | 0,578 ± 0,031 | 0,523 ± 0,055 | 0,548 ± 0,040 |

## Nhận xét chính

- **`class_weight` đạt F1 và Recall cao nhất ở cả 4 mô hình:** Với ngưỡng dự đoán mặc định `0,5`, việc dùng trọng số lớp giúp cải thiện mạnh khả năng phát hiện khách hàng rời bỏ (Recall tăng từ ~47–56% lên ~61–80%), kéo theo F1 tăng rõ rệt từ **+0,021** (XGBoost) đến **+0,061** (Random Forest), đổi lại Precision giảm nhẹ do đánh đổi giữa bắt sót và báo nhầm.
- **`SMOTE` phát huy tốt trên mô hình tuyến tính hơn mô hình cây:** Trên Logistic Regression, `smote` đạt `F1 = 0,626` (gần sát `class_weight = 0,629`), nhưng trên các mô hình cây (`Decision Tree`, `Random Forest`, `XGBoost`), `smote` sau bước one-hot cho hiệu quả thấp hơn `class_weight` và kém ổn định hơn.
- **Định hướng cho Gói G (XGBoost):** XGBoost mặc định (`n_estimators=200`, chưa tinh chỉnh siêu tham số) mới đạt `AP = 0,596` khi dùng `scale_pos_weight`. Ở Gói G, cần tinh chỉnh sâu hơn các tham số như `max_depth`, `learning_rate`, `subsample`, `colsample_bytree` và `n_estimators` (kết hợp `scale_pos_weight` và `none`) để nâng cao cả `AP` lẫn `F1`.

## Tái lập kết quả

```powershell
.\.venv\Scripts\python.exe -m src.imbalance --input data/processed/train.csv --output-dir reports/results
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

- Kết quả chi tiết từng fold: [imbalance_cv_folds.csv](../reports/results/imbalance_cv_folds.csv) (60 dòng).
- Bảng tổng hợp: [imbalance_comparison.csv](../reports/results/imbalance_comparison.csv) (12 dòng).
