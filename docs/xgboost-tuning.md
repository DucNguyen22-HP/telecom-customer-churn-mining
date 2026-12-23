# Mô hình XGBoost và Tinh chỉnh Siêu tham số (Gói G)

## Thiết kế thực nghiệm

Mô hình XGBoost được huấn luyện và tinh chỉnh trên tập train cố định từ Gói C (`data/processed/train.csv`: **5.634 khách hàng**, **1.495 ca churn — 26,54%**, 19 đặc trưng). Tập `data/processed/test.csv` được giữ nguyên hoàn toàn cho bước đánh giá cuối ở Gói I.

Để đối chiếu công bằng với Gói E ([Logistic Regression & Decision Tree](logistic-regression-decision-tree.md)) và Gói H ([Xử lý mất cân bằng](imbalance-handling.md)), [module `src/xgboost_model.py`](../src/xgboost_model.py) sử dụng đúng **5 fold phân tầng** (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), giữ nguyên bộ tiền xử lý `build_preprocessor(scale_numeric=False)` từ `src/preprocess.py` và đánh giá 5 độ đo chuẩn (`average_precision`, `roc_auc`, `precision`, `recall`, `f1`), trong đó **Average Precision (PR-AUC)** là chỉ số chính để chọn cấu hình.

### Cơ chế chống Data Leakage khi tinh chỉnh
- Toàn bộ bước điền giá trị thiếu (`SimpleImputer`) và mã hóa danh mục (`OneHotEncoder`) nằm trong `sklearn.pipeline.Pipeline`, chỉ fit trên tập train của từng fold.
- Với chiến lược `class_weight`, bộ ước lượng `FoldWeightedXGBClassifier` tự tính `scale_pos_weight = số mẫu 0 / số mẫu 1` riêng từ nhãn `y` của từng fold huấn luyện trong `RandomizedSearchCV`, tuyệt đối không dùng tỷ lệ lớp toàn cục.
- Khi lưu mô hình bàn giao (`models/xgboost_best.joblib`), hàm `fit_best_xgboost_pipeline` dựng lại `Pipeline` chuẩn chứa trực tiếp `xgboost.XGBClassifier` đã fit trên toàn bộ `train.csv` để Gói I và Gói J (`shap.TreeExplainer`) nạp và giải thích trực tiếp.

### Không gian tìm kiếm siêu tham số (`RandomizedSearchCV`, `n_iter=40` / chiến lược)

| Siêu tham số | Miền tìm kiếm | Giá trị tối ưu |
|---|---|---:|
| `n_estimators` | `[100, 200, 300, 400, 500]` | **500** |
| `max_depth` | `[2, 3, 4, 5, 6]` | **2** |
| `learning_rate` | `[0.01, 0.02, 0.03, 0.05, 0.08, 0.1]` | **0,02** |
| `min_child_weight` | `[1, 3, 5, 10, 15]` | **15** |
| `subsample` | `[0.6, 0.7, 0.8, 0.9, 1.0]` | **0,6** |
| `colsample_bytree` | `[0.5, 0.6, 0.7, 0.8, 1.0]` | **1,0** |
| `gamma` | `[0.0, 0.1, 0.3, 0.5, 1.0]` | **0,0** |
| `reg_alpha` | `[0.0, 0.05, 0.1, 0.5, 1.0, 2.0]` | **0,0** |
| `reg_lambda` | `[0.5, 1.0, 2.0, 5.0, 10.0]` | **1,0** |

## Kết quả kiểm định chéo 5-fold trên tập train

Các giá trị là **trung bình ± độ lệch chuẩn mẫu (`ddof=1`)** qua đúng 5 fold phân tầng chung của nhóm.

| Mô hình / Cấu hình | Chiến lược | AP (PR-AUC) | ROC-AUC | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression (baseline Gói E) | `none` | 0,652 ± 0,049 | 0,845 ± 0,019 | 0,663 ± 0,037 | 0,557 ± 0,031 | 0,605 ± 0,030 |
| Decision Tree (baseline Gói E) | `none` | 0,615 ± 0,032 | 0,830 ± 0,018 | 0,619 ± 0,036 | 0,540 ± 0,097 | 0,573 ± 0,065 |
| XGBoost mặc định (`default_none`) | `none` | 0,593 ± 0,040 | 0,811 ± 0,021 | 0,598 ± 0,023 | 0,526 ± 0,038 | 0,559 ± 0,028 |
| XGBoost mặc định (`default_class_weight`) | `class_weight` | 0,596 ± 0,038 | 0,811 ± 0,017 | 0,558 ± 0,027 | 0,606 ± 0,039 | 0,580 ± 0,028 |
| **XGBoost tinh chỉnh (`tuned_none`)** | `none` | **0,665 ± 0,047** | 0,849 ± 0,019 | **0,672 ± 0,052** | 0,535 ± 0,029 | 0,595 ± 0,036 |
| **XGBoost tinh chỉnh (`tuned_class_weight`)** | `class_weight` | 0,665 ± 0,046 | **0,849 ± 0,018** | 0,522 ± 0,019 | **0,811 ± 0,013** | **0,635 ± 0,016** |

Biểu đồ đối chiếu trực quan được lưu tại [05_xgboost_tuning_comparison.png](../reports/figures/05_xgboost_tuning_comparison.png).

## Nhận xét chính & lưu ý phương pháp luận

- **Giảm quá khớp là chìa khóa cải thiện XGBoost:** Cấu hình mặc định (`max_depth=6`, `learning_rate=0.3`) quá phức tạp so với tập train 5.634 dòng nên bị quá khớp và chỉ đạt `AP = 0,593–0,596`. Sau tinh chỉnh, cây nông (`max_depth=2`), tốc độ học nhỏ (`learning_rate=0.02`, `n_estimators=500`), tăng `min_child_weight=15` và lấy mẫu dòng `subsample=0.6` giúp tăng **AP thêm +0,072** (lên `0,665`) và **ROC-AUC thêm +0,037** (lên `0,849`), vượt qua cả Logistic Regression baseline của Gói E (`AP = 0,652`).
- **Sự tương đồng giữa `tuned_none` và `tuned_class_weight`:** Cả hai chiến lược đều hội tụ về cùng một tổ hợp siêu tham số tối ưu và đạt khả năng xếp hạng gần như ngang nhau (`AP = 0,6651` vs `0,6650`; `ROC-AUC = 0,8487` vs `0,8490`). Ở ngưỡng dự đoán mặc định `0,5`, `tuned_class_weight` đạt **F1 = 0,635 ± 0,016** và **Recall = 0,811 ± 0,013** (cao nhất trong toàn bộ thí nghiệm). Trong khi đó, `tuned_none` đạt AP nhỉnh nhất và giữ nguyên xác suất đầu ra không bị kéo lệch tỷ lệ lớp, rất thuận lợi để Gói I tối ưu ngưỡng quyết định trực tiếp trên xác suất nên được lưu vào `models/xgboost_best.joblib`.
- **Lưu ý tính trung thực thực nghiệm:** Điểm CV của hai cấu hình `tuned_*` được chọn trên cùng 5 fold của `train.csv` nên có thể mang độ lạc quan nhỏ do bước chọn siêu tham số. Hiệu năng tổng quát cuối cùng của mô hình sẽ được kiểm chứng độc lập một lần duy nhất trên `data/processed/test.csv` ở Gói I.

## Tái lập kết quả và bàn giao

```powershell
.\.venv\Scripts\python.exe -m src.xgboost_model --input data/processed/train.csv --results-dir reports/results --model-output models/xgboost_best.joblib --n-iter 40
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/05_xgboost_tuning.ipynb
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

- Notebook thực nghiệm đã chạy sạch: [05_xgboost_tuning.ipynb](../notebooks/05_xgboost_tuning.ipynb)
- Bảng toàn bộ 80 ứng viên tìm kiếm: [xgboost_tuning_results.csv](../reports/results/xgboost_tuning_results.csv)
- Bảng 20 dòng điểm từng fold: [xgboost_cv_folds.csv](../reports/results/xgboost_cv_folds.csv)
- Siêu tham số tối ưu: [xgboost_best_params.json](../reports/results/xgboost_best_params.json)
- Mô hình đã fit (tạo cục bộ, tương thích `shap.TreeExplainer`): `models/xgboost_best.joblib`
