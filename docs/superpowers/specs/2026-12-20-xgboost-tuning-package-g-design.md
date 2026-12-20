# Thiết kế Gói G: Mô hình XGBoost và tinh chỉnh siêu tham số

**Ngày:** 2026-12-20  
**Phụ trách:** TV4 (`dattran`)  
**Tham chiếu:** `Kế hoạch phân công và lịch thực hiện.pdf` (Gói G), `docs/team_agreement.md`, `docs/data-understanding-and-preprocessing.md` (Gói C), `docs/imbalance-handling.md` (Gói H).

## 1. Mục tiêu và lý do

Xây dựng, tinh chỉnh siêu tham số và đánh giá kiểm định chéo (cross-validation) mô hình **XGBoost** cho bài toán dự đoán khách hàng rời bỏ dịch vụ (IBM Telco Customer Churn) trên tập train cố định từ Gói C (`data/processed/train.csv`).

Ở Gói H, XGBoost với tham số mặc định (`n_estimators=200`) mới đạt `AP = 0,593` (`none`) và `0,596` (`class_weight`), thấp hơn Logistic Regression baseline (`AP = 0,652`). Gói G cần tinh chỉnh có hệ thống các siêu tham số điều chuẩn (regularization), tốc độ học, độ sâu cây và lấy mẫu con nhằm cải thiện khả năng xếp hạng rủi ro churn (`average_precision`) và cân bằng `F1` trên cùng 5 fold phân tầng của nhóm, đồng thời bàn giao mô hình đã fit tốt nhất cho TV5 (Gói I, J).

## 2. Phạm vi

### Mục tiêu đạt được (Goals)
- Tái sử dụng hoàn toàn dữ liệu `data/processed/train.csv` (5.634 dòng, 19 đặc trưng + `Churn`) và `build_preprocessor(scale_numeric=False)` từ `src/preprocess.py`.
- Đánh giá trên cùng **5 fold phân tầng** (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) và 5 độ đo chuẩn (`average_precision`, `roc_auc`, `precision`, `recall`, `f1`), lấy **Average Precision (PR-AUC)** làm chỉ số chính chọn cấu hình.
- Tinh chỉnh siêu tham số XGBoost bằng `RandomizedSearchCV` (`n_iter=40`, `random_state=42`) trên 2 chiến lược xử lý mất cân bằng hiệu quả nhất với XGBoost ở Gói H: `none` (`scale_pos_weight=1.0`) và `class_weight` (`scale_pos_weight = neg_fold / pos_fold` tính riêng trên từng fold huấn luyện).
- So sánh trực tiếp trước/sau tinh chỉnh (XGBoost mặc định vs XGBoost đã tinh chỉnh cho cả 2 chiến lược) và đối chiếu với baseline Gói E.
- Xuất đầy đủ sản phẩm bàn giao: module `src/xgboost_model.py`, unit test `tests/test_xgboost_model.py`, notebook chạy sạch `notebooks/05_xgboost_tuning.ipynb`, kết quả CSV/JSON trong `reports/results/`, mô hình tốt nhất lưu ở `models/xgboost_best.joblib` (standard `Pipeline` chứa `XGBClassifier` tương thích trực tiếp với `shap.TreeExplainer`), và báo cáo bàn giao `docs/xgboost-tuning.md`.

### Ngoài phạm vi (Non-goals)
- Không chạm vào hoặc đánh giá trên `data/processed/test.csv` (dành riêng cho Gói I của TV5).
- Không tối ưu ngưỡng dự đoán (threshold tuning) hay chạy SHAP (thuộc Gói I và Gói J).
- Không chỉnh sửa `src/preprocess.py`, `src/baseline_models.py`, `src/imbalance.py` hay template cũ `src/train.py` / `notebooks/05_model_training.ipynb`.

### Điều cần tránh (Anti-goals)
- Tuyệt đối không để xảy ra Data Leakage: bộ tiền xử lý (`SimpleImputer`, `OneHotEncoder`) và `scale_pos_weight` phải luôn được tính trên tập train của từng fold CV.
- Không chọn mô hình chỉ theo `Accuracy` và không làm đẹp/bỏ sót kết quả thực nghiệm thấp hơn kỳ vọng.

## 3. Ràng buộc kỹ thuật

- Cố định `RANDOM_STATE = 42`, `N_SPLITS = 5`.
- Mọi hàm trong `src/xgboost_model.py` phải có type hints, docstring rõ ràng và không làm biến đổi DataFrame đầu vào.
- Sử dụng đường dẫn tương đối (`pathlib.Path`), không hardcode đường dẫn máy cá nhân.
- Notebook `notebooks/05_xgboost_tuning.ipynb` phải chạy sạch từ đầu đến cuối (Restart & Run All) trước khi commit.
- File `.joblib` bị `.gitignore` loại trừ khỏi git nên được tạo lại dễ dàng qua lệnh CLI `python -m src.xgboost_model`.

## 4. Phương án đã cân nhắc (Approaches)

1. **Phương án A — Tách riêng module & notebook cho Gói G (`src/xgboost_model.py`, `notebooks/05_xgboost_tuning.ipynb`) [Đã chọn]:**
   - *Ưu điểm:* Đồng bộ với cấu trúc bàn giao của Gói E (`src/baseline_models.py`, `notebooks/02_logistic_regression_decision_tree.ipynb`) và Gói H (`src/imbalance.py`), không gây xung đột git với các thành viên khác khi merge.
   - *Đánh đổi:* Có thêm một module và notebook riêng cho XGBoost thay vì gộp chung trong `src/train.py`.
2. **Phương án B — Viết lại trực tiếp `src/train.py` và `notebooks/05_model_training.ipynb`:**
   - *Ưu điểm:* Giữ nguyên tên file template ban đầu.
   - *Đánh đổi:* Template cũ đang bám theo `telco_clean.csv` và gộp chung cả 4 mô hình, dễ xung đột với TV3 (Random Forest) và TV5.

## 5. Quyết định thiết kế chi tiết

- **Không gian tìm kiếm siêu tham số (`XGBOOST_PARAM_DISTRIBUTIONS`):**
  - `n_estimators`: `[100, 200, 300, 400, 500]`
  - `max_depth`: `[2, 3, 4, 5, 6]`
  - `learning_rate`: `[0.01, 0.02, 0.03, 0.05, 0.08, 0.1]`
  - `min_child_weight`: `[1, 3, 5, 10, 15]`
  - `subsample`: `[0.6, 0.7, 0.8, 0.9, 1.0]`
  - `colsample_bytree`: `[0.5, 0.6, 0.7, 0.8, 1.0]`
  - `gamma`: `[0.0, 0.1, 0.3, 0.5, 1.0]`
  - `reg_alpha`: `[0.0, 0.05, 0.1, 0.5, 1.0, 2.0]`
  - `reg_lambda`: `[0.5, 1.0, 2.0, 5.0, 10.0]`
- **Chống rò rỉ `scale_pos_weight` trong `RandomizedSearchCV`:** Định nghĩa estimator `FoldWeightedXGBClassifier` (tương thích hoàn toàn `BaseEstimator`/`ClassifierMixin` của scikit-learn) nhận `auto_scale_pos_weight: bool`. Khi `fit(X, y)` trên từng fold train, nếu `auto_scale_pos_weight=True` thì tự tính `scale_pos_weight = neg_fold / pos_fold` từ đúng `y` của fold đó rồi fit `XGBClassifier` bên trong.
- **Lưu mô hình chuẩn cho Gói I/J:** Sau khi chọn cấu hình có `average_precision` CV cao nhất giữa 2 chiến lược (`none` và `class_weight`), hàm `fit_best_xgboost_pipeline` dựng một `sklearn.pipeline.Pipeline([("preprocessor", build_preprocessor(scale_numeric=False)), ("model", XGBClassifier(...))])` chuẩn (không bọc wrapper), fit trên toàn bộ `train.csv` và lưu bằng `joblib.dump` ra `models/xgboost_best.joblib`.
- **Sản phẩm đầu ra cố định:**
  - `reports/results/xgboost_tuning_results.csv`: toàn bộ các ứng viên (`n_iter` × 2 chiến lược) cùng điểm trung bình và độ lệch chuẩn 5 độ đo.
  - `reports/results/xgboost_cv_folds.csv`: điểm chi tiết từng fold (5 folds) cho 4 cấu hình (`default_none`, `default_class_weight`, `tuned_none`, `tuned_class_weight`).
  - `reports/results/xgboost_best_params.json`: cấu hình thắng cuộc, chiến lược, siêu tham số tối ưu và tóm tắt điểm CV.
  - `models/xgboost_best.joblib`: pipeline chuẩn đã fit trên toàn bộ tập train.
  - `notebooks/05_xgboost_tuning.ipynb`: notebook thực nghiệm chạy hoàn chỉnh, trực quan hóa so sánh trước/sau tinh chỉnh.
  - `docs/xgboost-tuning.md`: báo cáo bàn giao Gói G bằng tiếng Việt.
