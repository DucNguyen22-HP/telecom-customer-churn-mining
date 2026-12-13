# Telecom Customer Churn Mining — Kế hoạch triển khai chi tiết

**Đề tài (VI):** Khai phá dữ liệu khách hàng viễn thông nhằm dự đoán nguy cơ rời bỏ dịch vụ và phân tích các yếu tố ảnh hưởng  
**Đề tài (EN):** Telecom Customer Data Mining for Churn Prediction and Factor Analysis  
**Spec:** [de_bai.md](../../../de_bai.md) · **Quy ước nhóm:** [team_agreement.md](../../team_agreement.md)

---

## 1. Cấu trúc Repository chuẩn (khớp 100% với `de_bai.md`)

```text
telecom-customer-churn-mining/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training.ipynb
│   ├── 06_model_evaluation.ipynb
│   └── 07_model_interpretation.ipynb
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluation.py
│   └── explainability.py
├── models/
├── reports/
│   ├── figures/
│   └── results/
└── docs/
    ├── proposal.md
    └── references.md
```

---

## 2. Nguyên tắc kỹ thuật xuyên suốt (Global Constraints)

- **Dataset:** IBM Telco Customer Churn (`data/raw/telco_customer_churn.csv`) — ~7.043 bản ghi, 21 thuộc tính, nhãn `Churn` (Yes/No, tỷ lệ churn ~26,5%). Không ghi đè hoặc sửa trực tiếp dữ liệu trong `data/raw/`.
- **Hằng số dùng chung** (định nghĩa tập trung ở đầu `src/preprocessing.py` để các module/notebook khác import lại): `RANDOM_STATE = 42`, `TEST_SIZE = 0.2`, `N_SPLITS = 5`, `TARGET_COL = "Churn"`, `ID_COL = "customerID"`.
- **Chống Data Leakage:** Chia train/test **1 lần duy nhất** với `stratify=y`. Mọi bước `StandardScaler`, `OneHotEncoder`, `SMOTE` phải nằm trong `Pipeline` (`imblearn.pipeline.Pipeline`) và chỉ fit trên tập train / từng fold CV. Tập test chỉ dùng ở bước đánh giá cuối (`06_model_evaluation.ipynb`).
- **4 mô hình bắt buộc:** Logistic Regression, Decision Tree, Random Forest, XGBoost.
- **3 chiến lược mất cân bằng:** `none` (baseline), `class_weight` (`class_weight="balanced"` hoặc `scale_pos_weight` cho XGBoost), `smote` (trong CV trên tập train).
- **Metric đánh giá:** Precision, Recall, F1-score, ROC-AUC, **PR-AUC** (metric chính chọn mô hình), Confusion Matrix. Không chọn mô hình chỉ dựa trên Accuracy.
- **Diễn giải & Định vị:** Không mặc định threshold `0.5`; SHAP giải thích đóng góp vào dự đoán của mô hình (không suy diễn nhân quả); không định vị sản phẩm là hệ thống real-time.

---

## 3. Kế hoạch triển khai chi tiết theo từng giai đoạn

### Task 0: Môi trường & Tài liệu khởi tạo
**Files:** `requirements.txt`, `.gitignore`, `docs/proposal.md`, `docs/references.md`, `data/raw/telco_customer_churn.csv`
- [ ] Tạo môi trường ảo `.venv` (`py -3.13 -m venv .venv`), cài thư viện từ `requirements.txt` (bổ sung `scipy`, `joblib` nếu cần).
- [ ] Tải dataset IBM Telco Customer Churn từ Kaggle/IBM GitHub vào `data/raw/telco_customer_churn.csv`, ghi nguồn & ngày tải vào `docs/references.md`.
- [ ] Viết `docs/proposal.md`: bối cảnh, mục tiêu 3 lớp (Khai phá – Dự đoán – Diễn giải & Ứng dụng), phạm vi dữ liệu tĩnh, bộ metric đánh giá.
- [ ] Kiểm tra `git status` đảm bảo không track `.venv/` hay file dữ liệu lớn.

---

### Task 1: Hiểu dữ liệu & Tiền xử lý (`src/preprocessing.py`, NB01, NB02)
**Files:**
- `src/preprocessing.py`
- `notebooks/01_data_understanding.ipynb`
- `notebooks/02_data_preprocessing.ipynb`
- **Outputs:** `data/processed/telco_clean.csv`, `reports/results/01_data_profile.csv`

**Các hàm trong `src/preprocessing.py`:**
- `load_raw_data(path)` $\rightarrow$ `pd.DataFrame`
- `validate_schema(df)` $\rightarrow$ kiểm tra đủ 21 cột kỳ vọng
- `clean_total_charges(df)` $\rightarrow$ `pd.to_numeric(errors="coerce")`, xử lý 11 dòng `tenure == 0` có chuỗi rỗng `" "` thành `0.0`
- `encode_target(df)` $\rightarrow$ map `Churn`: `Yes -> 1`, `No -> 0`
- `drop_identifier(df)` $\rightarrow$ bỏ cột `customerID`
- `normalize_service_values(df)` $\rightarrow$ chuẩn hóa `"No internet service"` / `"No phone service"` $\rightarrow$ `"No"`
- `preprocess(df)` $\rightarrow$ pipeline tổng hợp chạy tuần tự các hàm trên (luôn dùng `df.copy()`)

**Checklist thực hiện:**
- [ ] **NB01 (`01_data_understanding.ipynb`):** Kiểm tra `shape` `(7043, 21)`, `dtypes`, missing values, duplicate rows, phân nhóm 21 thuộc tính theo 6 nhóm trong `de_bai.md`, phát hiện bất thường của `TotalCharges`. Lưu bảng profile ra `reports/results/01_data_profile.csv`.
- [ ] **NB02 (`02_data_preprocessing.ipynb`):** Gọi `preprocess()` từ `src/preprocessing.py`, kiểm tra lại `shape == (7043, 20)`, không còn NaN, tỷ lệ `Churn ≈ 26.5%`, lưu ra `data/processed/telco_clean.csv`.
- [ ] Chạy **Restart & Run All** cho NB01, NB02 không lỗi.

---

### Task 2: Khai phá dữ liệu — EDA (`03_exploratory_data_analysis.ipynb`)
**Files:**
- `notebooks/03_exploratory_data_analysis.ipynb`
- **Outputs:** `reports/figures/03_*.png`, `reports/results/03_statistical_tests.csv`

**Checklist thực hiện:**
- [ ] Phân tích tỷ lệ `Churn` tổng thể (`03_churn_distribution.png`).
- [ ] Phân tích `Churn` theo nhóm biến trọng tâm:
  - Hợp đồng: `Contract`, `PaperlessBilling` (`03_churn_by_contract.png`)
  - Thời gian sử dụng: `tenure` — histogram/KDE 2 nhóm (`03_tenure_by_churn.png`)
  - Thanh toán: `PaymentMethod`, `MonthlyCharges`, `TotalCharges` (`03_churn_by_payment.png`, `03_charges_by_churn.png`)
  - Dịch vụ & Nhân khẩu học: `InternetService`, `OnlineSecurity`, `TechSupport`, `SeniorCitizen`, `Partner`, `Dependents` (`03_churn_by_services.png`, `03_churn_by_demographics.png`)
  - Ma trận tương quan các biến số (`03_numeric_correlation.png`)
- [ ] **Kiểm định thống kê (Statistical Analysis):** Chi-square + Cramér's V cho biến phân loại; Mann-Whitney U cho `tenure`, `MonthlyCharges`, `TotalCharges` $\rightarrow$ lưu `reports/results/03_statistical_tests.csv`.
- [ ] Tổng hợp **5–7 insight chính** và giả thuyết cho bước Feature Engineering ở cuối notebook.

---

### Task 3: Feature Engineering & Chuẩn bị dữ liệu (`src/feature_engineering.py`, NB04)
**Files:**
- `src/feature_engineering.py`
- `notebooks/04_feature_engineering.ipynb`

**Các hàm trong `src/feature_engineering.py`:**
- `add_features(df)` $\rightarrow$ tạo đặc trưng mới:
  - `tenure_group`: `0-12`, `13-24`, `25-48`, `49-72`
  - `num_services`: tổng số dịch vụ đang đăng ký
  - `avg_monthly_spend`: `TotalCharges / tenure` (nếu `tenure == 0` lấy `MonthlyCharges` để tránh chia 0)
  - `is_month_to_month`: `1` nếu `Contract == "Month-to-month"`, ngược lại `0`
- `split_data(df)` $\rightarrow$ trả về `X_train, X_test, y_train, y_test` (`test_size=0.2`, `stratify=y`, `random_state=42`)
- `get_feature_lists(X)` $\rightarrow$ tách `numeric_cols` và `categorical_cols` (`SeniorCitizen` đưa vào categorical)
- `build_preprocessor(numeric_cols, categorical_cols)` $\rightarrow$ `ColumnTransformer` (`StandardScaler` cho numeric; `OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)` cho categorical)

**Checklist thực hiện:**
- [ ] **NB04 (`04_feature_engineering.ipynb`):** Áp dụng `add_features()`, trực quan hóa tỷ lệ churn theo các đặc trưng mới tạo để kiểm chứng giả thuyết từ EDA.
- [ ] Chia `split_data()` (train: 5.634, test: 1.409), kiểm tra tỷ lệ `Churn` cân bằng giữa 2 tập, kiểm tra số chiều sau `ColumnTransformer`.

---

### Task 4: Huấn luyện mô hình & Thực nghiệm mất cân bằng (`src/train.py`, NB05)
**Files:**
- `src/train.py`
- `notebooks/05_model_training.ipynb`
- **Outputs:** `reports/results/05_cv_imbalance_comparison.csv`, `reports/results/05_best_params.json`, `reports/figures/05_imbalance_comparison.png`, `models/*.joblib`

**Các hàm trong `src/train.py`:**
- `get_model(name, strategy, y_train)` $\rightarrow$ khởi tạo `logistic_regression`, `decision_tree`, `random_forest`, `xgboost` tương ứng với `none` hoặc `class_weight` (`scale_pos_weight` cho XGBoost).
- `build_pipeline(name, strategy, preprocessor, y_train)` $\rightarrow$ `imblearn.pipeline.Pipeline` gồm `preprocessor` $\rightarrow$ (`smote` nếu `strategy == "smote"`) $\rightarrow$ `model`.
- `run_cv_experiment(X_train, y_train)` $\rightarrow$ chạy `StratifiedKFold(5)` cho **4 mô hình × 3 chiến lược = 12 cấu hình**, đo `precision, recall, f1, roc_auc, average_precision`.
- `tune_pipeline(pipeline, name, X_train, y_train)` $\rightarrow$ `RandomizedSearchCV` tối ưu theo `average_precision` (PR-AUC).
- `save_model(pipeline, name)` $\rightarrow$ lưu bằng `joblib.dump` vào `models/`.

**Checklist thực hiện:**
- [ ] **NB05 (`05_model_training.ipynb`):** Chạy 12 thực nghiệm CV trên tập train, vẽ biểu đồ so sánh (`05_imbalance_comparison.png`), trả lời câu hỏi: *Xử lý mất cân bằng có giúp tăng Recall không và Precision giảm bao nhiêu?*
- [ ] Chọn chiến lược tốt nhất cho từng mô hình $\rightarrow$ chạy `tune_pipeline()` $\rightarrow$ lưu 4 model tốt nhất vào `models/` và siêu tham số vào `reports/results/05_best_params.json`.

---

### Task 5: Đánh giá mô hình & Tối ưu ngưỡng (`src/evaluation.py`, NB06)
**Files:**
- `src/evaluation.py`
- `notebooks/06_model_evaluation.ipynb`
- **Outputs:** `reports/results/06_test_metrics.csv`, `reports/results/06_threshold_table.csv`, `reports/figures/06_*.png`

**Các hàm trong `src/evaluation.py`:**
- `compute_metrics(y_true, y_proba, threshold=0.5)` $\rightarrow$ `precision, recall, f1, roc_auc, pr_auc, accuracy`
- `get_oof_proba(pipeline, X_train, y_train)` $\rightarrow$ lấy xác suất out-of-fold trên tập train để chọn ngưỡng (không nhìn vào tập test)
- `threshold_table(y_true, y_proba)` & `find_optimal_threshold(y_true, y_proba, strategy="max_f1" | "min_recall")`
- `plot_confusion_matrix(...)`, `plot_roc_pr_curves(...)`, `plot_threshold_tradeoff(...)`

**Checklist thực hiện:**
- [ ] **NB06 (`06_model_evaluation.ipynb`):**
  1. Tìm threshold tối ưu trên **out-of-fold tập train** (so sánh `0.5` vs `max_f1` vs `min_recall=0.80`).
  2. Đánh giá 4 mô hình trên **tập test** ở ngưỡng `0.5` và ngưỡng tối ưu; lưu `06_test_metrics.csv`.
  3. Vẽ ROC curve, PR curve (`06_roc_pr_curves.png`), Confusion Matrix (`06_confusion_matrix_*.png`), Threshold tradeoff (`06_threshold_tradeoff.png`).
  4. Chốt **mô hình cuối cùng** dựa trên PR-AUC + Recall/Precision ở ngưỡng đã chọn.

---

### Task 6: Diễn giải SHAP, Phân nhóm rủi ro & Chiến lược giữ chân (`src/explainability.py`, NB07)
**Files:**
- `src/explainability.py`
- `notebooks/07_model_interpretation.ipynb`
- **Outputs:** `reports/figures/07_*.png`, `reports/results/07_shap_importance.csv`, `reports/results/07_segment_profile.csv`, `reports/results/07_retention_strategy.md`

**Các hàm trong `src/explainability.py`:**
- `compute_shap_values(pipeline, X)` $\rightarrow$ `TreeExplainer` (RF/DT/XGB) hoặc `LinearExplainer` (LR) sau bước `preprocessor`
- `shap_importance_table(explanation)` $\rightarrow$ xếp hạng `mean_abs_shap`
- `assign_risk_segment(y_proba, low=0.30, high=0.60)` $\rightarrow$ phân 3 nhóm `Low` / `Medium` / `High`
- `profile_segments(df, segments, y_true)` $\rightarrow$ thống kê tỷ lệ churn thực tế, `tenure`, `MonthlyCharges`, `% Month-to-month`, `% Fiber optic`, `% Electronic check`, `% No TechSupport` theo từng nhóm

**Checklist thực hiện:**
- [ ] **NB07 (`07_model_interpretation.ipynb`):**
  1. **SHAP Global:** Beeswarm plot, Bar plot (`07_shap_beeswarm.png`, `07_shap_bar.png`), Dependence plot top 3 features; lưu `07_shap_importance.csv`.
  2. **SHAP Local:** Waterfall plot cho 3 ca tiêu biểu (True Positive rủi ro cao, False Positive, False Negative). Ghi chú rõ: *SHAP giải thích đóng góp vào dự đoán của mô hình, không chứng minh quan hệ nhân quả.*
  3. **Phân nhóm rủi ro (Customer Risk Segmentation):** Áp dụng `assign_risk_segment` trên tập test, kiểm chứng `actual_churn_rate` tăng dần từ Low $\rightarrow$ Medium $\rightarrow$ High (`07_risk_segments.png`), xuất `07_segment_profile.csv`.
  4. **Chiến lược giữ chân:** Viết đề xuất hành động cụ thể cho từng nhóm rủi ro vào `reports/results/07_retention_strategy.md` (và tóm tắt trong NB07).
  5. *(Mở rộng tùy chọn nếu còn thời gian):* Chạy Association Rule Mining (FP-Growth) ngay trong một section cuối của NB07 (hoặc script phụ khi cần) để đối chiếu tổ hợp đặc trưng hay churn với kết quả SHAP.

---

### Task 7: Hoàn thiện tài liệu & Kiểm tra cuối (`README.md`, `docs/`)
- [ ] Cập nhật [README.md](../../../README.md) theo đúng mẫu mục 6 của `de_bai.md` + hướng dẫn cài đặt, chạy notebook và bảng kết quả cuối.
- [ ] Rà soát `docs/proposal.md` và `docs/references.md`.
- [ ] Chạy lại toàn bộ `notebooks/01_…` $\rightarrow$ `notebooks/07_…` bằng **Restart & Run All**, kiểm tra `git status` sạch sẽ trước khi nộp.

---

## 4. Phân công chi tiết theo thành viên

> Căn cứ: *Kế hoạch phân công và lịch thực hiện.pdf* (5 thành viên, 12 gói A–L, 8 tuần). Phần này chỉ ánh xạ các gói đó vào **file cụ thể trong repo** và **việc phải làm trên từng file**.

> [!IMPORTANT]
> Khung code trong `src/` và `notebooks/` **đã được tạo sẵn nhưng chưa chạy với dữ liệu thật**. Nhiệm vụ của mỗi người với file mình phụ trách là: đọc hiểu → chạy với dữ liệu thật → sửa lỗi / hoàn thiện → viết nhận xét → mở PR. Người phụ trách chịu trách nhiệm cuối cùng về tính đúng của file đó.

### 4.1. Danh sách thành viên

| Mã | Họ tên | Vai trò chính | Gói |
| :---: | :--- | :--- | :--- |
| TV1 | *[Điền tên]* | Trưởng nhóm, quản lý và tích hợp | A, B, slide mở đầu & kết luận |
| TV2 | Cường | Tiền xử lý và mô hình cơ bản | C, E, slide dữ liệu |
| TV3 | *[Điền tên]* | EDA và Random Forest | D, F |
| TV4 | *[Điền tên]* | XGBoost và xử lý mất cân bằng | G, H, slide mô hình |
| TV5 | *[Điền tên]* | Đánh giá, diễn giải, ứng dụng | I, J, K |

### 4.2. Bảng sở hữu file (mỗi file 1 người phụ trách, 1 người review)

| File | Gói | Phụ trách | Review | Ghi chú |
| :--- | :---: | :---: | :---: | :--- |
| `README.md`, `requirements.txt`, `.gitignore` | A | TV1 | TV2 | Ai cần thêm thư viện thì báo TV1 sửa `requirements.txt` |
| `docs/proposal.md`, `docs/team_agreement.md`, file plan này | A | TV1 | Cả nhóm | |
| `docs/references.md` | B | TV1 | TV5 | 5–8 bài báo + nguồn dataset |
| `src/preprocessing.py` | C | TV2 | TV4 | **Đường găng** — đầu ra bị khóa sau ngày 4 |
| `src/feature_engineering.py` | C | TV2 | TV4 | Chứa `split_data` → tập train/test cố định |
| `notebooks/01_data_understanding.ipynb` | D | TV3 | TV2 | EDA trên dữ liệu thô, làm từ ngày 1 |
| `notebooks/02_data_preprocessing.ipynb` | C | TV2 | TV3 | Sinh `data/processed/telco_clean.csv` |
| `notebooks/03_exploratory_data_analysis.ipynb` | D | TV3 | TV2 | EDA + kiểm định thống kê |
| `notebooks/04_feature_engineering.ipynb` | C | TV2 | TV4 | |
| `src/train.py` — phần dùng chung (`build_pipeline`, `run_cv_experiment`, `tune_pipeline`, `save_model`, `STRATEGIES`) | H | TV4 | TV5 | "Hàm bọc dùng chung" của gói H |
| `src/train.py` — khối `logistic_regression`, `decision_tree` trong `get_model` và `PARAM_GRIDS` | E | TV2 | TV4 | Chỉ sửa đúng khối của mình |
| `src/train.py` — khối `random_forest` | F | TV3 | TV4 | Chỉ sửa đúng khối của mình |
| `src/train.py` — khối `xgboost` | G | TV4 | TV5 | |
| `notebooks/05_model_training.ipynb` | E, F, G, H | TV4 (tích hợp) | TV1 | Mỗi người 1 section, xem quy tắc 4.5 |
| `src/evaluation.py` | I | TV5 | TV4 | Thêm hàm `evaluate()` theo yêu cầu gói I |
| `notebooks/06_model_evaluation.ipynb` | I | TV5 | TV3 | |
| `src/explainability.py` | J, K | TV5 | TV3 | Gồm SHAP + phân nhóm rủi ro |
| `notebooks/07_model_interpretation.ipynb` | J, K | TV5 | TV1 | |
| `models/*.joblib`, `reports/results/05_*` | E, F, G | Người train model đó | TV4 | Không push `.joblib` lên GitHub (đã `.gitignore`) |

> [!NOTE]
> File PDF gọi là `preprocess.py`, repo dùng tên `preprocessing.py` theo đúng cấu trúc trong `de_bai.md`. Cả hai là một.

### 4.3. Việc phải làm của từng thành viên

#### TV1 — Trưởng nhóm (Gói A, B · 16 giờ)
- [ ] **Ngày 1–2 (A):** Họp khởi động; push repo lên GitHub, mời thành viên, bật bảo vệ nhánh `main` (bắt buộc PR + 1 review); chốt `docs/team_agreement.md` và cho cả nhóm ký xác nhận.
- [ ] **Ngày 1–2 (A):** Tải dataset, gửi file `telco_customer_churn.csv` cho cả nhóm qua Drive (dữ liệu không push lên GitHub).
- [ ] **Ngày 3 → cuối tuần 3 (B):** Đọc 5–8 bài báo về churn prediction / SMOTE / SHAP; cập nhật `docs/references.md`; viết **Chương 2** báo cáo.
- [ ] **Liên tục:** Review & merge PR vào `main`; theo dõi đường găng C → E/F/G → I/J → K; hỏi tiến độ mỗi 2–3 ngày.
- [ ] **Tuần 4:** Điều phối review chéo theo cột "Review" ở bảng 4.2.
- [ ] **Tuần 5–6:** Ghép báo cáo hoàn chỉnh, định dạng; cập nhật `README.md` với kết quả cuối; làm slide mở đầu & kết luận.
- **Bàn giao:** Repo, kế hoạch, Chương 2, danh sách tài liệu tham khảo, báo cáo ghép hoàn chỉnh.

#### TV2 — Cường (Gói C, E · 16 giờ)
- [ ] **Ngày 1–4 (C) — ưu tiên số 1 của cả nhóm:**
  - `src/preprocessing.py`: chạy thử `preprocess()` trên dữ liệu thật, xác nhận đầu ra `(7043, 20)`, không NaN, tỷ lệ churn ≈ 0,265.
  - `src/feature_engineering.py`: xác nhận `add_features()`, `split_data()` cho train 5.634 / test 1.409, tỷ lệ churn hai tập gần bằng nhau.
  - `notebooks/02_data_preprocessing.ipynb`, `notebooks/04_feature_engineering.ipynb`: chạy Restart & Run All không lỗi.
  - **Ngày 4: mở PR và thông báo nhóm "C đã bàn giao".** Từ lúc này **không được đổi** tên hàm, tên cột, cách chia train/test (`RANDOM_STATE = 42`, `TEST_SIZE = 0.2`). Muốn đổi phải báo cả nhóm.
- [ ] **Tuần 2–3 (E):** Hoàn thiện khối `logistic_regression`, `decision_tree` trong `src/train.py`; chạy CV + tuning hai mô hình này trong section *E* của `notebooks/05_model_training.ipynb`; lưu kết quả CV.
- [ ] **Tuần 4:** Sửa theo góp ý review. **Tuần 5:** Viết mục "Dữ liệu và tiền xử lý" + phần kết quả LR/DT. **Tuần 6:** Slide dữ liệu.
- **Bàn giao:** `preprocessing.py`, `feature_engineering.py`, NB02, NB04, `telco_clean.csv`, kết quả CV của LR & DT.

#### TV3 (Gói D, F · 20 giờ)
- [ ] **Ngày 1 → cuối tuần 2 (D):**
  - `notebooks/01_data_understanding.ipynb`: khám phá dữ liệu thô (không cần chờ TV2).
  - `notebooks/03_exploratory_data_analysis.ipynb`: khi có `telco_clean.csv` thì bổ sung đủ các biểu đồ ở Task 2 của plan (churn theo `Contract`, `tenure`, `PaymentMethod`, `MonthlyCharges`, dịch vụ, nhân khẩu học, tương quan); kiểm định Chi-square / Cramér's V / Mann-Whitney U; viết **5–7 insight**.
  - Lưu biểu đồ `reports/figures/03_*.png` (`dpi=300`).
- [ ] **Tuần 2–3 (F):** Hoàn thiện khối `random_forest` trong `src/train.py`; chạy CV + tuning trong section *F* của NB05.
- [ ] **Tuần 4:** Sửa theo góp ý; review `06_model_evaluation.ipynb` và `src/explainability.py` của TV5. **Tuần 5:** Viết mục "Phân tích khám phá" + kết quả RF. **Tuần 6:** Slide phần mình.
- **Bàn giao:** NB01, NB03, bộ biểu đồ EDA, bảng kiểm định thống kê, kết quả CV của RF.

#### TV4 (Gói G, H · 18 giờ)
- [ ] **Ngày 1 → cuối tuần 1 (H):** Hoàn thiện phần dùng chung của `src/train.py`: `build_pipeline` (3 cấu hình `none` / `class_weight` / `smote`, SMOTE **nằm trong** `imblearn.Pipeline`), `run_cv_experiment`, `tune_pipeline`. Thử trước trên dữ liệu thô / dữ liệu giả khi chưa có C. **Cuối tuần 1: thông báo nhóm "khung H đã xong"** để TV2, TV3 cắm mô hình vào.
- [ ] **Tuần 2–3 (G):** Hoàn thiện khối `xgboost` trong `src/train.py` (`scale_pos_weight` cho cấu hình `class_weight`); tinh chỉnh siêu tham số trong section *G* của NB05.
- [ ] **Tuần 3–4 (H, tích hợp):** Chạy `run_cv_experiment` cho đủ **4 mô hình × 3 cấu hình**; xuất `reports/results/05_cv_imbalance_comparison.csv` và biểu đồ so sánh; trả lời câu hỏi "xử lý mất cân bằng có tăng Recall không, Precision giảm bao nhiêu?". Gom section E, F, G thành NB05 hoàn chỉnh.
- [ ] **Tuần 4:** Hoàn tất tinh chỉnh, chốt 4 model cuối, báo TV5. **Tuần 5:** Viết phần mô hình & mất cân bằng. **Tuần 6:** Slide mô hình.
- **Bàn giao:** Hàm bọc dùng chung trong `train.py`, NB05 hoàn chỉnh, bảng so sánh 3 cấu hình, model XGBoost đã tinh chỉnh.

#### TV5 (Gói I, J, K · 20 giờ)
- [ ] **Ngày 1 → cuối tuần 1 (I, khung):** Hoàn thiện `src/evaluation.py`: thêm hàm `evaluate(pipeline, X_train, y_train, X_test, y_test) -> dict` (gọi `get_oof_proba` → `find_optimal_threshold` trên **train** → `compute_metrics` trên **test** ở ngưỡng 0,5 và ngưỡng tối ưu).
- [ ] **Ngày 3–4 (J, thử sớm):** Thử `compute_shap_values` trong `src/explainability.py` trên một Logistic Regression đơn giản để chắc code SHAP chạy được.
- [ ] **Tuần 2–3:** Cắm các model mà TV2/TV3/TV4 đã xong vào khung đánh giá để phát hiện lỗi sớm.
- [ ] **Tuần 4 (I, J — chạy thật):**
  - `notebooks/06_model_evaluation.ipynb`: bảng kết quả tổng hợp, ROC/PR curve, Confusion Matrix, chọn ngưỡng, **phân tích lỗi** (xem đặc điểm các ca False Negative / False Positive); chốt mô hình cuối.
  - `notebooks/07_model_interpretation.ipynb`: SHAP global (beeswarm, bar), dependence plot, waterfall cho 3 ca tiêu biểu; so sánh với feature importance của RF/XGBoost.
- [ ] **Tuần 5 (K):** Trong NB07, phân nhóm Low / Medium / High, mô tả chân dung từng nhóm, viết đề xuất chiến lược giữ chân. Viết mục "Kết quả", "Diễn giải" và "Đề xuất ứng dụng". **Tuần 6:** Slide phần mình.
- **Bàn giao:** Hàm `evaluate()`, bảng kết quả tổng hợp, biểu đồ SHAP, bảng phân nhóm rủi ro, mục "Đề xuất ứng dụng".

### 4.4. Thứ tự phụ thuộc & mốc bàn giao

```mermaid
flowchart LR
    A["A: Repo, quy ước (TV1, ngày 1-2)"] --> C["C: Tiền xử lý (TV2, ngày 1-4)"]
    A --> H["H: Khung pipeline mất cân bằng (TV4, tuần 1)"]
    A --> I0["I: Khung đánh giá (TV5, tuần 1)"]
    RAW["Dữ liệu thô"] --> D["D: EDA (TV3, tuần 1-2)"]
    C --> E["E: LR + DT (TV2)"]
    C --> F["F: Random Forest (TV3)"]
    C --> G["G: XGBoost (TV4)"]
    H --> E
    H --> F
    H --> G
    E --> IJ["I, J: Đánh giá + SHAP (TV5, tuần 4)"]
    F --> IJ
    G --> IJ
    I0 --> IJ
    IJ --> K["K: Nhóm nguy cơ (TV5, tuần 5)"]
    K --> R["Tích hợp báo cáo (TV1, tuần 5-6)"]
```

**Đường găng:** C → E/F/G → I/J → K → tích hợp báo cáo. Trễ ở C thì cả nhóm trễ.

| Mốc | Hạn | Ai bàn giao | Ai đang chờ |
| :--- | :--- | :---: | :--- |
| Repo + quy ước chung | Ngày 2 | TV1 | Cả nhóm |
| C bản chạy được (`telco_clean.csv`, `split_data`) | **Ngày 4** | TV2 | TV3 (NB03), TV2/TV3/TV4 (mô hình), TV5 |
| Khung H (`build_pipeline`, `run_cv_experiment`) | Cuối tuần 1 | TV4 | TV2, TV3 |
| Khung I (`evaluate()`) | Cuối tuần 1 | TV5 | — |
| EDA + insight | Cuối tuần 2 | TV3 | TV1 (báo cáo), TV5 (đối chiếu SHAP) |
| Model LR, DT, RF, XGBoost + kết quả CV | Cuối tuần 3 | TV2, TV3, TV4 | TV5 |
| Model cuối đã tinh chỉnh | Tuần 4 | TV4 | TV5 |
| Đánh giá + SHAP | Cuối tuần 4 | TV5 | TV5 (gói K) |
| Nhóm nguy cơ + đề xuất | Giữa tuần 5 | TV5 | TV1 |
| Phần báo cáo của từng người | Cuối tuần 5 | TV2–TV5 | TV1 |
| Báo cáo ghép | Giữa tuần 6 | TV1 | Cả nhóm |
| Slide | Cuối tuần 6 | Cả nhóm | — |
| Đọc duyệt, tập thuyết trình | Tuần 7 | Cả nhóm | — |
| Dự phòng, nộp bài | Tuần 8 | TV1 | — |

**Trong lúc chờ thì làm gì:**
- TV3 chưa có `telco_clean.csv` → làm NB01 trên dữ liệu thô.
- TV4 chưa có C → viết và thử khung H bằng dữ liệu thô đã tự `pd.to_numeric(TotalCharges)` tạm.
- TV5 chưa có model → viết `evaluate()`, thử SHAP trên một Logistic Regression tự train nhanh.
- TV2, TV3 chưa có khung H → đọc tài liệu mô hình của mình, chuẩn bị `PARAM_GRIDS`.

### 4.5. Quy tắc tránh đụng file khi làm chung

1. **Mỗi người làm trên nhánh riêng**, đặt tên theo gói: `feature/c-preprocessing`, `feature/d-eda`, `feature/e-lr-dt`, `feature/f-random-forest`, `feature/g-xgboost`, `feature/h-imbalance`, `feature/i-evaluation`, `feature/j-shap`, `feature/k-risk-segmentation`. Không push thẳng lên `main`.
2. **Chỉ sửa file mình phụ trách** theo bảng 4.2. Thấy lỗi ở file người khác → báo người đó hoặc ghi vào PR, không tự sửa.
3. **`src/train.py` có 3 người cùng sửa:** mỗi người chỉ sửa đúng khối `if name == "<model của mình>"` trong `get_model` và đúng key của mình trong `PARAM_GRIDS`. Phần dùng chung chỉ TV4 sửa.
4. **`notebooks/05_model_training.ipynb` có 4 người cùng dùng** (file `.ipynb` rất khó gộp khi xung đột):
   - TV4 tạo sẵn 4 section có tiêu đề: *E – LR & DT (TV2)*, *F – Random Forest (TV3)*, *G – XGBoost (TV4)*, *H – So sánh mất cân bằng (TV4)*.
   - Mỗi người nháp ở notebook cá nhân trên máy (không commit), xong mới chép code vào đúng section của mình.
   - **Lần lượt từng người** commit vào NB05: TV2 → TV3 → TV4. Người sau `git pull` bản mới nhất rồi mới sửa.
5. **Trước khi mở PR:** Restart & Run All notebook không lỗi; `git status` không có `.csv`, `.joblib`, `.venv/`.
6. **Đổi đầu ra của file người khác đang dùng** (tên hàm, tên cột, kiểu trả về) → phải báo nhóm trước và được TV1 đồng ý.
