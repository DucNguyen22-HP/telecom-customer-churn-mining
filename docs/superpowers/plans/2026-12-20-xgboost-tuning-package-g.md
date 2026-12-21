# Kế hoạch triển khai Gói G: XGBoost và tinh chỉnh siêu tham số

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Xây dựng module tinh chỉnh siêu tham số XGBoost chống Data Leakage (`src/xgboost_model.py`), thực nghiệm 5-fold CV so sánh trước/sau tinh chỉnh trên `data/processed/train.csv`, lưu mô hình tốt nhất (`models/xgboost_best.joblib`) tương thích SHAP cho Gói I/J, xuất notebook chạy sạch (`notebooks/05_xgboost_tuning.ipynb`) và báo cáo bàn giao (`docs/xgboost-tuning.md`).

**Architecture:** Tái sử dụng `TELCO_COLUMNS` và `build_preprocessor(scale_numeric=False)` từ `src/preprocess.py`. Trong quá trình `RandomizedSearchCV` và đánh giá 5-fold CV, bọc `XGBClassifier` bằng `FoldWeightedXGBClassifier` (tuân thủ chuẩn `BaseEstimator`/`ClassifierMixin` của scikit-learn) để tự tính `scale_pos_weight = neg_fold / pos_fold` riêng trong từng fold huấn luyện khi `strategy="class_weight"`. Sau khi chọn cấu hình đạt `average_precision` (PR-AUC) trung bình cao nhất, dựng lại một `sklearn.pipeline.Pipeline` chuẩn chứa `XGBClassifier` trực tiếp để fit trên toàn bộ `train.csv` và xuất bằng `joblib`.

**Tech Stack:** Python 3.12 (`.venv`), `pandas`, `numpy`, `scikit-learn`, `xgboost`, `joblib`, `matplotlib`, `jupyter`/`nbconvert`, `pytest`.

**Spec:** [2026-12-20-xgboost-tuning-package-g-design.md](../specs/2026-12-20-xgboost-tuning-package-g-design.md)

## Global Constraints

- Tái sử dụng `TELCO_COLUMNS` và `build_preprocessor(scale_numeric=False)` từ `src/preprocess.py`; không sửa `src/preprocess.py`, `src/baseline_models.py`, `src/imbalance.py`, `src/train.py`, `notebooks/05_model_training.ipynb` hay `data/processed/test.csv`.
- Cố định `RANDOM_STATE = 42` và `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` khớp hoàn toàn với Gói E và Gói H.
- Tính đủ 5 độ đo (`average_precision`, `roc_auc`, `precision`, `recall`, `f1`) với độ lệch chuẩn mẫu `ddof=1`; lấy `average_precision` (PR-AUC) làm chỉ số chính chọn cấu hình.
- Mọi hàm trong `src/xgboost_model.py` phải có type hints, docstring rõ ràng, đường dẫn tương đối (`pathlib.Path`) và không làm biến đổi DataFrame đầu vào.
- Notebook `notebooks/05_xgboost_tuning.ipynb` phải chạy sạch toàn bộ cell từ đầu đến cuối trước khi commit.

## Review Focus

- **Tương thích `sklearn.base.clone`:** `FoldWeightedXGBClassifier` phải lưu nguyên vẹn mọi tham số `__init__` dưới dạng thuộc tính cùng tên để `clone()` và `RandomizedSearchCV` hoạt động không mất cấu hình.
- **Bảo vệ fold không có lớp dương (hoặc chỉ 1 lớp):** `FoldWeightedXGBClassifier.fit()` phải báo `ValueError` rõ ràng khi `y` không chứa đủ cả 2 lớp `0` và `1` thay vì chia cho 0 hoặc trả `scale_pos_weight` sai.
- **Rò rỉ `scale_pos_weight` giữa các fold:** Khi `strategy="class_weight"`, giá trị `scale_pos_weight` trong từng fold của `evaluate_xgboost_variants` và `tune_xgboost` phải khớp chính xác `neg_fold / pos_fold` của đúng tập train fold đó, không dùng tỷ lệ toàn cục.
- **Đầu vào không hợp lệ:** Truyền `strategy` ngoài `("none", "class_weight")`, khóa tham số XGBoost không tồn tại, `n_iter <= 0`, thiếu/sai thứ tự cột Telco hoặc nhãn `Churn` ngoài `{0, 1}` phải báo `ValueError` ngay và không biến đổi DataFrame đầu vào.
- **Tính tương thích khi bàn giao Gói I/J:** `fit_best_xgboost_pipeline` phải trả về `sklearn.pipeline.Pipeline` chuẩn có bước `"model"` là `xgboost.XGBClassifier` trực tiếp (không bọc wrapper), có thể `joblib.dump`/`joblib.load` và gọi `predict_proba` trả xác suất hợp lệ trong `[0, 1]`.

---

### Task 1: Bộ ước lượng XGBoost an toàn theo fold & hàm dựng Pipeline (`src/xgboost_model.py`)

**Files:**
- Create: `src/xgboost_model.py`
- Test: `tests/test_xgboost_model.py`

**Interfaces:**
- Consumes: `src.preprocess.build_preprocessor(*, scale_numeric: bool = False) -> ColumnTransformer`
- Produces:
  - `XGBOOST_STRATEGIES: tuple[str, ...] = ("none", "class_weight")`
  - `XGBOOST_PARAM_DISTRIBUTIONS: dict[str, list[int | float]]` (9 siêu tham số: `n_estimators`, `max_depth`, `learning_rate`, `min_child_weight`, `subsample`, `colsample_bytree`, `gamma`, `reg_alpha`, `reg_lambda`)
  - `FoldWeightedXGBClassifier(BaseEstimator, ClassifierMixin)` với các tham số khởi tạo khớp không gian tìm kiếm cộng `auto_scale_pos_weight: bool = False`, `random_state: int = 42`, `n_jobs: int = -1`; thuộc tính sau fit `estimator_`, `scale_pos_weight_`, `classes_`; các phương thức `fit(X, y)`, `predict(X)`, `predict_proba(X)`
  - `build_xgboost_pipeline(strategy: str = "none", *, params: dict[str, object] | None = None, random_state: int = 42, fold_weighted: bool = True, scale_pos_weight: float = 1.0) -> Pipeline`

- [ ] **Step 1: Write failing unit tests for `FoldWeightedXGBClassifier` and `build_xgboost_pipeline` in `tests/test_xgboost_model.py`**

```python
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.xgboost_model import (
    XGBOOST_PARAM_DISTRIBUTIONS,
    XGBOOST_STRATEGIES,
    FoldWeightedXGBClassifier,
    build_xgboost_pipeline,
)


def test_fold_weighted_xgb_computes_ratio_and_supports_clone():
    est = FoldWeightedXGBClassifier(
        auto_scale_pos_weight=True,
        n_estimators=10,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
        n_jobs=1,
    )
    cloned = clone(est)
    assert cloned.get_params() == est.get_params()

    rng = np.random.default_rng(42)
    X = rng.normal(size=(25, 4))
    y = np.array([0] * 20 + [1] * 5)
    cloned.fit(X, y)

    assert cloned.scale_pos_weight_ == pytest.approx(4.0)
    assert isinstance(cloned.estimator_, XGBClassifier)
    probs = cloned.predict_proba(X)
    assert probs.shape == (25, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_fold_weighted_xgb_rejects_single_class_target():
    est = FoldWeightedXGBClassifier(auto_scale_pos_weight=True, n_estimators=5, n_jobs=1)
    X = np.zeros((10, 3))
    with pytest.raises(ValueError, match="both classes"):
        est.fit(X, np.zeros(10, dtype=int))
    with pytest.raises(ValueError, match="both classes"):
        est.fit(X, np.ones(10, dtype=int))


def test_build_xgboost_pipeline_modes_freshness_and_validation():
    assert XGBOOST_STRATEGIES == ("none", "class_weight")
    assert set(XGBOOST_PARAM_DISTRIBUTIONS) == {
        "n_estimators",
        "max_depth",
        "learning_rate",
        "min_child_weight",
        "subsample",
        "colsample_bytree",
        "gamma",
        "reg_alpha",
        "reg_lambda",
    }

    p1 = build_xgboost_pipeline("class_weight", params={"max_depth": 4, "learning_rate": 0.05})
    p2 = build_xgboost_pipeline("class_weight", params={"max_depth": 4, "learning_rate": 0.05})
    assert isinstance(p1, Pipeline)
    assert p1 is not p2
    assert list(p1.named_steps) == ["preprocessor", "model"]
    assert isinstance(p1.named_steps["preprocessor"], ColumnTransformer)
    assert isinstance(p1.named_steps["model"], FoldWeightedXGBClassifier)
    assert p1.named_steps["model"].auto_scale_pos_weight is True
    assert p1.named_steps["model"].max_depth == 4

    plain = build_xgboost_pipeline(
        "class_weight",
        params={"max_depth": 3},
        fold_weighted=False,
        scale_pos_weight=2.77,
    )
    assert isinstance(plain.named_steps["model"], XGBClassifier)
    assert plain.named_steps["model"].scale_pos_weight == pytest.approx(2.77)

    with pytest.raises(ValueError, match="strategy"):
        build_xgboost_pipeline("smote")
    with pytest.raises(ValueError, match="Unknown XGBoost parameter"):
        build_xgboost_pipeline("none", params={"not_a_param": 1})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_xgboost_model.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.xgboost_model'`

- [ ] **Step 3: Implement `XGBOOST_STRATEGIES`, `XGBOOST_PARAM_DISTRIBUTIONS`, `FoldWeightedXGBClassifier`, and `build_xgboost_pipeline` in `src/xgboost_model.py`**

- Định nghĩa `XGBOOST_PARAM_DISTRIBUTIONS` với đúng 9 khóa và danh sách giá trị trong spec (`docs/superpowers/specs/2026-12-20-xgboost-tuning-package-g-design.md`).
- Trong `FoldWeightedXGBClassifier.__init__`, lưu nguyên vẹn từng tham số thành thuộc tính cùng tên để tương thích `sklearn.base.clone`. Trong `fit(X, y)`: kiểm tra `y` chứa cả lớp `0` và `1` (ngược lại báo `ValueError("y must contain both classes 0 and 1")`), tính `self.scale_pos_weight_ = float(neg / pos)` khi `auto_scale_pos_weight=True` ngược lại `1.0`, khởi tạo và fit `self.estimator_ = XGBClassifier(..., scale_pos_weight=self.scale_pos_weight_, eval_metric="logloss")`.
- Trong `build_xgboost_pipeline`: kiểm tra `strategy in XGBOOST_STRATEGIES` và kiểm tra mọi khóa trong `params` nằm trong `XGBOOST_PARAM_DISTRIBUTIONS` (ngược lại báo `ValueError("Unknown XGBoost parameter ...")`), gọi `build_preprocessor(scale_numeric=False)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_xgboost_model.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```powershell
git add -- src/xgboost_model.py tests/test_xgboost_model.py
git commit -m "feat: add fold-weighted XGBoost estimator and pipeline builder" -- src/xgboost_model.py tests/test_xgboost_model.py
```

---

### Task 2: Tinh chỉnh siêu tham số, đánh giá 5-fold trước/sau, lưu mô hình & CLI (`src/xgboost_model.py`)

**Files:**
- Modify: `src/xgboost_model.py`
- Modify: `tests/test_xgboost_model.py`

**Interfaces:**
- Consumes: `src.preprocess.TELCO_COLUMNS`, `src.xgboost_model.FoldWeightedXGBClassifier`, `build_xgboost_pipeline`, `XGBOOST_PARAM_DISTRIBUTIONS`, `XGBOOST_STRATEGIES`
- Produces:
  - `METRICS: tuple[str, ...] = ("average_precision", "roc_auc", "precision", "recall", "f1")`
  - `tune_xgboost(train: pd.DataFrame, *, strategies: tuple[str, ...] = XGBOOST_STRATEGIES, param_distributions: dict[str, list[int | float]] | None = None, n_iter: int = 40, n_splits: int = 5, random_state: int = 42) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]`
  - `evaluate_xgboost_variants(train: pd.DataFrame, tuned_params_by_strategy: dict[str, dict[str, object]], *, n_splits: int = 5, random_state: int = 42) -> pd.DataFrame`
  - `summarize_xgboost_cv(cv_folds: pd.DataFrame) -> pd.DataFrame`
  - `select_overall_best(summary: pd.DataFrame, best_by_strategy: dict[str, dict[str, object]]) -> dict[str, object]`
  - `fit_best_xgboost_pipeline(train: pd.DataFrame, *, strategy: str, params: dict[str, object], random_state: int = 42) -> Pipeline`
  - `main() -> None` (CLI với `--input`, `--results-dir`, `--model-output`, `--n-iter`)

- [ ] **Step 1: Write failing tests for tuning, fold-level evaluation, leakage guard, and model export in `tests/test_xgboost_model.py`**

Thêm 4 test dùng fixture DataFrame Telco giả lập 60 dòng (44 `Churn=0`, 16 `Churn=1`, đủ 20 cột theo `TELCO_COLUMNS[1:]` và có giá trị thiếu `NaN` ở `TotalCharges`):
1. `test_tune_xgboost_returns_candidates_and_best_params_without_mutating_input`: gọi `tune_xgboost(df, n_iter=3, n_splits=3, random_state=42)` với không gian tham số nhỏ (`n_estimators=[5, 10]`, `max_depth=[2, 3]`, ...), kiểm tra `tuning_results` có 6 dòng (`2 strategies × 3`), đủ cột `strategy`, `candidate_id`, `rank_average_precision`, 9 cột tham số và `*_mean`/`*_std` cho 5 độ đo; kiểm tra `df` không bị thay đổi; kiểm tra `best_by_strategy` có đủ khóa `"none"` và `"class_weight"`.
2. `test_tune_xgboost_rejects_invalid_inputs`: kiểm tra thiếu cột, nhãn `Churn=2`, hoặc `n_iter=0` đều báo `ValueError`.
3. `test_evaluate_xgboost_variants_and_summary_use_fold_scale_pos_weight`: dùng `evaluate_xgboost_variants(df, tuned_params_by_strategy, n_splits=3, random_state=42)` kiểm tra trả về đúng 12 dòng (`4 variants × 3 folds`), các variant là `default_none`, `default_class_weight`, `tuned_none`, `tuned_class_weight`; kiểm tra `summarize_xgboost_cv` tính đúng `mean` và `std(ddof=1)`; kiểm tra `scale_pos_weight_` được tính theo từng fold (qua kiểm tra trực tiếp `FoldWeightedXGBClassifier` trên các fold có tỷ lệ khác nhau).
4. `test_fit_best_xgboost_pipeline_exports_plain_xgb_and_joblib_roundtrip`: gọi `fit_best_xgboost_pipeline(df, strategy="class_weight", params={"n_estimators": 10, "max_depth": 2})`, kiểm tra `isinstance(pipe.named_steps["model"], XGBClassifier)` (không phải wrapper), `scale_pos_weight == pytest.approx(44 / 16)`, lưu bằng `joblib.dump` vào `tmp_path / "xgboost_best.joblib"`, đọc lại bằng `joblib.load` và gọi `predict_proba` cho kết quả trùng khớp.

- [ ] **Step 2: Run tests to verify new tests fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_xgboost_model.py -v`
Expected: FAIL with `ImportError: cannot import name 'tune_xgboost'`

- [ ] **Step 3: Implement `tune_xgboost`, `evaluate_xgboost_variants`, `summarize_xgboost_cv`, `select_overall_best`, `fit_best_xgboost_pipeline`, and `main` in `src/xgboost_model.py`**

- Kiểm tra schema `TELCO_COLUMNS[1:]`, nhãn nhị phân `{0, 1}`, số lượng tối thiểu mỗi lớp `>= n_splits`, và `n_iter >= 1`.
- Trong `tune_xgboost`: dùng `StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)`, gọi `RandomizedSearchCV` với `scoring` gồm đủ 5 độ đo (`precision`, `recall`, `f1` dùng `make_scorer(..., pos_label=1, zero_division=0)`), `refit=False`, `n_jobs=1`, `random_state=random_state`. Tính `*_mean` và `*_std` với `ddof=1` trực tiếp từ các cột `split{i}_test_{metric}` trong `cv_results_` để đồng nhất chuẩn thống kê với Gói E và Gói H.
- Trong `evaluate_xgboost_variants`: chạy 4 cấu hình (`default_none`, `default_class_weight`, `tuned_none`, `tuned_class_weight`) trên cùng danh sách `folds` của `StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)` và trả DataFrame kết quả từng fold.
- Trong `select_overall_best`: lọc các dòng `tuned_*` trong bảng tổng hợp và chọn dòng có `average_precision_mean` cao nhất (tie-break theo `f1_mean`, rồi `roc_auc_mean`).
- Trong `fit_best_xgboost_pipeline`: tính `scale_pos_weight = float((y == 0).sum() / (y == 1).sum())` nếu `strategy == "class_weight"` ngược lại `1.0`, gọi `build_xgboost_pipeline(strategy, params=params, random_state=random_state, fold_weighted=False, scale_pos_weight=spw)` và fit trên `(X, y)`.
- Trong `main()`: chạy toàn bộ luồng tuning + đánh giá 4 biến thể + fit mô hình tốt nhất, lưu `xgboost_tuning_results.csv`, `xgboost_cv_folds.csv`, `xgboost_best_params.json` vào `--results-dir` và `xgboost_best.joblib` vào `--model-output`.

- [ ] **Step 4: Run full test suite to verify PASS**

Run: `.\.venv\Scripts\python.exe -m pytest tests/ -v`
Expected: PASS toàn bộ test của `test_preprocess.py`, `test_baseline_models.py`, `test_imbalance.py`, và `test_xgboost_model.py`.

- [ ] **Step 5: Commit**

```powershell
git add -- src/xgboost_model.py tests/test_xgboost_model.py
git commit -m "feat: add XGBoost hyperparameter tuning, CV comparison, and model export" -- src/xgboost_model.py tests/test_xgboost_model.py
```

---

### Task 3: Chạy thực nghiệm Gói G, tạo Notebook chạy sạch & Báo cáo bàn giao

**Files:**
- Create: `reports/results/xgboost_tuning_results.csv`
- Create: `reports/results/xgboost_cv_folds.csv`
- Create: `reports/results/xgboost_best_params.json`
- Create: `reports/figures/05_xgboost_tuning_comparison.png`
- Create: `models/xgboost_best.joblib` *(local artifact, gitignored)*
- Create: `notebooks/05_xgboost_tuning.ipynb`
- Create: `docs/xgboost-tuning.md`

**Interfaces:**
- Consumes: `data/processed/train.csv`, `reports/results/baseline_cv.csv`, `src/xgboost_model.py`
- Produces: Các bảng kết quả CSV/JSON, biểu đồ so sánh, mô hình `models/xgboost_best.joblib`, notebook thực nghiệm đã chạy hoàn chỉnh và tài liệu bàn giao Gói G.

- [ ] **Step 1: Chạy `python -m src.xgboost_model` trên `data/processed/train.csv`**

Run: `.\.venv\Scripts\python.exe -m src.xgboost_model --input data/processed/train.csv --results-dir reports/results --model-output models/xgboost_best.joblib --n-iter 40`
Expected: Thoát mã 0; tạo `reports/results/xgboost_tuning_results.csv` (80 dòng: 2 chiến lược × 40 ứng viên), `reports/results/xgboost_cv_folds.csv` (20 dòng: 4 biến thể × 5 folds), `reports/results/xgboost_best_params.json`, và `models/xgboost_best.joblib`.

- [ ] **Step 2: Kiểm chứng khả năng nạp mô hình & tương thích `shap.TreeExplainer` cho Gói I/J**

Run: `.\.venv\Scripts\python.exe -c "import joblib, pandas as pd, shap; pipe = joblib.load('models/xgboost_best.joblib'); X = pd.read_csv('data/processed/train.csv').drop(columns='Churn').head(5); Xt = pipe.named_steps['preprocessor'].transform(X); vals = shap.TreeExplainer(pipe.named_steps['model']).shap_values(Xt); print('OK', pipe.predict_proba(X).shape, vals.shape)"`
Expected: In ra `OK (5, 2) (5, ...)` không lỗi.

- [ ] **Step 3: Tạo và chạy hoàn chỉnh `notebooks/05_xgboost_tuning.ipynb`**

Tạo `notebooks/05_xgboost_tuning.ipynb` theo đúng bố cục chuẩn của `docs/team_agreement.md` và `notebooks/02_logistic_regression_decision_tree.ipynb`:
1. Tiêu đề, mục tiêu Gói G, nạp `data/processed/train.csv`.
2. Đọc & hiển thị top cấu hình từ `reports/results/xgboost_tuning_results.csv` và tham số tối ưu từ `reports/results/xgboost_best_params.json`.
3. Hiển thị điểm 5-fold (`xgboost_cv_folds.csv`) và bảng tổng hợp so sánh 4 biến thể XGBoost (`default_none`, `default_class_weight`, `tuned_none`, `tuned_class_weight`) cùng 2 baseline từ `reports/results/baseline_cv.csv` (`logistic_regression`, `decision_tree`).
4. Vẽ biểu đồ so sánh `AP (PR-AUC)`, `ROC-AUC`, `F1`, `Recall` trước/sau tinh chỉnh có tiêu đề, nhãn trục, chú giải rõ ràng và lưu ra `reports/figures/05_xgboost_tuning_comparison.png` (`dpi=300`).
5. Kiểm tra nạp `models/xgboost_best.joblib` và tóm tắt nhận xét chính.

Chạy kiểm chứng toàn bộ notebook:
`.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/05_xgboost_tuning.ipynb`
Expected: Thoát mã 0, không có cell nào báo lỗi.

- [ ] **Step 4: Viết báo cáo bàn giao `docs/xgboost-tuning.md`**

Ghi đầy đủ bằng tiếng Việt (đồng bộ phong cách `docs/logistic-regression-decision-tree.md` và `docs/imbalance-handling.md`):
- Thiết kế thực nghiệm, không gian tìm kiếm 9 siêu tham số và cơ chế chống Data Leakage (`FoldWeightedXGBClassifier` tính `scale_pos_weight` theo từng fold).
- Bảng kết quả 5-fold CV (trung bình ± độ lệch chuẩn `ddof=1`) so sánh XGBoost mặc định vs XGBoost sau tinh chỉnh (`none` và `class_weight`) và đối chiếu với Logistic Regression / Decision Tree baseline.
- Bộ siêu tham số tối ưu được chọn, nhận xét trung thực (bao gồm lưu ý phương pháp luận về việc chọn tham số qua CV trên train và giữ nguyên `test.csv` cho Gói I), và lệnh tái lập đầy đủ.

- [ ] **Step 5: Kiểm tra toàn bộ test suite & trạng thái git, sau đó commit**

Run: `.\.venv\Scripts\python.exe -m pytest tests/ -v`
Run: `git status -s`
Expected: Toàn bộ test PASS, `data/processed/test.csv` không đổi, `models/xgboost_best.joblib` không bị track bởi git.

```powershell
git add -- reports/results/xgboost_tuning_results.csv reports/results/xgboost_cv_folds.csv reports/results/xgboost_best_params.json reports/figures/05_xgboost_tuning_comparison.png notebooks/05_xgboost_tuning.ipynb docs/xgboost-tuning.md
git commit -m "docs: add Package G XGBoost tuning results, notebook, and report" -- reports/results/xgboost_tuning_results.csv reports/results/xgboost_cv_folds.csv reports/results/xgboost_best_params.json reports/figures/05_xgboost_tuning_comparison.png notebooks/05_xgboost_tuning.ipynb docs/xgboost-tuning.md
```
