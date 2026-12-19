# Kế hoạch triển khai Gói H: Xử lý mất cân bằng dữ liệu trong Pipeline

> **Dành cho agent thực thi:** Bắt buộc dùng skill `superpowers:subagent-driven-development` hoặc `superpowers:executing-plans` để thực hiện từng task theo thứ tự. Dùng checkbox (`- [ ]`) để theo dõi tiến độ.

**Mục tiêu:** Xây dựng module dùng chung (`src/imbalance.py`) không bị Data Leakage cho 3 chiến lược xử lý mất cân bằng (`none`, `class_weight`, `smote`) bên trong Pipeline kiểm định chéo, và xuất bảng so sánh 3 cấu hình (`reports/results/imbalance_comparison.csv`) cho Gói H.

**Kiến trúc:** Tái sử dụng `build_preprocessor(scale_numeric=...)` và `TELCO_COLUMNS` từ `src/preprocess.py`. Đóng gói mô hình trong `sklearn.pipeline.Pipeline` (với `none`, `class_weight`) hoặc `imblearn.pipeline.Pipeline` gắn `SMOTE(random_state=42)` (với `smote`). Với XGBoost ở chế độ `class_weight`, tính `scale_pos_weight = neg / pos` riêng trên từng fold huấn luyện để tránh rò rỉ tỷ lệ lớp. Đánh giá tất cả mô hình trên đúng `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` và 5 độ đo chuẩn như `src/baseline_models.py`.

**Công nghệ sử dụng:** Python 3.12 (`.venv`), `pandas`, `scikit-learn`, `imbalanced-learn`, `xgboost`, `pytest`.

**Đặc tả tham chiếu:** Thiết kế đã chốt (Phương án A: `build_preprocessor` -> `SMOTE` -> `Model` trong `src/imbalance.py`) + `docs/team_agreement.md` + `Kế hoạch phân công và lịch thực hiện.pdf` (Gói H).

## Ràng buộc chung

- Tái sử dụng `TELCO_COLUMNS` và `build_preprocessor` từ `src/preprocess.py`; không sửa `src/preprocess.py` hay `data/processed/test.csv`.
- Cố định `RANDOM_STATE = 42` cho `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `SMOTE(random_state=42)` và toàn bộ mô hình cây/boosting.
- Đánh giá đầy đủ 5 độ đo chuẩn: `average_precision`, `roc_auc`, `precision`, `recall`, `f1`.
- Tuyệt đối không dùng `data/processed/test.csv` trong lúc so sánh cấu hình hoặc tinh chỉnh mô hình.
- Mọi hàm trong `src/` phải có type hints và docstring ngắn gọn; không làm biến đổi DataFrame đầu vào của người gọi.

## Các điểm cần kiểm soát kỹ khi review

- **Rò rỉ dữ liệu ở SMOTE:** `SMOTE` chỉ được phép chạy bên trong fold train của `ImbPipeline`, không bao giờ chạy trên fold validation hay trước khi chia `StratifiedKFold`.
- **Rò rỉ `scale_pos_weight` ở XGBoost:** Khi `strategy="class_weight"`, `scale_pos_weight = neg / pos` phải tính từ `y_train_fold` của từng fold, không tính trên toàn bộ tập train hay tập validation.
- **Tham số không hợp lệ:** Truyền `strategy` hoặc `model_name` không nằm trong danh sách hỗ trợ phải báo `ValueError` ngay.
- **Kiểm tra schema & nhãn:** Truyền thiếu cột, sai thứ tự cột hoặc nhãn `Churn` khác `0`/`1` vào `run_imbalance_cv` phải báo `ValueError`.
- **Pipeline mới hoàn toàn:** Mỗi lần gọi `build_imbalance_pipeline` phải trả về một instance Pipeline mới chưa fit, không dùng chung state giữa các lần gọi.

---

### Task 1: Hàm tạo Pipeline xử lý mất cân bằng (`src/imbalance.py`)

**File liên quan:**
- Tạo mới: `src/imbalance.py`
- Kiểm thử: `tests/test_imbalance.py`

**Giao diện (Interfaces):**
- Đầu vào sử dụng: `src.preprocess.build_preprocessor(*, scale_numeric: bool = False) -> ColumnTransformer`
- Đầu ra cung cấp:
  - `IMBALANCE_STRATEGIES: tuple[str, ...] = ("none", "class_weight", "smote")`
  - `DEFAULT_MODELS: tuple[str, ...] = ("logistic_regression", "decision_tree", "random_forest", "xgboost")`
  - `build_imbalance_pipeline(model_name: str, strategy: str, *, scale_pos_weight: float = 1.0, random_state: int = 42) -> Pipeline | ImbPipeline`

- [ ] **Bước 1: Viết unit test (đang fail) cho `build_imbalance_pipeline` trong `tests/test_imbalance.py`**

```python
import pytest
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.imbalance import IMBALANCE_STRATEGIES, build_imbalance_pipeline


def test_build_imbalance_pipeline_strategies_and_freshness():
    assert IMBALANCE_STRATEGIES == ("none", "class_weight", "smote")

    p_none = build_imbalance_pipeline("logistic_regression", "none")
    p_none_2 = build_imbalance_pipeline("logistic_regression", "none")
    assert isinstance(p_none, Pipeline)
    assert list(p_none.named_steps) == ["preprocessor", "model"]
    assert isinstance(p_none.named_steps["preprocessor"], ColumnTransformer)
    assert p_none.named_steps["model"].class_weight is None
    assert p_none is not p_none_2

    p_cw = build_imbalance_pipeline("random_forest", "class_weight")
    assert p_cw.named_steps["model"].class_weight == "balanced"

    p_xgb = build_imbalance_pipeline("xgboost", "class_weight", scale_pos_weight=2.77)
    assert isinstance(p_xgb.named_steps["model"], XGBClassifier)
    assert p_xgb.named_steps["model"].scale_pos_weight == pytest.approx(2.77)

    p_smote = build_imbalance_pipeline("decision_tree", "smote")
    assert isinstance(p_smote, ImbPipeline)
    assert list(p_smote.named_steps) == ["preprocessor", "sampler", "model"]
    assert isinstance(p_smote.named_steps["sampler"], SMOTE)
    assert p_smote.named_steps["sampler"].random_state == 42


def test_build_imbalance_pipeline_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="strategy"):
        build_imbalance_pipeline("logistic_regression", "oversample")
    with pytest.raises(ValueError, match="model"):
        build_imbalance_pipeline("svm", "none")
```

- [ ] **Bước 2: Chạy test để xác nhận test fail**

Chạy: `.\.venv\Scripts\python.exe -m pytest tests/test_imbalance.py -v`
Kỳ vọng: FAIL với lỗi `ModuleNotFoundError: No module named 'src.imbalance'`

- [ ] **Bước 3: Cài đặt `IMBALANCE_STRATEGIES`, `DEFAULT_MODELS`, và `build_imbalance_pipeline` trong `src/imbalance.py`**

Cài đặt `build_imbalance_pipeline(model_name: str, strategy: str, *, scale_pos_weight: float = 1.0, random_state: int = 42) -> Pipeline | ImbPipeline`:
- Kiểm tra `strategy in IMBALANCE_STRATEGIES` và `model_name in DEFAULT_MODELS`, nếu sai báo `ValueError`.
- Gọi `build_preprocessor(scale_numeric=(model_name == "logistic_regression"))`.
- Gán `class_weight="balanced"` khi `strategy == "class_weight"` cho `logistic_regression`, `decision_tree`, `random_forest`; gán `scale_pos_weight=scale_pos_weight` cho `xgboost` (mặc định `1.0` nếu `strategy != "class_weight"`).
- Dùng `ImbPipeline` với bước `("sampler", SMOTE(random_state=random_state))` khi `strategy == "smote"`, còn lại dùng `Pipeline`.

- [ ] **Bước 4: Chạy lại test để xác nhận PASS**

Chạy: `.\.venv\Scripts\python.exe -m pytest tests/test_imbalance.py -v`
Kỳ vọng: PASS (2 passed)

- [ ] **Bước 5: Commit**

```bash
git add src/imbalance.py tests/test_imbalance.py
git commit -m "feat: add imbalance pipeline builder for Package H"
```

---

### Task 2: Chạy Cross-Validation an toàn & Tổng hợp bảng so sánh (`src/imbalance.py`)

**File liên quan:**
- Sửa: `src/imbalance.py`
- Sửa: `tests/test_imbalance.py`

**Giao diện (Interfaces):**
- Đầu vào sử dụng: `TELCO_COLUMNS` từ `src.preprocess`, `build_imbalance_pipeline` từ Task 1.
- Đầu ra cung cấp:
  - `run_imbalance_cv(train: pd.DataFrame, models: tuple[str, ...] = DEFAULT_MODELS, strategies: tuple[str, ...] = IMBALANCE_STRATEGIES, n_splits: int = 5, random_state: int = 42) -> pd.DataFrame`
  - `summarize_imbalance_cv(cv_results: pd.DataFrame) -> pd.DataFrame`
  - CLI `main()` xuất `reports/results/imbalance_comparison.csv` và `reports/results/imbalance_cv_folds.csv`.

- [ ] **Bước 1: Viết các test kiểm chứng `run_imbalance_cv`, `summarize_imbalance_cv` và chống Data Leakage trong `tests/test_imbalance.py`**

Thêm 4 test vào `tests/test_imbalance.py`:
1. `test_run_imbalance_cv_returns_expected_schema_and_folds`: tạo DataFrame giả lập 60 dòng theo schema Telco (44 `Churn=0`, 16 `Churn=1`), gọi `run_imbalance_cv(df, models=("logistic_regression", "xgboost"), strategies=("none", "class_weight", "smote"), n_splits=3)`, kiểm tra trả về đúng 18 dòng với các cột `["model", "strategy", "fold", "average_precision", "roc_auc", "precision", "recall", "f1"]`, giá trị hợp lệ trong `[0, 1]`.
2. `test_run_imbalance_cv_computes_scale_pos_weight_per_fold`: dùng `monkeypatch` theo dõi tham số `scale_pos_weight` truyền vào `build_imbalance_pipeline` khi chạy `xgboost` + `class_weight`, xác nhận khớp đúng `neg_fold / pos_fold` của từng fold train.
3. `test_run_imbalance_cv_rejects_bad_schema_and_labels`: thiếu cột hoặc `Churn=2` phải báo `ValueError`.
4. `test_summarize_imbalance_cv_aggregates_mean_and_std`: kiểm tra `summarize_imbalance_cv` gom đúng theo `(model, strategy)` với các cột `*_mean` và `*_std` (`ddof=1`).

- [ ] **Bước 2: Chạy test để xác nhận test mới fail**

Chạy: `.\.venv\Scripts\python.exe -m pytest tests/test_imbalance.py -v`
Kỳ vọng: FAIL với lỗi `ImportError: cannot import name 'run_imbalance_cv'`

- [ ] **Bước 3: Cài đặt `run_imbalance_cv`, `summarize_imbalance_cv` và `main` trong `src/imbalance.py`**

- Kiểm tra thứ tự cột của `train` (`TELCO_COLUMNS[1:]`) và giá trị nhị phân `{0, 1}` của `Churn`.
- Dùng `StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)`.
- Với từng cặp `(model_name, strategy)` và từng fold `(train_idx, val_idx)`:
  - Tính `scale_pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())` từ `y_tr` khi `model_name == "xgboost" and strategy == "class_weight"`.
  - Tạo pipeline mới bằng `build_imbalance_pipeline(...)`, fit trên `(X_tr, y_tr)`, chấm điểm trên `(X_val, y_val)` cho đủ 5 độ đo (`average_precision`, `roc_auc`, `precision`, `recall`, `f1`).
- Cài đặt `summarize_imbalance_cv(cv_results: pd.DataFrame) -> pd.DataFrame` nhóm theo `["model", "strategy"]` tính `mean` và `std(ddof=1)`.
- Cài đặt CLI `main()` nhận `--input` (mặc định `data/processed/train.csv`) và `--output-dir` (mặc định `reports/results`), lưu `imbalance_cv_folds.csv` và `imbalance_comparison.csv`.

- [ ] **Bước 4: Chạy toàn bộ test suite để xác nhận PASS**

Chạy: `.\.venv\Scripts\python.exe -m pytest tests/ -v`
Kỳ vọng: PASS toàn bộ test cũ và mới.

- [ ] **Bước 5: Commit**

```bash
git add src/imbalance.py tests/test_imbalance.py
git commit -m "feat: add fold-safe imbalance CV runner and comparison summary"
```

---

### Task 3: Chạy thực nghiệm tạo bảng so sánh & Viết báo cáo Gói H

**File liên quan:**
- Tạo mới: `reports/results/imbalance_cv_folds.csv`
- Tạo mới: `reports/results/imbalance_comparison.csv`
- Tạo mới: `docs/imbalance-handling.md`

**Giao diện (Interfaces):**
- Đầu vào sử dụng: `data/processed/train.csv`, lệnh `python -m src.imbalance` từ Task 2.
- Đầu ra cung cấp: Bảng kết quả so sánh CSV và mục báo cáo tiếng Việt cho Gói H.

- [ ] **Bước 1: Chạy `src.imbalance` trên `data/processed/train.csv`**

Chạy: `.\.venv\Scripts\python.exe -m src.imbalance --input data/processed/train.csv --output-dir reports/results`
Kỳ vọng: Thoát mã 0, tạo `reports/results/imbalance_cv_folds.csv` (60 dòng: 4 mô hình × 3 cấu hình × 5 folds) và `reports/results/imbalance_comparison.csv` (12 dòng).

- [ ] **Bước 2: Viết `docs/imbalance-handling.md`**

Tóm tắt thiết kế thực nghiệm (cùng 5 fold phân tầng, `random_state=42`, không Data Leakage), mô tả 3 cấu hình (`none`, `class_weight`/`scale_pos_weight`, `smote`), và đưa bảng kết quả so sánh thực tế từ `reports/results/imbalance_comparison.csv` (trình bày tiếng Việt đồng bộ với `docs/logistic-regression-decision-tree.md`).

- [ ] **Bước 3: Kiểm tra lại toàn bộ test và trạng thái Git**

Chạy: `.\.venv\Scripts\python.exe -m pytest tests/ -v`
Kỳ vọng: Toàn bộ test PASS, `data/processed/test.csv` không bị chỉnh sửa.

- [ ] **Bước 4: Commit**

```bash
git add reports/results/imbalance_cv_folds.csv reports/results/imbalance_comparison.csv docs/imbalance-handling.md
git commit -m "docs: add Package H imbalance comparison results and report"
```
