# Bản Cam Kết & Quy Ước Làm Việc Nhóm

**Dự án:** Khai phá dữ liệu khách hàng viễn thông nhằm dự đoán nguy cơ rời bỏ dịch vụ và phân tích các yếu tố ảnh hưởng (`telecom-customer-churn-mining`)  
**Mục đích:** Thống nhất phạm vi, chuẩn kỹ thuật và kỷ luật làm việc giữa các thành viên để đảm bảo project đúng tinh thần **Data Mining**, tái lập được kết quả (reproducible) và tránh xung đột khi làm việc chung trên GitHub.

---

## 1. Phạm vi & Định hướng đề tài

### ✅ Được làm
- Giữ vững cấu trúc **3 lớp nội dung** xuyên suốt project:
  1. Khai phá & phân tích dữ liệu (EDA, thống kê, tìm quy luật churn).
  2. Xây dựng, so sánh và tinh chỉnh mô hình dự đoán (Logistic Regression, Decision Tree, Random Forest, XGBoost).
  3. Diễn giải kết quả bằng SHAP, phân nhóm rủi ro (Low / Medium / High) và đề xuất chiến lược giữ chân khách hàng.
- Sử dụng đúng bộ dữ liệu đã chốt: **IBM Telco Customer Churn** (~7.043 khách hàng, 21 thuộc tính, nhãn `Churn`).
- Chỉ triển khai phần mở rộng (như Association Rule Mining / FP-Growth) **sau khi** pipeline phân loại và diễn giải chính đã hoàn thiện.

### ❌ Không được làm
- Không biến project thành bài tập Machine Learning thuần túy chỉ chạy model rồi chọn thuật toán có `Accuracy` cao nhất.
- Không tuyên bố xây dựng **hệ thống dự báo churn thời gian thực (real-time)** vì dữ liệu sử dụng là dữ liệu bảng tĩnh.
- Không tự ý đổi tên đề tài chính hoặc gắn cứng tên một thuật toán cụ thể (ví dụ: Random Forest, XGBoost) vào tên đề tài.

---

## 2. Chuẩn kỹ thuật & Tính trung thực thực nghiệm

### ✅ Được làm
- Chia tập train/test có **`stratify`** theo biến mục tiêu `Churn` và cố định `random_state` để cả nhóm đối chiếu công bằng.
- Đóng gói tiền xử lý (`Scaler`, `Encoder`) và xử lý mất cân bằng (`SMOTE`) bên trong **`Pipeline`** (`scikit-learn` / `imblearn`) để chỉ fit trên tập train / từng fold cross-validation.
- Đánh giá mô hình toàn diện bằng: **Precision, Recall, F1-score, ROC-AUC, PR-AUC, Confusion Matrix**.
- Thực hiện đủ 3 hướng thực nghiệm có chiều sâu:
  1. So sánh xử lý mất cân bằng: Baseline vs `class_weight='balanced'` vs `SMOTE` (trong CV).
  2. Tối ưu ngưỡng dự đoán (Threshold tuning) thay vì mặc định `0.5`.
  3. Giải thích đóng góp đặc trưng bằng **SHAP**.

### ❌ Không được làm
- **Tuyệt đối không gây Data Leakage:** Không fit `Scaler`, `Encoder`, không điền giá trị thiếu theo thống kê toàn bộ tập dữ liệu, và không chạy `SMOTE` trước khi chia train/test hoặc trên tập validation/test.
- Không dùng `Accuracy` làm thước đo duy nhất để kết luận mô hình tốt nhất.
- Không suy diễn kết quả **SHAP** là **quan hệ nhân quả** (SHAP chỉ giải thích mức đóng góp vào dự đoán của mô hình).
- Không chỉnh sửa, làm đẹp số liệu hoặc giấu các kết quả thực nghiệm thấp hơn kỳ vọng.

---

## 3. Tổ chức Repo, Code & GitHub

### ✅ Được làm
- Tuân thủ đúng cấu trúc thư mục chung:
  - `notebooks/`: Lưu quá trình khám phá, trực quan hóa và thực nghiệm theo đúng thứ tự `01_` $\rightarrow$ `07_`.
  - `src/`: Tách các hàm xử lý dùng chung, sạch và có thể tái sử dụng (`preprocessing.py`, `feature_engineering.py`, `train.py`, `evaluation.py`, `explainability.py`).
  - `reports/figures/` và `reports/results/`: Lưu biểu đồ và bảng tổng hợp kết quả.
- Sử dụng chung môi trường ảo `.venv` và cập nhật `requirements.txt` nếu có thêm thư viện mới (phải thông báo cho cả nhóm).
- Làm việc trên nhánh riêng (`feature/...`, `exp/...`), chạy lại notebook/script sạch sẽ trước khi tạo Pull Request hoặc merge vào nhánh chính.

### ❌ Không được làm
- Không đẩy dữ liệu thô dung lượng lớn, thư mục `.venv/`, file tạm/cache (`.ipynb_checkpoints/`, `__pycache__/`) lên GitHub.
- Không push trực tiếp code thử nghiệm lộn xộn, notebook lỗi hoặc chưa chạy lại từ đầu lên nhánh `main`.
- Không tự ý thay đổi cấu trúc thư mục, tên cột chuẩn hoặc định dạng dữ liệu đầu ra của `src/` khi chưa thống nhất với nhóm.

---

## 4. Kỷ luật làm việc nhóm

### ✅ Được làm
- Minh bạch tiến độ: báo ngay cho nhóm khi gặp lỗi kỹ thuật, lệch kết quả hoặc chậm deadline.
- Ghi rõ nguồn tham khảo (tài liệu, bài báo, code mẫu) vào `docs/references.md`.
- Kiểm tra chéo (cross-check) kết quả mô hình và biểu đồ của thành viên khác trước khi đưa vào báo cáo/slide cuối kỳ.

### ❌ Không được làm
- Không sao chép code/biểu đồ từ nguồn ngoài hoặc dùng AI sinh code đưa vào báo cáo mà **không hiểu bản chất** để giải trình khi bảo vệ.
- Không giữ code cục bộ quá lâu rồi mới gộp sát hạn nộp (gây xung đột code và khó kiểm soát chất lượng).

---

## 5. Quy tắc viết code chi tiết (Coding Standards)

Mục tiêu của bộ quy tắc này là giúp code của tất cả thành viên **dễ đọc, ghép nối khớp nhau, không lỗi khi chạy trên máy khác và tái lập được 100% kết quả**.

### 5.1. Quy ước đặt tên (Naming Conventions — PEP 8)
- **Biến, hàm, tên file Python:** dùng `snake_case`, đặt tên có nghĩa tiếng Anh.
  - *Đúng:* `clean_total_charges()`, `churn_rate`, `X_train`, `y_test`
  - *Sai:* `xuly()`, `df1`, `a`, `CleanData()`
- **Hằng số dùng chung:** dùng `UPPER_CASE`.
  - Ví dụ bắt buộc thống nhất: `RANDOM_STATE = 42`, `TEST_SIZE = 0.2`, `TARGET_COL = "Churn"`.
- **Class (nếu định nghĩa class mới):** dùng `PascalCase` (ví dụ: `ChurnPreprocessor`).
- **Tên file biểu đồ & bảng kết quả:** đánh số hoặc gắn tiền tố theo giai đoạn để dễ đối chiếu.
  - Ví dụ: `reports/figures/03_churn_by_contract.png`, `reports/results/06_model_comparison.csv`.

### 5.2. Tách bạch trách nhiệm giữa `src/` và `notebooks/`
- **Thư mục `src/` (Code tái sử dụng):**
  - Mọi logic xử lý dùng lại nhiều lần phải nằm trong `src/`, chia đúng chức năng:
    - `preprocessing.py`: đọc dữ liệu, chuẩn hóa kiểu dữ liệu (`TotalCharges`), loại bỏ `customerID`, mã hóa nhãn `Churn` (`Yes`/`No` $\rightarrow$ `1`/`0`).
    - `feature_engineering.py`: tạo đặc trưng mới, xây dựng `ColumnTransformer` / `Pipeline`.
    - `train.py`: chạy cross-validation, thử nghiệm `class_weight`/`SMOTE`, tuning siêu tham số, lưu model.
    - `evaluation.py`: tính metrics (`Precision`, `Recall`, `F1`, `ROC-AUC`, `PR-AUC`), tối ưu threshold, vẽ Confusion Matrix / ROC / PR curves.
    - `explainability.py`: tính toán và trực quan hóa SHAP values.
  - **Không** để code chạy thử nghiệm rời rạc hoặc `print()` debug bừa bãi ở cấp module trong `src/` (nếu cần chạy thử file `.py`, bọc trong `if __name__ == "__main__":`).
- **Thư mục `notebooks/` (Thử nghiệm & Trực quan hóa):**
  - Chỉ import hàm từ `src/` để chạy, phân tích số liệu và vẽ biểu đồ; **không** copy-paste cùng một đoạn hàm xử lý dài qua nhiều notebook.
  - Mỗi notebook cần trình bày theo bố cục chuẩn:
    1. Tiêu đề & Mục tiêu notebook (Markdown).
    2. Import thư viện, module từ `src/` và khai báo hằng số (`RANDOM_STATE`, đường dẫn).
    3. Các bước phân tích / thực nghiệm (kèm Markdown giải thích ngắn gọn).
    4. Tóm tắt kết quả / Insights chính rút ra ở cuối notebook.

### 5.3. Quản lý đường dẫn & Khả năng tái lập (Reproducibility)
- **Tuyệt đối không hardcode đường dẫn máy cá nhân** (như `C:\Users\...`, `D:\Bai tap lon...`).
- Luôn dùng đường dẫn tương đối với `pathlib.Path`:
  - Trong `src/`: `PROJECT_ROOT = Path(__file__).resolve().parents[1]`
  - Trong `notebooks/`: `PROJECT_ROOT = Path.cwd().parent` (hoặc kiểm tra nếu chạy từ root).
- **Bảo toàn dữ liệu gốc:** Chỉ đọc từ `data/raw/`, tuyệt đối không ghi đè hoặc sửa trực tiếp file trong `data/raw/`. Dữ liệu sau làm sạch lưu sang `data/processed/`.
- **Cố định `RANDOM_STATE = 42`:** Truyền `random_state=RANDOM_STATE` vào mọi thao tác có tính ngẫu nhiên (`train_test_split`, `StratifiedKFold`, `SMOTE`, `DecisionTreeClassifier`, `RandomForestClassifier`, `XGBClassifier`, `RandomizedSearchCV`).

### 5.4. Chuẩn viết hàm, Type Hints, Docstring & Comment
- **Không làm biến đổi DataFrame gốc ngoài ý muốn:** Luôn dùng `df = df.copy()` ở đầu các hàm tiền xử lý / tạo đặc trưng.
- **Mỗi hàm chỉ làm một việc rõ ràng**, độ dài gọn gàng; tránh viết hàm dài hàng trăm dòng trộn lẫn đọc file, xử lý dữ liệu và vẽ biểu đồ.
- **Sử dụng Type Hints và Docstring** cho tất cả hàm trong `src/` để thành viên khác đọc là dùng được ngay:
  ```python
  def clean_total_charges(df: pd.DataFrame) -> pd.DataFrame:
      """Convert TotalCharges to numeric and handle missing values for zero-tenure rows.

      Args:
          df: Raw telecom customer DataFrame.

      Returns:
          Cleaned DataFrame with numeric TotalCharges.
      """
      df = df.copy()
      # TotalCharges contains whitespace strings when tenure == 0
      df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
      df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
      return df
  ```
- **Comment đúng chỗ:** Comment để giải thích **tại sao (why)** làm như vậy (ví dụ lý do nghiệp vụ hoặc xử lý edge case), không comment kiểu dịch lại code (như `# cộng a với b`).

### 5.5. Quy tắc riêng cho Jupyter Notebook & Biểu đồ
- **Restart & Run All trước khi commit:** Trước khi đẩy notebook lên GitHub, bắt buộc bấm **Restart Kernel and Run All Cells** để đảm bảo toàn bộ notebook chạy mượt từ cell đầu đến cell cuối, không phụ thuộc thứ tự chạy ngầm.
- **Giữ notebook sạch:** Xóa các cell nháp, output quá dài (ví dụ in toàn bộ bảng 7.000 dòng) và không để cell đang báo lỗi.
- **Chuẩn biểu đồ đưa vào báo cáo:**
  - Mọi biểu đồ đều phải có **Title (tiêu đề), X-label, Y-label, Legend (nếu nhiều nhóm)** rõ ràng.
  - Lưu tự động ra `reports/figures/` với độ phân giải rõ nét:
    ```python
    plt.savefig(FIGURES_DIR / "03_churn_by_contract.png", dpi=300, bbox_inches="tight")
    ```

### 5.6. Quy tắc Git Commit
- Chia nhỏ commit theo từng phần việc rõ ràng, dùng tiền tố dễ theo dõi:
  - `setup:` cấu hình repo, môi trường, `requirements.txt`
  - `feat:` thêm hàm/pipeline trong `src/`
  - `eda:` phân tích & biểu đồ trong `notebooks/`
  - `exp:` thử nghiệm mô hình, imbalance, threshold, SHAP
  - `docs:` cập nhật tài liệu, báo cáo, `README.md`
- Kiểm tra `git status` trước khi `git add` để không đưa nhầm file `.csv`, `.pkl`, `.venv/` hoặc file tạm lên GitHub.

---

## 6. Xác nhận thống nhất của các thành viên

| STT | Họ và tên | Vai trò / Phụ trách chính | Xác nhận |
| :--- | :--- | :--- | :---: |
| 1 | *(TV1 – điền tên)* | Trưởng nhóm, quản lý và tích hợp (Gói A, B) | ☐ |
| 2 | Cường (TV2) | Tiền xử lý và mô hình cơ bản (Gói C, E) | ☐ |
| 3 | *(TV3 – điền tên)* | EDA và Random Forest (Gói D, F) | ☐ |
| 4 | *(TV4 – điền tên)* | XGBoost và xử lý mất cân bằng (Gói G, H) | ☐ |
| 5 | *(TV5 – điền tên)* | Đánh giá, diễn giải, ứng dụng (Gói I, J, K) | ☐ |
