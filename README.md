# telecom-customer-churn-mining

Dự án Data Mining về dự đoán và phân tích nguy cơ khách hàng viễn thông rời bỏ dịch vụ.

## Chuẩn bị dữ liệu IBM Telco

**Cả nhóm dùng chung hai tệp CSV dưới đây.** Khi tải riêng, lưu cả hai tệp vào `data/processed/` trong repo. Nếu đã checkout nhánh `CuongLe`, hai tệp nằm sẵn ở thư mục này.

| Tệp tải | Số khách hàng | Ca churn | Mục đích |
|---|---:|---:|---|
| [train.csv](https://raw.githubusercontent.com/DucNguyen22-HP/telecom-customer-churn-mining/397bee9483eb08682ae256203b2bb8720a6ad384/data/processed/train.csv) | 5.634 | 1.495 | Huấn luyện, kiểm định chéo và chọn cấu hình |
| [test.csv](https://raw.githubusercontent.com/DucNguyen22-HP/telecom-customer-churn-mining/397bee9483eb08682ae256203b2bb8720a6ad384/data/processed/test.csv) | 1.409 | 374 | Đánh giá cuối sau khi chốt mô hình |

Hai link tải trỏ đến cùng commit dữ liệu `397bee9` để mọi thành viên dùng đúng phiên bản đã chốt.

### Tái tạo từ dữ liệu gốc

Tải [CSV gốc từ IBM](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) và lưu thành `data/raw/Telco-Customer-Churn.csv`. Từ thư mục gốc của repo, tạo môi trường ảo và chạy lệnh sau trong PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.preprocess --input data/raw/Telco-Customer-Churn.csv --output-dir data/processed
```

Lệnh tạo `data/processed/train.csv` và `data/processed/test.csv`. Mỗi tệp có 19 đặc trưng và cột nhãn `Churn` ở cuối (`0` là ở lại, `1` là rời bỏ). Tập train có 5.634 dòng và tập test có 1.409 dòng. Xem [sổ tay khảo sát dữ liệu](notebooks/01_data_understanding.ipynb) và [phần Dữ liệu và tiền xử lý](docs/data-understanding-and-preprocessing.md) để biết số liệu và quy tắc làm sạch.

## Dùng trong mô hình

Tách `Churn` khỏi tập train. Đặt bộ biến đổi trong cùng pipeline với mô hình để scikit-learn chỉ fit các bước điền thiếu, mã hóa và chuẩn hóa trên phần huấn luyện của mỗi fold. Bật `scale_numeric=True` cho Logistic Regression.

```python
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from src.preprocess import build_preprocessor

train = pd.read_csv("data/processed/train.csv")
X_train = train.drop(columns="Churn")
y_train = train["Churn"]

model = make_pipeline(
    build_preprocessor(scale_numeric=True),
    LogisticRegression(max_iter=1000),
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="average_precision")
print(f"Average precision (CV): {scores.mean():.3f}")
```

Giữ tập test cho lần đánh giá cuối. Khi đó, đọc `test.csv` và tách `X_test`, `y_test` theo cùng cách. Sau khi chọn cấu hình bằng kiểm định chéo, fit pipeline trên toàn bộ train rồi dùng pipeline đã fit để dự đoán trên test.

## Xử lý mất cân bằng ở gói H

Hai CSV giữ tỷ lệ churn ban đầu để dùng chung cho các thí nghiệm baseline, trọng số lớp và SMOTENC. Với SMOTENC, gói H đặt bước lấy mẫu **trước one-hot**, khi các biến phân loại như `Contract` và `SeniorCitizen` còn được xác định là biến phân loại. Pipeline chỉ lấy mẫu ở phần huấn luyện của từng fold và giữ nguyên phân bố của validation và test. [Hướng dẫn SMOTENC của imbalanced-learn](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html)
