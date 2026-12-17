# Logistic Regression và Decision Tree cho dự đoán churn

## Dữ liệu và thiết kế thực nghiệm

Hai mô hình được đánh giá trên **5.634 khách hàng** của tập train IBM Telco, gồm **1.495 ca churn (26,54%)** và 19 đặc trưng. Nhãn `Churn = 1` biểu thị khách hàng đã rời dịch vụ. Tập test được giữ riêng cho đánh giá cuối. [Dữ liệu và tiền xử lý](data-understanding-and-preprocessing.md)

| Mô hình | Cấu hình |
|---|---|
| Logistic Regression | `C=1.0`, `solver="lbfgs"`, `max_iter=1000`. Chuẩn hóa ba biến số. |
| Decision Tree | `max_depth=5`, `min_samples_leaf=20`, `random_state=42`. Giữ thang đo gốc của biến số. |

Cả hai là baseline với `class_weight=None` và giữ tỷ lệ churn gốc. Hai pipeline dùng cùng năm fold phân tầng, có xáo trộn với seed 42. Trong mỗi fold, pipeline học trung vị cho biến số, mức thường gặp nhất cho biến phân loại, bộ mã hóa one-hot và tham số chuẩn hóa của Logistic Regression từ phần huấn luyện. Phần validation chỉ được dùng để tính điểm với pipeline đã fit.

## Kết quả kiểm định chéo trên train

Các giá trị là **trung bình ± độ lệch chuẩn mẫu** (`ddof=1`) qua năm fold. Average precision (AP) là chỉ số chính. AP và ROC-AUC dùng điểm dự đoán. Precision, Recall và F1 dùng nhãn dự đoán mặc định cho lớp churn.

| Mô hình | AP | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0,652 ± 0,049 | 0,845 ± 0,019 | 0,663 ± 0,037 | 0,557 ± 0,031 | 0,605 ± 0,030 |
| Decision Tree | 0,615 ± 0,032 | 0,830 ± 0,018 | 0,619 ± 0,036 | 0,540 ± 0,097 | 0,573 ± 0,065 |

Logistic Regression đứng đầu theo AP trung bình, cao hơn Decision Tree khoảng **0,037**. Ở cách dự đoán mặc định, Precision chênh khoảng **4,4 điểm phần trăm**, còn Recall chênh khoảng **1,7 điểm phần trăm**, cùng nghiêng về Logistic Regression. Recall của Decision Tree dao động nhiều hơn giữa các fold. Thứ hạng này mô tả hai baseline trên tập train đã chia.

## Tái lập kết quả

Từ thư mục gốc repo, chạy trong môi trường ảo đã cài các gói và đặt CSV gốc theo [README](../README.md#chuẩn-bị-dữ-liệu-ibm-telco).

```shell
python -m src.preprocess --input data/raw/Telco-Customer-Churn.csv --output-dir data/processed
python -m nbconvert --to notebook --execute notebooks/02_logistic_regression_decision_tree.ipynb --output 02_logistic_regression_decision_tree.executed.ipynb
```

[Notebook nguồn](../notebooks/02_logistic_regression_decision_tree.ipynb) tạo [CSV điểm từng fold](../reports/results/baseline_cv.csv) gồm 10 dòng ở độ chính xác gốc.
