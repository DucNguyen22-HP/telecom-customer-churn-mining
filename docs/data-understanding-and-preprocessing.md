# Dữ liệu và tiền xử lý

## Nguồn và phạm vi dữ liệu

Nghiên cứu sử dụng bản CSV 21 cột của IBM Telco Customer Churn. Mỗi dòng đại diện cho một khách hàng của nhà mạng hư cấu trong bộ dữ liệu mẫu. Nhãn `Churn` ghi nhận khách hàng có rời dịch vụ trong tháng gần nhất hay không. Các đặc trưng mô tả khách hàng, thời gian sử dụng, hợp đồng, dịch vụ đăng ký, phương thức thanh toán và chi phí. [CSV của IBM](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv), [mô tả dữ liệu của IBM](https://community.ibm.com/community/user/blogs/steven-macko/2019/07/11/telco-customer-churn-1113)

## Kiểm tra và làm sạch

[Notebook khảo sát dữ liệu](../notebooks/01_data_understanding.ipynb) ghi nhận **7.043 khách hàng**, trong đó **1.869** rời dịch vụ (**26,54%**) và **5.174** ở lại. Dữ liệu gốc có **11 ô trống** trong `TotalCharges`, không có dòng trùng hoàn toàn và không có `customerID` lặp.

`TotalCharges` được chuyển sang số và các ô trống được giữ dưới dạng giá trị thiếu, nên sau bước làm sạch vẫn còn 7.043 khách hàng. Các mức phân loại có ý nghĩa như `No internet service` được giữ nguyên. Nhãn `Churn` được mã hóa `No = 0` và `Yes = 1`. `customerID` được dùng để kiểm tra bản ghi và tạo thứ tự ổn định trước khi chia. Cột này được loại khỏi đầu vào mô hình vì nó chỉ nhận diện từng khách hàng.

## Chia dữ liệu và tái lập kết quả

Dữ liệu được sắp xếp theo `customerID` trước khi chia phân tầng theo nhãn `Churn`, với tỷ lệ **80/20** và `random_state=42`.

| Tập dữ liệu | Số dòng | Số cột | Số ca churn | Tỷ lệ churn | Ô thiếu ở `TotalCharges` |
|---|---:|---:|---:|---:|---:|
| Train | 5.634 | 20 | 1.495 | 26,54% | 10 |
| Test | 1.409 | 20 | 374 | 26,54% | 1 |

Từ thư mục gốc repo, đặt CSV theo [hướng dẫn cài đặt](../README.md#chuẩn-bị-dữ-liệu-ibm-telco) rồi chạy lệnh dưới đây trong môi trường đã cài phụ thuộc. Kết quả kiểm chứng dùng Python **3.13.2**, pandas **3.1.2** và scikit-learn **1.9.1**.

```shell
python -m src.preprocess --input data/raw/Telco-Customer-Churn.csv --output-dir data/processed
```

## Biến đổi đặc trưng trong mô hình

Pipeline điền giá trị thiếu bằng trung vị cho `tenure`, `MonthlyCharges`, `TotalCharges`. Logistic Regression dùng thêm chuẩn hóa các cột này. Với các cột phân loại, kể cả `SeniorCitizen`, pipeline điền mức thường gặp nhất rồi mã hóa one-hot. Mức chưa gặp ở validation hoặc test không tạo thêm cột.

Các bước học tham số chỉ fit trên phần huấn luyện của từng fold trong kiểm định chéo. Tập test giữ nguyên phân bố lớp đến lần đánh giá cuối. Nếu thử SMOTENC ở gói H, bước lấy mẫu chỉ chạy trên phần huấn luyện và diễn ra trước one-hot.

## Giới hạn của dữ liệu

CSV cung cấp một ảnh chụp theo khách hàng của một nhà mạng hư cấu. Phép chia ngẫu nhiên đo kết quả trên các khách hàng được giữ lại trong cùng bộ mẫu. Để đánh giá khả năng cảnh báo sớm cho giai đoạn tương lai hoặc áp dụng ở nhà mạng khác, cần dữ liệu kiểm chứng với mốc quan sát và ghi nhận churn tương ứng.
