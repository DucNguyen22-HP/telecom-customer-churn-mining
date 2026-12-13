Mình nghĩ việc nhóm chốt Telecom Customer Churn là một lựa chọn khá hợp lý. Tuy nhiên, bây giờ có một việc quan trọng: chúng ta cần định hình lại đề tài sao cho nó không chỉ dừng ở mức dùng Machine Learning dự đoán khách hàng rời bỏ dịch vụ, mà phải thể hiện được đúng tinh thần của một project môn Data Mining.
Mình đã đối chiếu với cách đặt tên của các nhóm khác trong ảnh. Có một đặc điểm chung:
Nêu rõ đối tượng hoặc nguồn dữ liệu được khai phá.
Nêu phương pháp hoặc kỹ thuật chính.
Nêu mục đích ứng dụng cuối cùng.
Tên không quá dài, nhưng đủ để người đọc hiểu nhóm sẽ thực hiện những gì.
Ví dụ:
Khai phá dữ liệu đánh giá phim MovieLens bằng FP-Growth và xây dựng hệ khuyến nghị.
Phát hiện bất thường trong luồng dữ liệu thời gian thực bằng Kafka và Spark Streaming.
Phân tích giỏ hàng siêu thị: Dùng FP-Growth để tìm các sản phẩm hay được mua cùng nhau.
Với đề tài của nhóm mình, mình đề xuất đi theo cấu trúc tương tự.
1. Định hình chính xác đề tài của nhóm
Trước tiên, hãy xác định bài toán mà nhóm thực sự muốn giải quyết.
Bối cảnh: Các doanh nghiệp viễn thông phải đối mặt với tình trạng khách hàng ngừng sử dụng dịch vụ. Việc thu hút khách hàng mới thường tốn kém, vì vậy phát hiện sớm những khách hàng có nguy cơ rời bỏ có ý nghĩa trong việc xây dựng chiến lược giữ chân khách hàng.
Bài toán Data Mining: Khai thác dữ liệu khách hàng để tìm ra những đặc điểm và quy luật liên quan đến hành vi rời bỏ dịch vụ, xây dựng mô hình dự đoán nguy cơ churn và phân tích các yếu tố ảnh hưởng đến dự đoán.
Như vậy, project có ba lớp nội dung:
01
Khai phá và phân tích dữ liệu
Phát hiện các đặc điểm, xu hướng và mối liên hệ giữa hành vi khách hàng với tình trạng rời bỏ dịch vụ.
EDA · Statistical Analysis · Feature Engineering
02
Xây dựng mô hình dự đoán
Huấn luyện và so sánh các thuật toán phân loại để xác định khách hàng có nguy cơ churn.
Logistic Regression · Decision Tree · Random Forest · XGBoost
03
Diễn giải và đề xuất ứng dụng
Xác định yếu tố ảnh hưởng, phân nhóm nguy cơ và đề xuất chiến lược giữ chân khách hàng.
SHAP · Risk Segmentation · Retention Strategy
Đây là điểm mình muốn nhóm giữ xuyên suốt: không chỉ dự đoán ai sẽ rời bỏ, mà còn tìm hiểu tại sao và doanh nghiệp có thể làm gì với kết quả đó.
2. Đề xuất tên đề tài chuyên nghiệp
Mình đưa ra 5 phương án, mỗi phương án có một sắc thái khác nhau.
Phương án mình khuyên chọn
Phương án 1 – Cân bằng nhất
Khai phá dữ liệu khách hàng viễn thông nhằm dự đoán nguy cơ rời bỏ dịch vụ và phân tích các yếu tố ảnh hưởng
English: Telecom Customer Data Mining for Churn Prediction and Factor Analysis
Bao quát cả khai phá dữ liệu, dự đoán và phân tích.
Không giới hạn project vào một thuật toán cụ thể.
Phản ánh đúng những gì nhóm dự định thực hiện.
Phương án 2 – Nhấn mạnh Machine Learning
Ứng dụng các thuật toán học máy trong dự đoán khách hàng rời bỏ dịch vụ viễn thông
English: Machine Learning Approaches for Telecom Customer Churn Prediction
Ngắn gọn, chuyên nghiệp.
Phù hợp nếu trọng tâm chính là so sánh mô hình.
Tuy nhiên, chưa thể hiện rõ phần khai phá và diễn giải dữ liệu.
Phương án 3 – Nhấn mạnh quy trình Data Mining
Phân tích và khai phá dữ liệu khách hàng viễn thông phục vụ dự đoán hành vi rời bỏ dịch vụ
English: Telecom Customer Data Analysis and Mining for Churn Prediction
Thể hiện rõ tính chất môn học.
Có tính học thuật và bao quát.
Ít nhấn mạnh việc đánh giá, so sánh các mô hình.
Phương án 4 – Nhấn mạnh ứng dụng doanh nghiệp
Dự đoán và phân tích hành vi rời bỏ dịch vụ của khách hàng viễn thông nhằm hỗ trợ chiến lược giữ chân khách hàng
English: Telecom Customer Churn Prediction and Analysis for Customer Retention
Có tính ứng dụng thực tế rõ.
Thể hiện được đầu ra phục vụ doanh nghiệp.
Tên hơi dài và chưa nêu rõ phương pháp khai phá.
Phương án 5 – Nhấn mạnh so sánh mô hình
So sánh các mô hình khai phá dữ liệu trong dự đoán khách hàng rời bỏ dịch vụ viễn thông và phân tích các yếu tố tác động
English: Comparative Data Mining Models for Telecom Customer Churn Prediction and Factor Analysis
Phù hợp nếu nhóm dành nhiều thời gian cho thực nghiệm.
Nêu rõ hoạt động nghiên cứu chính.
Hơi thiên về so sánh thuật toán hơn là sản phẩm ứng dụng.
Lựa chọn của mình: Phương án 1.
Lý do là tên này có cấu trúc gần nhất với những đề tài khác trong lớp, nhưng vẫn đủ rộng để nhóm triển khai EDA, mô hình phân loại, xử lý mất cân bằng, SHAP và phân nhóm khách hàng.
Một điểm nữa: mình không khuyên đưa tên thuật toán như Random Forest hay XGBoost vào tên đề tài chính. Các thuật toán có thể thay đổi trong quá trình thực nghiệm, còn tên đề tài nên phản ánh bài toán nghiên cứu xuyên suốt.
3. Đi sâu vào nội dung thực hiện để tên đề tài không bị lệch với project
Đây là phần quan trọng nhất. Mình đề xuất nhóm thống nhất phạm vi công việc như sau.
3.1. Dữ liệu sử dụng
Onyebuchi The Analyst Portfolio
IBM Telco Customer Churn
Nguồn dữ liệu tham khảo phổ biến cho bài toán churn viễn thông.
Khoảng 7.043 khách hàng.
21 thuộc tính.
Nhãn mục tiêu: Churn (Yes/No).
Tỷ lệ khách hàng churn khoảng 26,5%.
Dataset trên Kaggle · IBM GitHub
Các nhóm biến chính:
Nhóm
Ví dụ
Thông tin khách hàng
Gender, SeniorCitizen, Partner
Dịch vụ sử dụng
InternetService, OnlineSecurity, TechSupport
Thời gian sử dụng
Tenure
Hợp đồng
Contract, PaperlessBilling
Thanh toán
PaymentMethod, MonthlyCharges, TotalCharges
Nhãn dự đoán
Churn

Lưu ý: Đây là dữ liệu mẫu dạng bảng, không phải dữ liệu giao dịch thực tế được cập nhật liên tục. Vì vậy, nhóm nên định vị sản phẩm là mô hình phân tích và dự đoán trên dữ liệu khách hàng, không nên tuyên bố xây dựng hệ thống dự báo churn thời gian thực.
3.2. Quy trình khai phá dữ liệu
Mình đề xuất chia thành 6 giai đoạn.
Quy trình thực hiện project
Data Understanding & Preprocessing
Kiểm tra dữ liệu thiếu, dữ liệu trùng.
Xử lý TotalCharges.
Loại bỏ customerID.
Mã hóa biến phân loại và chuẩn hóa biến số khi cần.
Exploratory Data Analysis
Phân tích tỷ lệ churn.
Tìm hiểu churn theo loại hợp đồng, thời gian sử dụng, phương thức thanh toán.
Trực quan hóa sự khác biệt giữa hai nhóm khách hàng.
Feature Engineering & Data Preparation
Tạo đặc trưng phù hợp.
Chia train/test có stratify.
Xây dựng pipeline tránh data leakage.
Model Building
Logistic Regression.
Decision Tree.
Random Forest.
XGBoost.
So sánh và tinh chỉnh các mô hình.
Model Evaluation & Interpretation
Precision, Recall, F1-score.
ROC-AUC, PR-AUC.
Confusion Matrix.
SHAP để phân tích yếu tố ảnh hưởng đến dự đoán.
Customer Risk Analysis & Application
Phân loại nhóm nguy cơ thấp, trung bình, cao.
Xác định đặc điểm từng nhóm.
Đề xuất chiến lược giữ chân khách hàng.
3.3. Những nội dung nên tập trung để project có chiều sâu
Mình không muốn nhóm chỉ chạy 4 mô hình rồi chọn mô hình có Accuracy cao nhất. Có ba hướng thực nghiệm đáng đầu tư:
Thứ nhất: Xử lý dữ liệu mất cân bằng.
So sánh ba trường hợp:
Không xử lý mất cân bằng.
Sử dụng class_weight='balanced'.
Sử dụng SMOTE trên tập train trong quá trình cross-validation.
Câu hỏi: Việc xử lý mất cân bằng có giúp phát hiện nhiều khách hàng churn hơn hay không? Đổi lại, Precision có giảm không?
Thứ hai: Tối ưu ngưỡng dự đoán.
Không mặc định threshold = 0,5. Nhóm có thể thử các ngưỡng khác nhau để tìm điểm cân bằng giữa việc phát hiện khách hàng có nguy cơ churn và việc cảnh báo nhầm.
Thứ ba: Giải thích kết quả bằng SHAP.
Ví dụ, mô hình dự đoán khách hàng có nguy cơ rời bỏ cao. Nhóm cần tìm hiểu những đặc trưng nào đóng góp vào kết quả đó, thay vì chỉ đưa ra một con số xác suất.
Lưu ý: SHAP giải thích đóng góp vào dự đoán của mô hình, không chứng minh quan hệ nhân quả.
Một điểm mình đề xuất cân nhắc thêm: nếu muốn thể hiện rõ chất Data Mining và có sự liên hệ với FP-Growth mà các nhóm khác đang làm, nhóm có thể bổ sung Association Rule Mining để tìm những tổ hợp đặc điểm thường xuất hiện ở khách hàng churn. Tuy nhiên, đây nên là phần mở rộng sau khi pipeline phân loại đã hoàn thiện, không phải nội dung bắt buộc.
4. Đặt tên GitHub Repository
Mình nghĩ tên repository nên sử dụng tiếng Anh, ngắn gọn, không dấu, chữ thường và phân cách bằng dấu gạch ngang.
Tên repo nên thể hiện ba yếu tố:
Đối tượng: Telecom Customer.
Bài toán: Churn Prediction.
Phương pháp/định hướng: Data Mining.
Mình đề xuất:
Tên repository
Nhận xét
telecom-customer-churn-mining
Khuyên dùng
Ngắn gọn, bao quát đúng project
telecom-churn-prediction
Đơn giản, dễ nhớ, thiên về dự đoán
telecom-customer-churn-analysis
Nhấn mạnh phân tích khách hàng
customer-churn-data-mining
Nhấn mạnh môn Data Mining
telecom-churn-analytics
Mang phong cách một project phân tích dữ liệu

Repository mình khuyên dùng
telecom-customer-churn-mining
Python
Data Mining
Machine Learning
Sao chép tên repository
Tên này không khóa project vào một thuật toán nhất định. Nếu sau này nhóm bổ sung Association Rules, SHAP hoặc một mô hình mới thì vẫn phù hợp.
5. Cấu trúc GitHub Repository đề xuất
Mình cũng khuyên nhóm tổ chức repo ngay từ đầu, tránh tình trạng mỗi thành viên đẩy notebook và file dữ liệu lên một cách thiếu thống nhất.
telecom-customer-churn-mining/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training.ipynb
│   ├── 06_model_evaluation.ipynb
│   └── 07_model_interpretation.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluation.py
│   └── explainability.py
│
├── models/
│
├── reports/
│   ├── figures/
│   └── results/
│
└── docs/
    ├── proposal.md
    └── references.md
Một số lưu ý:
Không nên đưa dữ liệu thô dung lượng lớn lên GitHub nếu không cần thiết. README có thể hướng dẫn tải dataset.
notebooks/ lưu quá trình thực nghiệm.
src/ lưu các hàm xử lý có thể tái sử dụng.
reports/ lưu biểu đồ, bảng kết quả.
models/ lưu mô hình đã huấn luyện nếu dung lượng phù hợp.
6. Nội dung README giới thiệu dự án
Đây là phần mô tả tiếng Anh có thể đặt ngay đầu repository:
Telecom Customer Churn Mining
A Data Mining project focused on analyzing telecom customer behavior and predicting customer churn using machine learning techniques.
Project Overview
Customer churn is a significant challenge for telecommunications companies. Identifying customers who are likely to discontinue their services can help businesses develop more effective customer retention strategies.
This project aims to explore customer data, identify patterns associated with churn, compare machine learning models, and interpret the key factors contributing to churn predictions.
Objectives
Explore and analyze telecom customer data.
Identify behavioral patterns and characteristics associated with customer churn.
Develop and compare machine learning classification models.
Evaluate the impact of class imbalance handling techniques.
Interpret model predictions and identify important churn-related features.
Segment customers based on predicted churn risk and propose retention strategies.
Dataset
IBM Telco Customer Churn Dataset
The dataset contains approximately 7,043 customer records with demographic, service subscription, account, and billing information.
Target variable: Churn (Yes/No).
Technologies
Python
Pandas, NumPy
Matplotlib, Seaborn
Scikit-learn
Imbalanced-learn (SMOTE)
XGBoost
SHAP
Methodology
Data Understanding and Preprocessing
Exploratory Data Analysis (EDA)
Feature Engineering
Machine Learning Model Development
Model Evaluation and Comparison
Model Interpretation
Customer Risk Analysis and Retention Recommendations
Expected Outcomes
Comparative evaluation of churn prediction models.
Identification of important factors associated with customer churn.
Analysis of model performance under different class imbalance handling strategies.
Customer risk segmentation and actionable retention recommendations.
7. Kết luận và phương án chốt cho nhóm
Mình đề xuất nhóm thống nhất ba thông tin chính thức sau:
TÊN ĐỀ TÀI TIẾNG VIỆT
Khai phá dữ liệu khách hàng viễn thông nhằm dự đoán nguy cơ rời bỏ dịch vụ và phân tích các yếu tố ảnh hưởng
Sao chép tên đề tài
TÊN TIẾNG ANH
Telecom Customer Data Mining for Churn Prediction and Factor Analysis
Sao chép tên tiếng Anh
GITHUB REPOSITORY
telecom-customer-churn-mining
Sao chép tên repo
DATASET
IBM Telco Customer Churn
Khoảng 7.043 bản ghi khách hàng, 21 thuộc tính.
Một lời khuyên cuối cùng: Mình muốn nhóm giữ được sự cân bằng giữa ba phần: khai phá dữ liệu, xây dựng mô hình và phân tích kết quả. Đừng để project biến thành một bài Machine Learning chỉ tập trung vào việc tìm mô hình có điểm số cao nhất.
Điểm đáng giá nhất của đề tài này sẽ là khả năng chuyển hóa dữ liệu khách hàng thành những hiểu biết có thể sử dụng được: nhận diện nhóm khách hàng có nguy cơ rời bỏ, hiểu đặc điểm của họ và đưa ra đề xuất giữ chân có căn cứ.
Đó cũng chính là điều giúp project có nội dung đủ sâu để thể hiện năng lực Data Mining, thay vì chỉ là một bài tập phân loại dữ liệu thông thường.

