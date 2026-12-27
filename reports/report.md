# BÁO CÁO THỰC NGHIỆM THUẬT TOÁN ADABOOST TRONG MACHINE LEARNING

## 1. Introduction — Giới thiệu

### 1.1. Problem statement — Đặt vấn đề

Phân loại nhị phân là bài toán dự đoán một trong hai nhãn từ các đặc trưng đầu vào. Một bộ phân loại đơn giản, chẳng hạn **Decision Stump**, chỉ sử dụng một đặc trưng và một ngưỡng để phân chia dữ liệu. Mô hình này dễ hiểu và dễ triển khai, nhưng thường chưa đủ linh hoạt để mô tả những quan hệ phức tạp.

**Boosting** giải quyết hạn chế trên bằng cách kết hợp nhiều bộ học yếu (weak learners) thành một bộ phân loại tổng hợp. **AdaBoost (Adaptive Boosting)** huấn luyện các bộ học yếu theo trình tự, điều chỉnh trọng số mẫu để các vòng sau chú ý nhiều hơn đến các điểm bị phân loại sai. Trong quá trình học, chúng ta mới chỉ học được về phiên bản đơn giản của AdaBoost, và trên thực tế, cách AdaBoost hoạt động phức tạp hơn nhiều.

Bài thực nghiệm đặt ra ba câu hỏi: (i) các phiên bản AdaBoost khác nhau thế nào về chất lượng dự đoán và thời gian chạy; (ii) hiệu suất thay đổi ra sao khi tăng số mẫu huấn luyện; (iii) số lượng bộ học yếu và learning rate tác động thế nào đến kết quả?

### 1.2. Objectives — Mục tiêu

- Cài đặt **Decision Stump** có hỗ trợ trọng số mẫu.
- Cài đặt **Simplified AdaBoost** theo thuật toán trong bài giảng.
- Cài đặt **Standard AdaBoost** cho phân loại nhị phân, dùng sai số có trọng số và hệ số đóng góp của từng stump.
- Đánh giá accuracy, F1-score, thời gian huấn luyện và thời gian dự đoán.
- Khảo sát ảnh hưởng của kích thước tập huấn luyện, số lượng estimators và learning rate.

**Phạm vi thực nghiệm:** Phân loại nhị phân với nhãn `0` và `1`. Các kết luận về hiệu năng chỉ được rút ra sau khi thu thập số liệu thực nghiệm.

## 2. Theoretical Background — Cơ sở lý thuyết

### 2.1. Decision Stumps

Decision Stump là cây quyết định có **một phép chia**, xác định bởi đặc trưng `j`, ngưỡng `θ` và nhãn dự đoán ở hai phía của ngưỡng. Với đầu vào `x`, quy tắc dự đoán có dạng:

$$
h(x)=\begin{cases}
c_L, & x_j\leq\theta,\\
c_R, & x_j>\theta.
\end{cases}
$$

Trong đó `c_L, c_R ∈ {0,1}`. Thuật toán xem xét các đặc trưng, vị trí chia hợp lệ và cả hai hướng gán nhãn `(0,1)` hoặc `(1,0)`.

Với tập huấn luyện $\{(x_i,y_i)\}_{i=1}^{n}$ và trọng số không âm $w_i$ được chuẩn hóa sao cho $\sum_i w_i=1$, **sai số phân loại có trọng số** là:

$$
\epsilon(h)=\sum_{i=1}^{n} w_i\,\mathbf{1}[h(x_i)\ne y_i].
$$

Một stump tốt nhất theo tiêu chí này là stump có $\epsilon(h)$ nhỏ nhất. Trọng số cho phép cùng một dữ liệu nhưng ở các vòng boosting khác nhau tạo ra những phép chia khác nhau [1, tr. 23].

### 2.2. Ensemble Learning

**Ensemble Learning** kết hợp dự đoán của nhiều mô hình thành một dự đoán cuối cùng. Cụ thể đối với **AdaBoost**, mô hình sử dụng các weak learners đơn giản, điển hình là Decision Stump như trên. Mỗi vòng học nhận phân phối trọng số mới trên các mẫu. Khác biệt quan trọng giữa hai phiên bản được khảo sát là **quy tắc cập nhật trọng số** và **cách tổng hợp dự đoán**.

### 2.3. Simplified AdaBoost

Với $n$ mẫu và số vòng lặp $T$:

1. Khởi tạo $w_i^{(1)}=1/n$ cho mọi mẫu.
2. Ở vòng $t$, huấn luyện stump $h_t$ để tối thiểu hóa sai số có trọng số hiện tại.
3. Nhân đôi trọng số của các mẫu bị $h_t$ phân loại sai:

$$
\widetilde w_i^{(t+1)}=w_i^{(t)}\times
\begin{cases}2,&h_t(x_i)\ne y_i,\\1,&h_t(x_i)=y_i.\end{cases}
$$

4. Chuẩn hóa:

$$
w_i^{(t+1)}=\frac{\widetilde w_i^{(t+1)}}{\sum_k\widetilde w_k^{(t+1)}}.
$$

5. Dự đoán bằng **bỏ phiếu đa số** của $T$ stump. Trong cài đặt dự kiến, nếu số phiếu bằng nhau, chọn lớp `0`.

Phiên bản này trực quan vì mỗi vòng tăng sự chú ý vào những mẫu khó, nhưng **không gán hệ số đóng góp riêng** cho stump dựa trên sai số của stump đó.

### 2.4. Standard AdaBoost

Phiên bản Standard AdaBoost trong dự án sử dụng công thức AdaBoost nhị phân với nhãn được đổi từ `{0,1}` sang `{-1,+1}` để tính toán. Ở vòng $t$, sai số của stump là:

$$
\epsilon_t=\sum_i w_i^{(t)}\mathbf{1}[h_t(x_i)\ne y_i].
$$

Hệ số của stump:

$$
\alpha_t=\frac{\eta}{2}\ln\left(\frac{1-\epsilon_t}{\epsilon_t}\right),
$$

trong đó $\eta$ là learning rate. Trọng số mẫu được cập nhật theo:

$$
\widetilde w_i^{(t+1)}=w_i^{(t)}\exp\left(-\alpha_t y_i' h_t'(x_i)\right),
\qquad
w_i^{(t+1)}=\frac{\widetilde w_i^{(t+1)}}{\sum_k\widetilde w_k^{(t+1)}}.
$$

Ở đây $y_i'$ và $h_t'(x_i)$ thuộc `{-1,+1}`. Dự đoán cuối cùng dựa trên dấu của tổng có trọng số:

$$
H(x)=\operatorname{sign}\left(\sum_{t=1}^{T}\alpha_t h_t'(x)\right).
$$

Trong cài đặt nhị phân của dự án, tổng bằng `0` được quy về lớp `0`. Cần xử lý các trường hợp sai số bằng `0` (dừng sớm) và sai số không tốt hơn ngẫu nhiên (không tiếp tục với stump đó). Learning rate điều chỉnh mức đóng góp của từng stump; số vòng thực tế có thể nhỏ hơn `n_estimators` nếu dừng sớm.

**So sánh nguyên lý:** Simplified AdaBoost nhân đôi trọng số mẫu sai và bỏ phiếu đều; Standard AdaBoost dùng cập nhật phụ thuộc $\epsilon_t$ và bỏ phiếu theo $\alpha_t$.

## 3. Project architecture — Kiến trúc dự án

Mã nguồn được chia thành các thành phần độc lập:

```text
AdaBoost/
├── src/
│   ├── models/
│   │   ├── decision_stump.py
│   │   ├── simple_ada.py
│   │   ├── standard_ada.py
│   │   └── sklearn_ada.py
│   ├── data/load_data.py
│   └── evaluation/
│       ├── metrics.py
│       └── visualization.py
├── experiments/
│   ├── 02_compare_algorithms.py
│   ├── 03_dataset_scaling.py
│   ├── 04_n_estimators.py
│   └── 05_learning_rates.py
├── results/
│   ├── metrics/
│   └── figures/
├── reports/report.md
├── requirements.txt
└── README.md
```

- `src/models/`: Định nghĩa các thuật toán cho Decision Stump, Simple và Standard AdaBoost`.
- `src/data/`: Tải và chuẩn bị dữ liệu, tạo tập train/test.
- `src/evaluation/metrics.py`: Huấn luyện, đo thời gian, metrics và lưu các metrics đó dưới dạng CSV.
- `src/evaluation/visualization.py`: Tạo biểu đồ từ dữ liệu kết quả.
- `experiments/`: Định nghĩa các cấu hình thí nghiệm, gọi mô hình và đánh giá.
- `results/`: Lưu số liệu và hình ảnh để phục vụ phân tích, báo cáo.

## 4. Experimental Setup — Thiết kế thực nghiệm

### 4.1. Datasets — Tập dữ liệu

**Covertype:** Bộ dữ liệu gồm **581.012 mẫu và 54 đặc trưng**, với nhãn gốc mô tả 7 loại lớp phủ rừng [3]. Để phù hợp với thuật toán tự cài đặt dạng nhị phân, dự án chuyển nhãn thành:

$$
y'=\begin{cases}1,&\text{cover type}=1,\\0,&\text{các cover type khác}.\end{cases}
$$

Covertype được dùng xuyên suốt 4 thí nghiệm. Ngoài thí nghiệm 2 đối chiếu mô hình với tập dữ liệu tăng dần, các thí nghiệm khác được thực hiện với tập training và tập test cố định.

### 4.2. Hardware and software — Phần cứng và phần mềm

**Môi trường phần mềm:**

- Ngôn ngữ: Python 3.
- Thư viện: NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn và Pytest.
- Công cụ chạy: terminal/PowerShell tại thư mục gốc của dự án; môi trường ảo `.venv`.
- Hệ điều hành: Windows, theo môi trường phát triển hiện tại.

**Thông tin máy chạy thực nghiệm:**

| Thành phần   | Cấu hình thực tế                                    |
| ------------ | --------------------------------------------------- |
| CPU          | `AMD Ryzen 7 5800H with Radeon Graphics (3.20 GHz)` |
| RAM          | `16.0 GB (13.9 GB khả dụng)`                        |
| Hệ điều hành | `Windows 11`                                        |
| Python       | `Python 3.14.4`                                     |

### 4.3. Evaluation metrics — Chỉ số đánh giá

Gọi `TP`, `TN`, `FP`, `FN` lần lượt là số dự đoán dương đúng, âm đúng, dương sai và âm sai.

**Accuracy: Bao nhiêu phần trăm dự đoán là đúng**

$$
\mathrm{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}.
$$

**Precision: Bao nhiêu phần trăm dự đoán đúng thực sự là đúng**

$$
\mathrm{Precision}=\frac{TP}{TP+FP}.
$$

**Recall: Bao nhiêu phần trăm dự đoán chính xác**

$$
\mathrm{Recall}=\frac{TP}{TP+FN}.
$$

**F1-Score: Cân bằng giữa Precision và Recall**

$$
F_1=2\frac{\mathrm{Precision}\cdot\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}.
$$

Các chỉ số precision, recall và F1 được tính cho **lớp dương `1`**; khi mẫu số bằng `0`, quy trình đánh giá dự kiến sử dụng `zero_division=0`.

**Training time:** khoảng thời gian thực thi `fit()` đo bằng `time.perf_counter()`. **Prediction time:** khoảng thời gian thực thi `predict()` trên tập test. Đơn vị là giây. Thời gian tải dữ liệu và vẽ biểu đồ không được tính vào hai đại lượng này.

Mỗi bản ghi kết quả nên bao gồm tên mô hình, bộ dữ liệu, kích thước train, số estimators, learning rate (nếu áp dụng), seed, các metric và thời gian. Kết quả được lưu trong `results/metrics/`; biểu đồ trong `results/figures/`.

### 4.4. Experimental methodology — Phương pháp thực nghiệm

**Nguyên tắc chung:**

- Các mô hình trong cùng một thí nghiệm sử dụng **cùng tập train và test**.
- Khởi tạo mô hình mới cho từng cấu hình để không mang trạng thái từ lần huấn luyện trước.
- Giữ seed cố định khi chia dữ liệu và chọn mẫu; ghi rõ seed trong báo cáo.
- Không sửa số liệu đo được; mọi biểu đồ phải dựa trên CSV thực tế.

**Experiment 1 — Model comparison:** Huấn luyện `SimpleAdaBoost`, `StandardAdaBoost` với `n_estimators=50`. So sánh accuracy, F1 và thời gian chạy.

**Experiment 2 — Dataset scaling:** Thay đổi số mẫu train lần lượt tăng dần. So sánh ba mô hình ở `n_estimators=50`. Để tránh khác biệt do cách chọn mẫu, tạo các tập con lồng nhau và cố gắng giữ tỷ lệ lớp tương đương.

**Experiment 3 — Number of estimators:** Chỉ so sánh `SimpleAdaBoost` và `StandardAdaBoost`. Thử nghiệm với `n_estimators` tăng dần.

**Experiment 4 — Learning rate:** Chỉ khảo sát `StandardAdaBoost` vì Simplified AdaBoost không có tham số learning rate. Giữ `n_estimators=50`, thử với `learning_rate` tăng dần.

## 5. Results and Discussion — Kết quả và thảo luận

### 5.1. Model comparison — So sánh hai thuật toán

![So sánh mô hình](../results/figures/model_comparison.png)

_Hình 5.1. So sánh Accuracy, F1-score, thời gian huấn luyện và dự đoán giữa Standard AdaBoost và Simple AdaBoost._

| Chỉ số          | Standard AdaBoost | Simple AdaBoost |
| --------------- | ----------------: | --------------: |
| Accuracy        |            0.7890 |          0.7020 |
| F1-score        |            0.7094 |          0.3843 |
| Training time   |            1.20 s |          1.17 s |
| Prediction time |          0.0011 s |        0.0007 s |

Standard AdaBoost đạt accuracy cao hơn Simple AdaBoost **8,70 điểm phần trăm** và F1-score cao hơn **0.3251**.

Chênh lệch F1-score lớn hơn đáng kể so với accuracy cho thấy hai thuật toán có sự khác biệt rõ rệt trong khả năng nhận diện lớp dương. Về thời gian thực thi, hai thuật toán có chi phí huấn luyện gần tương đương. Standard AdaBoost mất khoảng 0,03 giây nhiều hơn nhưng đạt chất lượng phân loại cao hơn đáng kể.

#### 5.1.1. Phân tích Confusion Matrix

**Simple AdaBoost**

![](../results/figures/confusion_matrix_simple_adaboost.png)

_Hình 5.2. Confusion Matrix của Simple AdaBoost._

Kết quả:

| Thành phần          | Số lượng |
| ------------------- | -------: |
| True Negative (TN)  |     1218 |
| False Positive (FP) |       53 |
| False Negative (FN) |      543 |
| True Positive (TP)  |      186 |

Simple AdaBoost nhận diện đúng **95,83% các mẫu thuộc lớp 0**, nhưng chỉ nhận diện đúng **25,51% các mẫu thuộc lớp 1**. Đáng chú ý, mô hình phân loại sai 543 trong tổng số 729 mẫu thuộc lớp 1. Điều này cho thấy Simple AdaBoost có xu hướng dự đoán lớp 0 nhiều hơn, dẫn đến số lượng False Negative rất lớn. Mặc dù mô hình đạt accuracy 70,20%, khả năng nhận diện lớp dương tương đối thấp khiến F1-score chỉ đạt 0.3843.

**Standard AdaBoost**

![](../results/figures/confusion_matrix_standard_adaboost.png)

_Hình 5.3. Confusion Matrix của Standard AdaBoost._

Kết quả:

| Thành phần          | Số lượng |
| ------------------- | -------: |
| True Negative (TN)  |     1063 |
| False Positive (FP) |      208 |
| False Negative (FN) |      214 |
| True Positive (TP)  |      515 |

Standard AdaBoost nhận diện đúng **83,63% các mẫu thuộc lớp 0** và **70,64% các mẫu thuộc lớp 1**.

So với Simple AdaBoost:

- True Positive tăng từ 186 lên 515.
- False Negative giảm từ 543 xuống 214.
- False Positive tăng từ 53 lên 208.
- True Negative giảm từ 1218 xuống 1063.

Như vậy, Standard AdaBoost đánh đổi một phần khả năng nhận diện lớp 0 để cải thiện đáng kể khả năng nhận diện lớp 1. Đây là nguyên nhân trực tiếp giải thích sự cải thiện F1-score từ 0.3843 lên 0.7094.

### 5.2. Dataset scaling — Ảnh hưởng của kích thước dữ liệu

![Khả năng mở rộng theo kích thước dữ liệu](../results/figures/dataset_scaling.png)

_Hình 5.2. Training time, test F1-score và accuracy theo số lượng mẫu huấn luyện._

Các kích thước được thể hiện trên đồ thị: **1.000, 5.000, 10.000, 20.000, 50.000 và 100.000 mẫu**.

- **Training time:** Tăng theo kích thước dữ liệu, từ khoảng **0,2 giây** ở 1.000 mẫu lên gần **15 giây** ở 100.000 mẫu. Hai đường thời gian gần như trùng nhau ở phần lớn kích thước. Đây là bằng chứng thực nghiệm rằng chi phí huấn luyện tăng đáng kể khi mở rộng tập dữ liệu, cụ thể theo chiều tăng cấp số mũ.

- **Test F1-score:** Standard AdaBoost duy trì khoảng **0,64–0,67**, trong khi Simple AdaBoost chủ yếu quanh **0,39–0,40**, ngoại trừ một điểm khoảng **0,45** tại 10.000 mẫu. Khoảng cách giữa hai mô hình vẫn tồn tại ở các kích thước khảo sát.
- **Accuracy:** Standard AdaBoost gần **0,75**, còn Simple AdaBoost gần **0,69–0,70**. Các đường gần như nằm ngang, cho thấy tăng số mẫu trong phạm vi này **không tạo ra cải thiện rõ rệt** về accuracy.

Kết quả gợi ý rằng, trong cấu hình hiện tại, thêm dữ liệu làm tăng thời gian huấn luyện mạnh hơn mức cải thiện chất lượng dự đoán. Điều này không chứng minh rằng thêm dữ liệu nói chung là vô ích: kết quả còn phụ thuộc lớn vào dữ liệu sử dụng, cách chia dữ liệu, đặc trưng, độ mất cân bằng lớp, số estimators và tham số mô hình.

### 5.3. Number of estimators — Ảnh hưởng của số lượng weak learners

![](../results/figures/n_estimators_comparison.png)

_Hình 5.3. Accuracy và F1-score khi thay đổi n_estimators từ 10 đến 500._

Các giá trị khảo sát: **10, 25, 50, 100, 200, 500**.

Đối với Standard AdaBoost, Accuracy tăng từ khoảng 0,76 tại 10 estimators lên gần 0,80 khi số estimators đạt 100. Tương tự, F1-score tăng từ khoảng 0,69 lên khoảng 0,72 và sau đó gần như ổn định. Kết quả cho thấy việc tăng số lượng weak learners giúp cải thiện chất lượng phân loại trong giai đoạn đầu. Tuy nhiên, sau khoảng 100 estimators, mức cải thiện trở nên không đáng kể.
Điều này cho thấy hiệu quả của việc bổ sung weak learners có xu hướng giảm dần.

Simple AdaBoost có hành vi khác biệt đáng kể. Tại 10 estimators, accuracy đạt khoảng 0,70 và F1-score khoảng 0,38. Khi tăng lên 25 estimators, cả hai chỉ số Accuracy và F1-score đều tăng mạnh (0,77 và 0,69). Tuy nhiên, khi tăng lên 50 estimators, accuracy giảm xuống khoảng 0,70 và F1-score giảm xuống khoảng 0,38. Các chỉ số sau đó gần như không cải thiện khi tăng số lượng estimators lên 100, 200 và 500. Để giải thích sự thay đổi này, thực nghiệm phân tích Confusion Matrix tại 25 estimators đối với Simple AdaBoost.

#### 5.3.3. Confusion Matrix tại 25 estimators

**Simple AdaBoost**

![](../results/figures/confusion_matrix_simple_adaboost_25_estimators.png)

_Hình 5.4. Confusion Matrix của Simple AdaBoost tại 25 estimators._

| Thành phần     | Số lượng |
| -------------- | -------: |
| True Negative  |     1026 |
| False Positive |      245 |
| False Negative |      207 |
| True Positive  |      522 |

Tại 25 estimators, Simple AdaBoost nhận diện đúng:

- 80,72% các mẫu thuộc lớp 0.
- 71,60% các mẫu thuộc lớp 1.

So với cấu hình 50 estimators, mô hình nhận diện đúng nhiều hơn **336 mẫu thuộc lớp 1**. Đồng thời, số False Negative giảm từ 543 xuống 207. Đây là yếu tố quan trọng giải thích vì sao F1-score tại 25 estimators cao hơn đáng kể.

Khi ta so sánh Confusion Matrix của Simple AdaBoost tại 25 và 50 estimators:

| Chỉ số         | 25 estimators | 50 estimators |
| -------------- | ------------: | ------------: |
| True Negative  |          1026 |          1218 |
| False Positive |           245 |            53 |
| False Negative |           207 |           543 |
| True Positive  |           522 |           186 |
| Recall lớp 1   |        71,60% |        25,51% |

- True Negative tăng 192 mẫu.
- False Positive giảm 192 mẫu.
- False Negative tăng 336 mẫu.
- True Positive giảm 336 mẫu.

Điều này cho thấy mô hình trở nên thiên về dự đoán lớp 0. Mặc dù khả năng nhận diện lớp 0 được cải thiện, khả năng nhận diện lớp 1 giảm mạnh, dẫn đến F1-score suy giảm.

#### 5.3.5. Nhận xét

Kết quả thực nghiệm cho thấy tăng số lượng estimators không phải lúc nào cũng cải thiện chất lượng phân loại. Standard AdaBoost thể hiện xu hướng cải thiện và ổn định hơn khi tăng số lượng weak learners. Trong khi đó, Simple AdaBoost có sự thay đổi đáng kể giữa 25 và 50 estimators. Confusion Matrix cho thấy sự suy giảm này chủ yếu liên quan đến việc số lượng False Negative tăng mạnh. Do đó, **số lượng weak learners cần được lựa chọn dựa trên kết quả đánh giá thực nghiệm**, thay vì mặc định rằng sử dụng nhiều estimators hơn sẽ tạo ra mô hình tốt hơn.

### 5.4. Learning rate — Ảnh hưởng của tốc độ học

![Ảnh hưởng learning rate](../results/figures/learning_rate_comparison.png)

_Hình 5.4. Accuracy và F1-score của Standard AdaBoost theo learning rate._

Thí nghiệm khảo sát các giá trị **0.01, 0.05, 0.10, 0.20, 0.50, 0.75 và 1.00**, chỉ áp dụng cho Standard AdaBoost.

- Accuracy tăng từ khoảng **0,75** ở learning rate `0.01` lên gần **0,78–0,79** khi learning rate đạt `0.50–1.00`.
- F1-score tăng từ khoảng **0,68** lên khoảng **0,70–0,71**, sau đó gần như ổn định.
- Trong phạm vi khảo sát, learning rate cao hơn có xu hướng cải thiện kết quả đến một ngưỡng rồi đạt mức bão hòa; **không thấy sự suy giảm rõ rệt** tại `1.00`.

Kết quả này chỉ áp dụng cho **cấu hình n_estimators cố định và tập dữ liệu đang sử dụng**. Không nên suy rộng rằng learning rate `1.0` luôn là lựa chọn tối ưu. Để chọn tham số khách quan, cần đánh giá trên validation set hoặc cross-validation, thay vì chọn theo test set.

### 5.5. Comparison with lecture material — Đối chiếu với bài giảng

| Khía cạnh         | Simplified AdaBoost theo bài giảng | Standard AdaBoost trong dự án                        |
| ----------------- | ---------------------------------- | ---------------------------------------------------- |
| Weak learner      | Decision Stump                     | Decision Stump                                       |
| Trọng số ban đầu  | Đồng đều, $1/n$                    | Đồng đều, $1/n$                                      |
| Cập nhật trọng số | Nhân đôi mẫu sai rồi chuẩn hóa     | Cập nhật theo hàm mũ với $\alpha_t$ phụ thuộc sai số |
| Kết hợp dự đoán   | Đa số phiếu, mỗi stump ngang nhau  | Tổng phiếu có trọng số $\alpha_t$                    |
| Learning rate     | Không có tham số riêng             | Có tham số $\eta$                                    |

**Đối chiếu thực nghiệm:** Standard AdaBoost vượt Simple AdaBoost về accuracy và F1-score ở biểu đồ so sánh mô hình và trong phần lớn các cấu hình của hai thí nghiệm thay đổi dữ liệu/số estimators. Điều này **phù hợp với giả thuyết** rằng cách cập nhật và bỏ phiếu linh hoạt hơn có thể cải thiện phân loại. Tuy nhiên, kết quả quan sát **không chứng minh riêng** cơ chế nào tạo ra chênh lệch, vì cần thêm thí nghiệm loại trừ từng thành phần (ablation).

## 6. Conclusion — Kết luận

Bài thực nghiệm đã triển khai và đánh giá hai phiên bản của thuật toán AdaBoost trên bài toán phân loại nhị phân sử dụng bộ dữ liệu Covertype:

- **Simple AdaBoost:** Phiên bản đơn giản theo nội dung bài giảng Multiplicative Weights.
- **Standard AdaBoost:** Phiên bản sử dụng cập nhật trọng số theo sai số của weak learner và kết hợp dự đoán bằng bỏ phiếu có trọng số.

Các thí nghiệm tập trung đánh giá ảnh hưởng của kích thước dữ liệu, số lượng weak learners và learning rate đến chất lượng dự đoán cũng như thời gian thực thi.

### 6.1. Kết quả chính

**Thứ nhất, Standard AdaBoost đạt chất lượng phân loại tốt hơn Simple AdaBoost.**

Trong thí nghiệm so sánh trực tiếp, Standard AdaBoost đạt accuracy 0.7890 và F1-score 0.7094, cao hơn Simple AdaBoost với accuracy 0.7020 và F1-score 0.3843. Phân tích Confusion Matrix cho thấy Standard AdaBoost nhận diện đúng 515 trong tổng số 729 mẫu thuộc lớp 1, trong khi Simple AdaBoost chỉ nhận diện đúng 186 mẫu. Điều này cho thấy Standard AdaBoost có khả năng nhận diện lớp dương tốt hơn đáng kể trong cấu hình thử nghiệm.

**Thứ hai, kích thước dữ liệu ảnh hưởng rõ rệt đến thời gian huấn luyện.**

Khi số lượng mẫu huấn luyện tăng từ 1.000 lên 100.000, thời gian huấn luyện tăng đáng kể. Tuy nhiên, accuracy và F1-score không cải thiện tương ứng với mức tăng của kích thước dữ liệu. Điều này cho thấy cần cân nhắc giữa chi phí tính toán và lợi ích dự đoán khi mở rộng tập dữ liệu.

**Thứ ba, số lượng weak learners ảnh hưởng khác nhau đến hai phiên bản AdaBoost.**

Standard AdaBoost cải thiện chất lượng phân loại khi tăng số lượng estimators và có xu hướng ổn định sau khoảng 100 estimators. Ngược lại, Simple AdaBoost đạt kết quả tương đối tốt tại 25 estimators nhưng suy giảm đáng kể khi tăng lên 50 estimators. Confusion Matrix cho thấy số False Negative của Simple AdaBoost tăng từ 207 lên 543, khiến Recall lớp 1 giảm từ 71,60% xuống 25,51%. Kết quả này minh họa rằng việc bổ sung weak learners không bảo đảm cải thiện chất lượng mô hình.

**Thứ tư, learning rate có ảnh hưởng đến hiệu suất của Standard AdaBoost.**

Khi tăng learning rate từ 0.01 lên khoảng 0.5–1.0, accuracy và F1-score có xu hướng cải thiện nhẹ trước khi gần như ổn định. Điều này cho thấy learning rate cần được lựa chọn phù hợp với số lượng estimators và đặc điểm dữ liệu.

### 6.2. Đánh giá tổng quát

Kết quả thực nghiệm cho thấy Standard AdaBoost có khả năng duy trì chất lượng phân loại tốt hơn và ổn định hơn Simple AdaBoost trong các cấu hình được khảo sát. Đặc biệt, phân tích Confusion Matrix cho thấy sự khác biệt về hiệu suất không chỉ nằm ở accuracy mà còn ở khả năng nhận diện lớp dương. Simple AdaBoost có xu hướng tạo ra nhiều False Negative trong một số cấu hình, dẫn đến F1-score thấp mặc dù accuracy vẫn ở mức tương đối cao. Kết quả này phù hợp với giả thuyết rằng việc sử dụng trọng số phụ thuộc sai số và bỏ phiếu có trọng số có thể giúp AdaBoost kết hợp các weak learners hiệu quả hơn. Tuy nhiên, các thí nghiệm hiện tại chưa đủ để xác định riêng mức đóng góp của từng cơ chế.

### 6.3. Kết luận cuối cùng

Nhìn chung, bài thực nghiệm cho thấy **Standard AdaBoost là lựa chọn hiệu quả hơn Simple AdaBoost trong các cấu hình đã khảo sát**, đặc biệt khi đánh giá khả năng nhận diện lớp dương. Trong khi đó, Simple AdaBoost vẫn có giá trị trong việc minh họa nguyên lý boosting và cơ chế điều chỉnh trọng số mẫu được giới thiệu trong bài giảng.

Việc kết hợp đánh giá Accuracy, F1-score và Confusion Matrix giúp cung cấp góc nhìn đầy đủ hơn về chất lượng phân loại, đồng thời cho thấy tầm quan trọng của việc lựa chọn số lượng weak learners và các hyperparameters phù hợp.

## 7. References — Tài liệu tham khảo

1. Robert Sedgewick và Kevin Wayne, _Multiplicative Weights_, tài liệu bài giảng **99MultiplicativeWeights.pdf**, về pseudocode cho AdaBoost đơn giản.
2. https://www.geeksforgeeks.org/machine-learning/implementing-the-adaboost-algorithm-from-scratch/, về tham khảo code cách implement Standard AdaBoost.
3. Scikit-learn, _Breast Cancer Wisconsin dataset_, `sklearn.datasets.load_breast_cancer`: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
4. Scikit-learn, _Covertype dataset_, `sklearn.datasets.fetch_covtype`: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_covtype.html
5. Scikit-learn, _AdaBoostClassifier API reference_: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html
