# AdaBoost Experiments

## 1. Giới thiệu

Dự án thực nghiệm thuật toán **AdaBoost (Adaptive Boosting)** trong Machine Learning, tập trung vào việc cài đặt, đánh giá và so sánh hiệu suất của các phiên bản AdaBoost.

## 2. Hướng dẫn cài đặt môi trường

README này hướng dẫn cài đặt môi trường và chạy lại các thí nghiệm trên thiết bị khác.

### 2.1. Yêu cầu hệ thống

- Python 3
- Git
- PowerShell (Windows)
- Kết nối Internet để cài đặt thư viện và tải dữ liệu khi cần thiết.

### 2.2. Tải mã nguồn

Clone repository từ GitHub:

```bash
git clone <repository-url>
cd AdaBoost
```

Thay `<repository-url>` bằng đường dẫn GitHub của dự án.

### 2.3. Tạo môi trường ảo

Mở PowerShell tại thư mục gốc của dự án.

Tạo môi trường ảo:

```powershell
py -m venv .venv
```

Kích hoạt môi trường:

```powershell
.\.venv\Scripts\Activate.ps1
```

Sau khi kích hoạt thành công, terminal sẽ hiển thị tiền tố `(.venv)`.

### 2.4. Cài đặt Dependencies

Nâng cấp pip:

```powershell
python -m pip install --upgrade pip
```

Cài đặt các thư viện cần thiết:

```powershell
python -m pip install -r requirements.txt
```

## 3. Hướng dẫn chạy Experiments

**Lưu ý:** Tất cả các lệnh phải được thực hiện tại thư mục gốc `AdaBoost/` sau khi kích hoạt môi trường ảo.

### Experiment 1: Compare Algorithms

So sánh hiệu suất giữa Simple và Standard AdaBoost

Chạy:

```powershell
python -m experiments.1_compare_algorithms
```

### Experiment 2: Dataset Scaling

Đánh giá ảnh hưởng của kích thước tập dữ liệu đến hiệu suất của các thuật toán AdaBoost.

Chạy:

```powershell
python -m experiments.2_dataset_scaling
```

### Experiment 3: Number of Estimators

Khảo sát ảnh hưởng của số lượng weak learners (`n_estimators`).

Chạy:

```powershell
python -m experiments.3_n_estimators
```

### Experiment 4: Learning Rate

Khảo sát ảnh hưởng của `learning_rate` đối với Standard AdaBoost.

Chạy:

```powershell
python -m experiments.4_learning_rates
```

## 4. Kết quả thực nghiệm

Sau khi chạy các experiments, kết quả được lưu trong thư mục:

```text
results/
├── metrics/
│   ├── model_comparison.csv
│   ├── dataset_scaling.csv
│   ├── n_estimators.csv
│   └── learning_rate.csv
│
└── figures/
    ├── model_comparison.png
    ├── dataset_scaling.png
    ├── accuracy_vs_estimators.png
    └── accuracy_vs_learning_rate.png
```

## 5. Báo cáo

Báo cáo chi tiết được lưu tại:

`reports/report.md`
