# Remaining Useful Life Estimation via Transformer Encoder Enhanced by a Gated Convolutional Unit

> Đồ án môn **Python cho Khoa học dữ liệu** — Lớp 23TTH, Khoa Toán – Tin học
> Giảng viên: ThS. Hà Văn Thảo

Dự đoán **Thời gian hữu ích còn lại (Remaining Useful Life – RUL)** của động cơ turbofan bằng mô hình lai **GCU-Transformer**, kết hợp Transformer Encoder với Gated Convolutional Unit, trên bộ dữ liệu **NASA C-MAPSS**.

## 👥 Thành viên nhóm

| MSSV | Họ tên |
|---|---|
| 23110049 | Võ Xuân Cường Thịnh |
| 23110131 | Lê Thị Ngọc Anh |

## 📌 Giới thiệu

Dự đoán RUL là nhiệm vụ cốt lõi trong tiên lượng và quản lý sức khỏe thiết bị (PHM — Prognostics and Health Management): ước tính khoảng thời gian từ hiện tại đến khi hệ thống ngừng hoạt động. Dự án này hiện thực lại và phân tích mô hình GCU-Transformer theo bài báo của Mo et al. (2021), trong đó:

- **Gated Convolutional Unit (GCU)** trích xuất đặc trưng cục bộ từ chuỗi tín hiệu cảm biến, thay thế positional embedding truyền thống.
- **Transformer Encoder (Multi-Head Self-Attention)** nắm bắt phụ thuộc dài hạn toàn cục trong chuỗi thời gian.

## 📂 Cấu trúc repo

| File | Mô tả |
|---|---|
| `Final_Pytorch.ipynb` | Notebook chính: EDA, tiền xử lý, kiến trúc mô hình, huấn luyện, đánh giá và ablation study |
| `paper.pdf` | Bài báo tham khảo (Mo et al., 2021) |

## 📊 Dữ liệu: NASA C-MAPSS

Bộ dữ liệu mô phỏng suy thoái động cơ turbofan của NASA Ames, gồm 4 tập con với điều kiện vận hành và chế độ lỗi khác nhau:

| Tập | Điều kiện vận hành | Chế độ lỗi |
|---|---|---|
| FD001 | 1 (đơn) | 1 |
| FD002 | 6 (đa) | 1 |
| FD003 | 1 (đơn) | 2 |
| FD004 | 6 (đa) | 2 |

Mỗi bản ghi gồm ID động cơ, chu kỳ thời gian, 3 thiết lập vận hành và 21 cảm biến.

> 📥 Tải dữ liệu: [NASA Turbofan Engine Degradation Simulation](https://www.nasa.gov/intelligent-systems-division/#turbofan)

## ⚙️ Pipeline

1. **EDA** — phân phối tuổi thọ động cơ, xu hướng cảm biến, phân cụm chế độ vận hành (KMeans cho FD002/FD004).
2. **Tiền xử lý** — chuẩn hóa theo cụm điều kiện vận hành, gán nhãn RUL dạng piecewise-linear (cắt trần), sliding window.
3. **Mô hình** — GCU → Positional Encoding → Transformer Encoder (MHA + FFN) → đầu ra Sigmoid.
4. **Huấn luyện & đánh giá** — Early stopping, so sánh với CNN và LSTM, ablation study.

## 🏆 Kết quả (RMSE, thấp hơn = tốt hơn)

| Method | FD001 | FD002 | FD003 | FD004 | Average |
|---|---|---|---|---|---|
| CNN | 16.309 | 14.881 | 31.585 | 32.646 | 23.855 |
| LSTM | 15.109 | 25.820 | 15.141 | 29.435 | 21.127 |
| **GCU-Transformer** | **12.547** | 16.475 | **11.647** | **15.250** | **13.980** |

**Ablation study** (trên FD002): loại bỏ GCU làm RMSE tăng 16.475 → 17.232; loại bỏ thêm Sigmoid ở lớp đầu ra tăng tiếp lên 17.369 — xác nhận đóng góp của từng thành phần.

## 🚀 Cách chạy

Notebook được thiết kế chạy trên **Google Colab**:

1. Tải bộ dữ liệu C-MAPSS và đưa vào Google Drive tại `MyDrive/CMAPSSData/`.
2. Mở `Final_Pytorch.ipynb` trên Colab, chạy lần lượt các cell (notebook tự mount Drive).

Thư viện chính: `pytorch`, `numpy`, `pandas`, `scikit-learn`, `seaborn`, `matplotlib`, `tqdm`.

## 📚 Tham khảo

- Y. Mo, Q. Wu, X. Li, B. Huang, "Remaining useful life estimation via transformer encoder enhanced by a gated convolutional unit," *Journal of Intelligent Manufacturing*, vol. 32, no. 7, pp. 1997–2006, 2021. [doi:10.1007/s10845-021-01750-x](https://doi.org/10.1007/s10845-021-01750-x)
- [jiaxiang-cheng/PyTorch-Transformer-for-RUL-Prediction](https://github.com/jiaxiang-cheng/PyTorch-Transformer-for-RUL-Prediction)
- [biswajitsahoo1111/rul_codes_open](https://github.com/biswajitsahoo1111/rul_codes_open)
