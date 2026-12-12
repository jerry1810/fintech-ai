# DebtGuard AI – Web MVP (AIC 2026 – Vòng 2)

Web 1 trang dự đoán nguy cơ mất khả năng thanh toán và cảnh báo sớm cho cá nhân, theo cơ chế **đánh giá 2 lớp**:
- **Lớp 1 – Học máy:** XGBoost (ràng buộc đơn điệu theo nghiệp vụ) + hiệu chỉnh xác suất isotonic, huấn luyện trên *Give Me Some Credit* (Kaggle, 2011). Biến: DTI, số lần trễ hạn 24 tháng, tuổi, số người phụ thuộc, % hạn mức thẻ (3 biến cuối tùy chọn, trống → trung vị).
- **Lớp 2 – Luật tài chính (giả định của nhóm):** Đỏ nếu dòng tiền dư ≤ 0 hoặc DTI > 50%; Vàng nếu dòng tiền dư < 10% thu nhập hoặc DTI 35–50%.
- **Mức cuối = mức cao hơn của 2 lớp.**

## Cấu trúc
| File | Vai trò |
|---|---|
| `app.py` | Giao diện Streamlit 3 khối (Nhập – Kết quả – Hành động) |
| `debtguard_core.py` | Chỉ số, luật, kết hợp 2 lớp, khuyến nghị, Google Calendar, .ics |
| `train_model.py` | Làm sạch, huấn luyện LR/RF/XGBoost, hiệu chỉnh, chọn ngưỡng |
| `model.pkl`, `config.json` | Mô hình và cấu hình (ngưỡng, trung vị, chỉ số Test) |
| `metrics.csv`, `metrics_all.csv`, `reliability.csv` | Bảng kết quả cho đề án |

## Chạy local
```bash
pip install -r requirements.txt   # Python 3.13
streamlit run app.py
```
Mở thẳng hồ sơ mẫu: `?hoso=an-toan`, `?hoso=trung-binh`, `?hoso=15tr`.

## Dữ liệu và huấn luyện lại
Repo **không chứa dữ liệu thô** (`*.csv` gốc bị bỏ qua trong `.gitignore`); `model.pkl` đã huấn luyện sẵn nên web chạy được ngay.
Để huấn luyện lại:
1. Đăng nhập Kaggle, mở https://www.kaggle.com/c/GiveMeSomeCredit/data, tải `cs-training.csv` (150.000 dòng, ~7 MB).
2. Đặt file cạnh `train_model.py` (không commit file này).
3. Chạy `python train_model.py --data cs-training.csv` → ghi đè `model.pkl`, `config.json`, `metrics*.csv`, `reliability.csv`.

## Deploy Streamlit Community Cloud
1. Đăng nhập https://share.streamlit.io bằng tài khoản GitHub có quyền đọc repo này (repo riêng tư cần cấp quyền cho Streamlit).
2. **Create app → Deploy a public app from GitHub**.
3. Repository: `jerry1810/fintech-ai`, Branch: `main`, Main file path: `app.py`.
4. **Advanced settings → Python version: 3.13** (khớp phiên bản cố định trong `requirements.txt`).
5. Đặt App URL (ví dụ `debtguard-ai`) → **Deploy**. Lần đầu mất ~3–5 phút để cài thư viện.

## Ảnh chụp màn hình
`screenshots/shot_an-toan.png`, `screenshots/shot_trung-binh.png`, `screenshots/shot_15tr.png` – dùng cho mục 4 của đề án.

*Kết quả chỉ mang tính tham khảo, không phải quyết định tín dụng. Không thu thập thông tin định danh, không lưu dữ liệu nhập.*
