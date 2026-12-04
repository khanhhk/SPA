# Dự báo chuỗi thời gian với mô hình Markov ẩn

Kho mã được tổ chức thành **5 thư mục độc lập**: bốn bản cài đặt độc lập bằng Python/PyTorch cho bốn công trình nền và một thư mục cho phương pháp đề xuất **Adaptive Switching and Noise Mixture (ASNM)** kèm bộ tạo bảng/hình báo cáo trong `asnm/reporting/`.

| Thư mục | Thực nghiệm | Công trình |
| --- | --- | --- |
| `dsarf/` | DSARF một và ba chế độ, dự báo cuốn chiếu trên Hangzhou | [AAAI 2021](https://doi.org/10.1609/aaai.v35i8.16907) |
| `ds3m/` | DS³M với hai chế độ, dự báo một bước trên Toy | [IJF](https://doi.org/10.1016/j.ijforecast.2025.05.001) |
| `redsds/` | RED-SDS với thời lượng tường minh trên Exchange Rate | [NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/fb4c835feb0a65cc39739320d7a51c02-Abstract.html) |
| `ncdssm/` | NCDSSM-LL trên Bouncing Ball với 80% quan sát bị thiếu | [ICML 2023](https://proceedings.mlr.press/v202/ansari23a.html) |
| `asnm/` | ASNM trên MS-AR, GDP, đối chứng DS³M và `reporting/` tạo bảng/hình | |

Mỗi thư mục trong bốn bài báo đều tự chứa đầy đủ (`model.py`, `data.py`, `utils.py`, `run.py`, `test_model.py`, `requirements.txt`, `README.md`) và không phụ thuộc mã nguồn của các thư mục khác.

## Cài đặt

Dùng Python 3.11 trên CPU Linux x86-64. Có thể tạo môi trường riêng theo `requirements.txt` của từng thư mục (xem `README.md` bên trong từng thư mục), hoặc tạo hai môi trường chung cho bốn bài PyTorch và cho ASNM:

```bash
uv venv --python 3.11 .venv-papers
uv pip install --python .venv-papers/bin/python --torch-backend cpu \
  -r dsarf/requirements.txt -r ds3m/requirements.txt -r redsds/requirements.txt -r ncdssm/requirements.txt

uv venv --python 3.11 .venv-asnm
uv pip install --python .venv-asnm/bin/python -r asnm/requirements.txt

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

## Huấn luyện lại bốn mô hình

Mỗi lệnh tự khởi tạo mô hình, huấn luyện và chốt trọng số bằng tập hiệu chỉnh trước khi chấm trên tập kiểm tra. Dùng `--epochs` cho lượt chạy thử, hoặc `--output` để chỉ định đích mới. Mỗi thư mục seed lưu cấu hình và chỉ số (`run.json`), lịch sử huấn luyện (`history.json`), dự báo (`predictions.npz`) và trọng số (`model_weights.pt`) tại `<thư_mục>/results/`.

```bash
for seed in 0 1 2; do
  .venv-papers/bin/python -m dsarf.run --regimes 1 --seed "$seed"
  .venv-papers/bin/python -m dsarf.run --regimes 3 --seed "$seed"
  .venv-papers/bin/python -m redsds.run --seed "$seed"
done
for seed in 0 1 2 3 4; do
  .venv-papers/bin/python -m ds3m.run --seed "$seed"
  .venv-papers/bin/python -m ncdssm.run --seed "$seed"
done
```

### Dữ liệu và cấu hình

- **DSARF.** Tải riêng tệp Hangzhou `hangzhou.mat`. Mã coi giá trị 0 trong tệp phát hành là thiếu và chuẩn hóa trên 19 ngày huấn luyện. Ngày thứ 20 để hiệu chỉnh và năm ngày cuối để kiểm tra. Dự báo một bước với 10 nhân tố, độ trễ 1 và 2. Trọng số nhân tố tại thời điểm đã quan sát được cập nhật có điều kiện theo từng chế độ, rồi dùng trung bình hỗn hợp cho bước sau. [Dữ liệu Hangzhou](https://raw.githubusercontent.com/ostadabbas/DSARF/master/DSARF_v0.0/data/hangzhou.mat)
- **DS³M.** Tải riêng hai tệp CSV đóng vai trò quan sát và nhãn. Chuỗi nhãn dài hơn một phần tử vì chứa trạng thái ban đầu. Dùng 1.000, 480 và 500 đích dự báo theo thứ tự thời gian, với ngữ cảnh 20 bước. Chọn ánh xạ tên chế độ theo F1 trên tập hiệu chỉnh. [Dữ liệu Toy](https://github.com/Sherry-Xu/Deep-Switching-State-Space-Model/tree/master/data/Toy)
- **RED-SDS.** Đọc trực tiếp dữ liệu Exchange Rate dạng JSON từ tệp nén công khai. Giữ 124 bước ngữ cảnh, dự báo 30 bước tại năm mốc cuốn chiếu mỗi chuỗi và dùng 100 mẫu dự báo. Bản cài đặt dùng cửa sổ huấn luyện cách nhau 24 bước, chuẩn hóa từng cửa sổ và dùng nhiệt độ cố định 1. [Dữ liệu Exchange Rate](https://raw.githubusercontent.com/mbohlkeschneider/gluon-ts/mv_release/datasets/exchange_rate_nips.tar.gz)
- **NCDSSM-LL.** Sinh 5.000/500/500 chuỗi Bouncing Ball với hạt giống dữ liệu cố định, phản xạ đàn hồi tại hai vách và mặt nạ thiếu xác suất 0,8 ở đoạn ngữ cảnh. Dùng RK4 với bước tối đa 0,05 giây, cập nhật hiệp phương sai dạng Joseph và 50 mẫu biên tại mỗi thời điểm dự báo. Giới hạn huấn luyện mặc định là 800 lượt cập nhật, so với 5.000 lượt trong công bố.

Các tệp tải được đối chiếu SHA-256. Ba lệnh dùng dữ liệu tải hỗ trợ `--data-dir` để chỉ định thư mục tệp sẵn có cho lượt chạy ngoại tuyến.

## ASNM và các thực nghiệm đối chứng

```bash
.venv-asnm/bin/python -m asnm.run_experiment
.venv-asnm/bin/python -m asnm.run_transition_bank --workers 4
.venv-papers/bin/python -m asnm.run_ds3m_extension
.venv-papers/bin/python -m asnm.run_ds3m_extension \
  --particles 256 --output asnm/results/ds3m-256
```

ASNM chọn cấu hình trên 64 chuỗi hiệu chỉnh và đánh giá trên 400 chuỗi kiểm tra độc lập. Đối chứng GDP dùng bản dữ liệu kèm theo trong `asnm/data/GDPC1.csv`. Đối chứng DS³M dùng năm bộ trọng số trong `ds3m/results/`, xác minh SHA-256 và giữ các mạng sinh cố định khi thay đổi quy tắc chuyển. Dùng `--paper-results` nếu các kết quả DS³M lưu ở đích tùy chỉnh.

## Kiểm tra và tạo bảng, hình

```bash
.venv-papers/bin/python -m unittest dsarf.test_model ds3m.test_model redsds.test_model ncdssm.test_model asnm.test_ds3m_extension -v
.venv-asnm/bin/python -m unittest asnm.test_msar -v
.venv-asnm/bin/python -m asnm.reporting.build_all
```

Bảng và hình được ghi vào `asnm/results/`. Git bỏ qua các thư mục `results/` và dữ liệu cache. Chép nguyên thư mục làm việc để mang theo cả trọng số, dự báo và kết quả đã chạy.
