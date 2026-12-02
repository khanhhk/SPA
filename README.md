# Dự báo chuỗi thời gian với mô hình Markov ẩn

Mã tái lập bốn công trình và kiểm chứng phương pháp cập nhật ma trận chuyển chế độ sau huấn luyện.

| Thư mục | Nội dung | Lệnh |
| --- | --- | --- |
| `dsarf/` | Đánh giá dự báo ngắn hạn DSARF trên Hangzhou | `python -m dsarf.run` |
| `ds3m/` | Huấn luyện lại DS³M trên Toy và lưu trọng số | `python -m ds3m.run` |
| `redsds/` | Đánh giá RED-SDS trên Exchange Rate | `python -m redsds.run` |
| `ncdssm/` | Đánh giá NCDSSM-LL trên Bouncing Ball với 80% quan sát bị thiếu | `python -m ncdssm.run` |
| `solution/` | Phương pháp đề xuất và thực nghiệm trên MS-AR, GDP và DS³M | `python -m solution.run_experiment`, `python -m solution.run_ds3m_extension` |

Chạy các lệnh từ thư mục gốc của kho mã. Môi trường đã kiểm tra dùng Git, Python 3.11 và uv trên Linux x86-64.

## 1. Tái lập bốn công trình

Mỗi lệnh dùng đúng phiên bản mã nguồn của tác giả. Các lệnh tải mã, dữ liệu và trọng số công bố khi cần. Kết quả, cấu hình và nhật ký được lưu trong thư mục `results/seed-<số>/` của từng công trình. Dùng `--source` để chỉ định bản sao mã tác giả, hoặc `--output` để lưu kết quả ở vị trí khác. RED-SDS và NCDSSM hỗ trợ `--checkpoint` để dùng tệp trọng số công bố đã tải về.

### DSARF, DS³M và NCDSSM

```bash
uv venv --python 3.11 .venv-papers
uv pip install --python .venv-papers/bin/python \
  --torch-backend cpu -r requirements-modern.txt

.venv-papers/bin/python -m dsarf.run
.venv-papers/bin/python -m ncdssm.run
for seed in 0 1 2 3 4; do
  .venv-papers/bin/python -m ds3m.run --seed "$seed"
done
```

### RED-SDS

RED-SDS sử dụng môi trường riêng để tương thích với GluonTS và MXNet. Cài Pydantic 1.10.27 sau khi cài các thư viện còn lại.

```bash
uv venv --python 3.11 .venv-redsds
uv pip install --python .venv-redsds/bin/python \
  --torch-backend cpu -r redsds/requirements.txt
uv pip install --python .venv-redsds/bin/python --no-deps pydantic==1.10.27
.venv-redsds/bin/python -m redsds.run
```

## 2. Kiểm chứng giải pháp đề xuất

### Dự báo hỗn hợp thích nghi trên MS-AR

Phương án cập nhật hậu nghiệm của tốc độ chuyển chế độ và độ nhiễu. Chương trình chọn cấu hình trên 64 chuỗi hiệu chỉnh, rồi đánh giá trên 400 chuỗi kiểm tra mới. Dữ liệu được sinh trong chương trình.

```bash
uv venv --python 3.11 .venv-msar
uv pip install --python .venv-msar/bin/python -r solution/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-msar/bin/python -m solution.run_transition_bank --workers 4
```

Các tệp `transition_bank_*` trong `solution/results/` ghi cấu hình, CRPS theo chuỗi và khoảng tin cậy ghép cặp. Dùng `--stage validation` và `--stage test` để chạy riêng hai giai đoạn trong cùng thư mục đích.

### Đối chứng số đếm trên MS-AR và GDP

Dùng môi trường `.venv-msar` đã thiết lập ở mục trên.

Đặt tệp `GDPC1.csv` tại `solution/data/GDPC1.csv`, với hai cột `observation_date` và `GDPC1`. Khi thư mục mã nguồn nằm trực tiếp trong `spa`, lệnh sau lấy đúng bản dữ liệu đã dùng.

```bash
mkdir -p solution/data
cp ../experiments/data/GDPC1.csv solution/data/GDPC1.csv
```

Khi chạy độc lập, tải CSV từ FRED. Số liệu có thể khác khi FRED công bố bản hiệu chỉnh mới. [Chuỗi GDPC1 trên FRED](https://fred.stlouisfed.org/series/GDPC1)

```bash
.venv-msar/bin/python -m unittest solution.test_msar -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-msar/bin/python -m solution.run_experiment
```

### Kiểm chứng trực tiếp trên DS³M

Chạy đủ năm lượt huấn luyện DS³M ở phần tái lập. Theo mặc định, giải pháp đọc các thư mục `seed-0` đến `seed-4` trong `ds3m/results/` và đối chiếu SHA-256 của từng bộ trọng số. Nếu đặt đầu ra DS³M ở vị trí khác, truyền thư mục chứa các thư mục theo lần chạy qua `--paper-results`.

```bash
.venv-papers/bin/python -m unittest solution.test_ds3m_extension -v
.venv-papers/bin/python -m solution.run_ds3m_extension
.venv-papers/bin/python -m solution.run_ds3m_extension \
  --particles 256 --output solution/results/ds3m-256
```

Các thực nghiệm tạo điểm dự báo, bảng tổng hợp và cấu hình trong `solution/results/`.
