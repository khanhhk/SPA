# DS³M (IJF 2025)

Bản cài đặt độc lập cho **Deep Switching State Space Model (DS³M)** với hai chế độ trên chuỗi Toy (ngữ cảnh 20 bước, chia 1.000 / 480 / 500 đích dự báo).

## Cài đặt

```bash
uv venv --python 3.11 .venv-ds3m
uv pip install --python .venv-ds3m/bin/python --torch-backend cpu -r ds3m/requirements.txt
```

## Chạy thực nghiệm và kiểm thử

Chạy từ thư mục gốc repo:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 0 1 2 3 4; do
  python -m ds3m.run --seed "$seed"
done
python -m unittest ds3m.test_model -v
```

Kết quả mặc định được lưu tại `ds3m/results/seed-<seed>/`. Dùng `--output` để chỉ định thư mục khác hoặc `--data-dir` khi chạy ngoại tuyến.
