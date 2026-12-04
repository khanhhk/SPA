# DSARF (AAAI 2021)

Bản cài đặt độc lập cho **Deep Switching Auto-Regressive Factorization (DSARF)** trên tập lưu lượng metro Hangzhou (10 nhân tố, độ trễ 1 và 2, so sánh 1 chế độ và 3 chế độ).

## Cài đặt

```bash
uv venv --python 3.11 .venv-dsarf
uv pip install --python .venv-dsarf/bin/python --torch-backend cpu -r dsarf/requirements.txt
```

## Chạy thực nghiệm và kiểm thử

Chạy từ thư mục gốc repo:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 0 1 2; do
  python -m dsarf.run --regimes 1 --seed "$seed"
  python -m dsarf.run --regimes 3 --seed "$seed"
done
python -m unittest dsarf.test_model -v
```

Kết quả mặc định được lưu tại `dsarf/results/regimes-{1,3}/seed-<seed>/`. Dùng `--output` để chỉ định thư mục khác hoặc `--data-dir` khi chạy ngoại tuyến với tệp `hangzhou.mat` sẵn có.
