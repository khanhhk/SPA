# RED-SDS (NeurIPS 2021)

Bản cài đặt độc lập cho **Recurrent Explicit Duration Switching Dynamical Systems (RED-SDS)** trên 8 chuỗi tỷ giá Exchange Rate (NIPS) với 124 bước ngữ cảnh và chân trời dự báo 30 bước.

## Cài đặt

```bash
uv venv --python 3.11 .venv-redsds
uv pip install --python .venv-redsds/bin/python --torch-backend cpu -r redsds/requirements.txt
```

## Chạy thực nghiệm và kiểm thử

Chạy từ thư mục gốc repo:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 0 1 2; do
  python -m redsds.run --seed "$seed"
done
python -m unittest redsds.test_model -v
```

Kết quả mặc định được lưu tại `redsds/results/seed-<seed>/`. Dùng `--output` để chỉ định thư mục khác hoặc `--data-dir` khi chạy ngoại tuyến.
