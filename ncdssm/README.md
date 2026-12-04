# NCDSSM-LL (ICML 2023)

Bản cài đặt độc lập cho **Neural Continuous-Discrete State Space Model — Locally Linear (NCDSSM-LL)** trên bài toán Bouncing Ball với 80% quan sát bị thiếu (100 bước ngữ cảnh, 200 bước dự báo).

## Cài đặt

```bash
uv venv --python 3.11 .venv-ncdssm
uv pip install --python .venv-ncdssm/bin/python --torch-backend cpu -r ncdssm/requirements.txt
```

## Chạy thực nghiệm và kiểm thử

Chạy từ thư mục gốc repo:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 0 1 2 3 4; do
  python -m ncdssm.run --seed "$seed"
done
python -m unittest ncdssm.test_model -v
```

Kết quả mặc định được lưu tại `ncdssm/results/seed-<seed>/`. Dùng `--output` để chỉ định thư mục khác.
