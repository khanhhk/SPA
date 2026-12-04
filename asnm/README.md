# ASNM — Adaptive Switching and Noise Mixture

Phương pháp đề xuất **Adaptive Switching and Noise Mixture (ASNM)** cùng các đối chứng MS-AR, GDP Mỹ (`data/GDPC1.csv`), đối chứng chiết khấu trên trọng số DS³M và bộ script tạo bảng/hình cho báo cáo trong `reporting/`.

## Cài đặt

```bash
uv venv --python 3.11 .venv-asnm
uv pip install --python .venv-asnm/bin/python -r asnm/requirements.txt
```

Riêng thực nghiệm đối chứng `run_ds3m_extension` chạy trên trọng số PyTorch của DS³M (dùng môi trường có cài `ds3m/requirements.txt`).

## Chạy thực nghiệm và kiểm thử

Chạy từ thư mục gốc repo:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m asnm.run_experiment
python -m asnm.run_transition_bank --workers 4
python -m unittest asnm.test_msar -v
```

Đối chứng chiết khấu trên 5 bộ trọng số DS³M (dùng môi trường PyTorch):

```bash
python -m asnm.run_ds3m_extension
python -m asnm.run_ds3m_extension --particles 256 --output asnm/results/ds3m-256
python -m unittest asnm.test_ds3m_extension -v
```

Tạo toàn bộ bảng LaTeX và hình PDF cho báo cáo:

```bash
python -m asnm.reporting.build_all
```

Kết quả mặc định được lưu tại `asnm/results/`.
