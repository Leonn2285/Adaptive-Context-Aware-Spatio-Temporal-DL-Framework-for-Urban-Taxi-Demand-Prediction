# CAST-Net: Context-Adaptive Spatio-Temporal Network

> **Paper:** "Adaptive Context-Aware Spatio-Temporal Deep Learning Framework for Short-Term Urban Taxi Demand Prediction and Intelligent Web-Based Visualization"
> **Conference:** ICCCNet 2026

---

## Tổng quan

CAST-Net dự báo nhu cầu taxi ngắn hạn (15/30/45 phút tới) cho 263 vùng NYC bằng cách tích hợp:
- **Spatial**: Graph neural network trên mạng lưới taxi zones
- **Temporal**: Dilated causal Conv1D + Multi-head Attention
- **Context**: Thời tiết, giờ cao điểm, sự kiện đặc biệt
- **GCR** *(điểm mới)*: Gated Context Router — định tuyến động giữa 3 nhánh dựa trên ngữ cảnh hiện tại

---

## Cấu trúc thư mục

```
├── data/
│   ├── raw/                    # Dữ liệu gốc (NYC TLC, shapefile, thời tiết, sự kiện)
│   ├── processed/              # Dữ liệu đã xử lý (.npy, .csv, .json)
│   └── checkpoints/            # Model checkpoint (.pt) sau training
│
├── src/
│   ├── data/
│   │   ├── downloader.py       # Tải dữ liệu NYC TLC từ AWS S3
│   │   ├── preprocessor.py     # Trips → demand matrix [T, N]
│   │   ├── graph_builder.py    # Xây đồ thị A_dist + A_flow
│   │   ├── context_builder.py  # Thời tiết + thời gian + sự kiện → [T, 12]
│   │   └── dataset.py          # PyTorch Dataset (sliding window)
│   │
│   ├── models/
│   │   ├── cast_net/           # Model chính
│   │   │   ├── context_encoder.py   # Nhánh 3: Weather/Time/Event MLP
│   │   │   ├── temporal_encoder.py  # Nhánh 2: DilatedConv + MHA
│   │   │   ├── spatial_encoder.py   # Nhánh 1: ST-GCN 3 lớp
│   │   │   ├── gated_router.py      # ★ GCR — điểm mới cốt lõi
│   │   │   ├── stim.py              # Cross-attention + GRU
│   │   │   ├── prediction_head.py   # MLP output
│   │   │   └── cast_net.py          # Assembly class
│   │   ├── baselines/          # 5 baseline: HA, ConvLSTM, DCRNN, STGCN, ASTGCN
│   │   └── ablations/          # 4 biến thể: NoGCR, NoContext, NoGraph, NoSTIM
│   │
│   ├── training/
│   │   ├── trainer.py          # Training loop (early stopping, mixed precision)
│   │   ├── loss.py             # HuberLoss + spatial smoothness regularizer
│   │   ├── metrics.py          # MAE, RMSE, MAPE, SMAPE (có stratified theo context)
│   │   └── scheduler.py        # CosineAnnealingWarmRestarts
│   │
│   ├── explainability/
│   │   ├── gcr_analyzer.py     # Phân tích routing weights α₁,α₂,α₃ → Fig 4
│   │   └── shap_explainer.py   # SHAP DeepExplainer trên Context Encoder → Fig 8a
│   │
│   └── utils/
│       ├── config.py           # Config dataclass (toàn bộ hyperparameters)
│       ├── logger.py           # Logging
│       └── geo_utils.py        # Haversine distance, Gaussian kernel
│
├── scripts/                    # ★ Chạy theo thứ tự (xem bên dưới)
├── experiments/
│   ├── configs/                # YAML hyperparameter configs
│   └── results/                # metrics_table.csv, ablation_table.csv
│
├── web/
│   ├── backend/                # FastAPI (Python)
│   └── frontend/               # React + deck.gl (JavaScript)
│
├── paper/figures/              # Figures xuất ra PDF cho paper
├── tests/                      # Unit tests
└── notebooks/                  # EDA, phân tích kết quả
```

---

## Cài đặt

```bash
# Tạo môi trường (Python 3.10+)
conda create -n castnet python=3.10 -y
conda activate castnet

# Cài dependencies
pip install -r requirements.txt

# Cài editable package
pip install -e .

# Kiểm tra model hoạt động đúng
python tests/test_model_forward_pass.py
```

### Cấu hình API keys (tuỳ chọn)

```bash
cp .env.example .env
# Điền VISUAL_CROSSING_API_KEY để có dữ liệu thời tiết thực
# MAPBOX_TOKEN cho bản đồ đẹp hơn (không bắt buộc)
```

---

## Thứ tự chạy

### Bước 1 — Tải dữ liệu

```bash
python scripts/01_download_data.py
```
Tải ~6GB NYC TLC Yellow Taxi parquet (Jan–Jun 2019) + shapefile 263 taxi zones về `data/raw/`.

> Nếu có dữ liệu thời tiết: đặt file tại `data/raw/weather/nyc_weather_2019.csv`
> Nếu có dữ liệu sự kiện: đặt file tại `data/raw/events/nyc_special_events_2019.csv`

---

### Bước 2 — Tiền xử lý dữ liệu

```bash
python scripts/02_preprocess.py
```
Tạo:
- `data/processed/demand_matrix.npy` — ma trận nhu cầu [T=17520, N=263]
- `data/processed/context_features.npy` — context [T, 12]
- `data/processed/splits.json` — chỉ số train/val/test
- `data/processed/timestamps.csv`

---

### Bước 3 — Xây dựng đồ thị

```bash
python scripts/03_build_graph.py
```
Tạo:
- `data/processed/adjacency_dist.npy` — A_dist (khoảng cách địa lý)
- `data/processed/adjacency_flow.npy` — A_flow (độ tương đồng OD)
- `data/processed/edge_index.npy` + `edge_weight.npy` — format PyG

---

### Bước 4 — Train CAST-Net

```bash
python scripts/04_train_cast_net.py
```
Config tại `experiments/configs/cast_net_default.yaml`.
Checkpoint tốt nhất lưu tại `data/checkpoints/cast_net_default_best.pt`.
Theo dõi training:
```bash
tensorboard --logdir experiments/logs/
```

> Ước tính: ~4–8 giờ trên GPU / ~30 phút trên Colab A100

---

### Bước 5 — Train Baselines

```bash
python scripts/05_train_baselines.py
```
Train ConvLSTM, DCRNN, STGCN, ASTGCN. HistoricalAverage không cần train.

---

### Bước 6 — Đánh giá tất cả models

```bash
python scripts/06_evaluate_all.py
```
Xuất `experiments/results/metrics_table.csv` với MAE, RMSE, MAPE, SMAPE, R² cho tất cả models.

---

### Bước 7 — Ablation study

```bash
python scripts/07_ablation_study.py
```
Train và đánh giá 4 biến thể ablation. Xuất `experiments/results/ablation_table.csv`.

---

### Bước 8 — Explainability

```bash
python scripts/08_generate_explanations.py
```
Tạo:
- GCR routing weights analysis → `paper/figures/fig4_gcr_routing_analysis.pdf`
- SHAP beeswarm plot → `paper/figures/fig8a_shap_beeswarm.pdf`

---

### Bước 9 — Tạo figures cho paper

```bash
python scripts/09_generate_paper_figures.py
```
Tạo toàn bộ figures PDF publication-ready trong `paper/figures/`.

---

## Web Visualization

### Khởi động Backend

```bash
cd web/backend
pip install fastapi uvicorn pydantic
uvicorn main:app --reload --port 8000
```
API docs: http://localhost:8000/docs

Endpoints:
- `GET /api/v1/heatmap?datetime=2019-06-15T08:00:00` — GeoJSON demand map
- `GET /api/v1/predictions/{zone_id}?datetime=...` — Dự báo 1 zone
- `GET /api/v1/explain/{zone_id}?datetime=...` — GCR weights + SHAP

### Khởi động Frontend

```bash
cd web/frontend
npm install
npm run dev
```
Mở http://localhost:3000

---

## Hyperparameters chính

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `t_in` | 12 | Lịch sử đầu vào = 3 giờ (12 × 15min) |
| `h_pred` | 3 | Dự báo 3 bước = 45 phút tới |
| `hidden_dim` | 128 | Chiều ẩn của model |
| `n_gcn_layers` | 3 | Số lớp graph convolution |
| `n_heads` | 8 | Số head trong temporal attention |
| `dropout` | 0.2 | Tỷ lệ dropout |
| `lr` | 0.001 | Learning rate ban đầu |
| `batch_size` | 32 | Kích thước batch |
| `patience` | 20 | Early stopping patience |

Chỉnh hyperparameters tại `experiments/configs/cast_net_default.yaml`.

---

## Dataset

| Nguồn | Mô tả | Vị trí |
|---|---|---|
| NYC TLC 2019 | ~8M trips/tháng, Jan–Jun | `data/raw/nyc_tlc/` |
| NYC Taxi Zones | Shapefile 263 zones | `data/raw/taxi_zones/` |
| Visual Crossing | Thời tiết theo giờ NYC 2019 | `data/raw/weather/` |
| NYC Open Data | Sự kiện đặc biệt được cấp phép | `data/raw/events/` |

---

## Baselines so sánh

| Model | Loại | Paper |
|---|---|---|
| Historical Average | Statistical | — |
| ARIMA/SARIMA | Statistical | — |
| XGBoost | ML | — |
| ConvLSTM | Deep Learning | Shi et al., NeurIPS 2015 |
| DCRNN | Graph DL | Li et al., ICLR 2018 |
| STGCN | Graph DL | Yu et al., IJCAI 2018 |
| ASTGCN | Graph DL + Attention | Guo et al., AAAI 2019 |

---

## Kiểm tra nhanh

```bash
# Test tất cả modules forward pass
python tests/test_model_forward_pass.py

# Xem thông số model
python -c "from src.models.cast_net.cast_net import CASTNet; m=CASTNet(); print(f'Parameters: {m.count_parameters():,}')"
```
