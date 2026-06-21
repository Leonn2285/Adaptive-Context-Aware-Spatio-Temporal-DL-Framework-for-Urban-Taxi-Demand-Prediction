from dataclasses import dataclass, field
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"


@dataclass
class DataConfig:
    raw_dir: Path = DATA_DIR / "raw"
    processed_dir: Path = DATA_DIR / "processed"
    n_zones: int = 263                    # NYC taxi zones
    t_in: int = 12                        # 3 hours of history (12 × 15min)
    h_pred: int = 3                       # 45 min ahead (3 × 15min)
    interval_minutes: int = 15
    train_end: str = "2019-05-15"
    val_end: str = "2019-05-31"
    test_end: str = "2019-06-30"
    # Context feature dimensions
    n_weather_feats: int = 5              # temp, precip, wind, humidity, visibility
    n_time_feats: int = 6                 # sin/cos for hour, day-of-week, month
    n_event_feats: int = 1               # binary event indicator
    context_dim: int = 12                 # total: 5+6+1


@dataclass
class ModelConfig:
    # Graph
    n_zones: int = 263
    n_gcn_layers: int = 3
    dist_weight: float = 0.6              # weight for A_dist in dual adjacency
    flow_weight: float = 0.4              # weight for A_flow

    # Shared hidden dimension (all branches output this)
    hidden_dim: int = 128

    # Temporal encoder
    t_in: int = 12
    dilations: List[int] = field(default_factory=lambda: [1, 2, 4, 8])
    n_heads: int = 8

    # Context encoder
    context_dim: int = 12
    weather_dim: int = 5
    time_dim: int = 6
    event_dim: int = 1

    # STIM (cross-attention)
    stim_heads: int = 4

    # Prediction head
    h_pred: int = 3

    # Regularization
    dropout: float = 0.2


@dataclass
class TrainingConfig:
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 100
    patience: int = 20                    # early stopping
    grad_clip_norm: float = 5.0
    huber_delta: float = 1.0
    spatial_reg_weight: float = 0.1
    cosine_T0: int = 10                   # CosineAnnealingWarmRestarts
    mixed_precision: bool = True
    num_workers: int = 4
    seed: int = 42
    checkpoint_dir: Path = CHECKPOINT_DIR
    log_dir: Path = PROJECT_ROOT / "experiments" / "logs"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    experiment_name: str = "cast_net_default"
