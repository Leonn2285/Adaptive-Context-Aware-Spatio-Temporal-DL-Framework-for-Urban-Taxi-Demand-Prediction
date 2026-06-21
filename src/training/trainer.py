"""
Main training loop for CAST-Net and baselines.
Features: gradient clipping, mixed precision, early stopping,
TensorBoard logging, best-model checkpointing.
"""
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.training.loss    import CASTNetLoss
from src.training.metrics import compute_all_metrics
from src.utils.config     import TrainingConfig
from src.utils.logger     import get_logger

logger = get_logger(__name__)


class Trainer:
    def __init__(
        self,
        model:         nn.Module,
        train_loader:  DataLoader,
        val_loader:    DataLoader,
        cfg:           TrainingConfig,
        adj:           torch.Tensor | None = None,
        edge_index:    torch.Tensor | None = None,
        edge_weight:   torch.Tensor | None = None,
        denormalize_fn = None,
        experiment_name: str = "experiment",
    ) -> None:
        self.model      = model
        self.train_dl   = train_loader
        self.val_dl     = val_loader
        self.cfg        = cfg
        self.adj        = adj
        self.edge_index = edge_index
        self.edge_weight = edge_weight
        self.denorm_fn  = denormalize_fn
        self.name       = experiment_name

        cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        cfg.log_dir.mkdir(parents=True, exist_ok=True)

        self.device = torch.device(
            "mps"  if torch.backends.mps.is_available() else
            "cuda" if torch.cuda.is_available()          else
            "cpu"
        )
        logger.info(f"Training on device: {self.device}")

        self.model.to(self.device)
        if self.adj is not None:
            self.adj = self.adj.to(self.device)
        if self.edge_index is not None:
            self.edge_index  = self.edge_index.to(self.device)
            self.edge_weight = self.edge_weight.to(self.device)

        self.loss_fn = CASTNetLoss(cfg.huber_delta, cfg.spatial_reg_weight)
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=cfg.cosine_T0
        )
        self.scaler = GradScaler() if (cfg.mixed_precision and self.device.type == "cuda") else None

        self.writer = SummaryWriter(log_dir=cfg.log_dir / experiment_name)
        self.best_val_mae = float("inf")
        self.epochs_no_improve = 0

    def _forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        demand_in  = batch["demand_in"].to(self.device)    # [B, N, T_in]
        context    = batch["context"].to(self.device)      # [B, 12]
        demand_out = batch["demand_out"].to(self.device)   # [B, N, H_pred]

        if hasattr(self.model, "forward"):
            import inspect
            sig = inspect.signature(self.model.forward)
            params = sig.parameters
            kwargs = {}
            if "edge_index" in params and self.edge_index is not None:
                kwargs["edge_index"]  = self.edge_index
                kwargs["edge_weight"] = self.edge_weight
            if "adj" in params and self.adj is not None:
                kwargs["adj"] = self.adj
            if "context" in params:
                pred = self.model(demand_in, context, **kwargs)
            else:
                pred = self.model(demand_in, adj=self.adj)

        return pred, demand_out

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        for batch in self.train_dl:
            self.optimizer.zero_grad()
            if self.scaler:
                with autocast():
                    pred, target = self._forward(batch)
                    loss, _ = self.loss_fn(pred, target, self.adj)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                pred, target = self._forward(batch)
                loss, _ = self.loss_fn(pred, target, self.adj)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
                self.optimizer.step()

            total_loss += loss.item()

        self.scheduler.step(epoch)
        return total_loss / len(self.train_dl)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> tuple[float, dict]:
        self.model.eval()
        all_pred, all_target = [], []
        for batch in loader:
            pred, target = self._forward(batch)
            if self.denorm_fn is not None:
                pred   = self.denorm_fn(pred)
                target = self.denorm_fn(target)
            all_pred.append(pred.cpu().numpy())
            all_target.append(target.cpu().numpy())

        preds   = np.concatenate(all_pred,   axis=0)
        targets = np.concatenate(all_target, axis=0)
        return preds, targets

    def fit(self) -> dict:
        logger.info(f"Starting training: {self.name}")
        history = []

        for epoch in range(1, self.cfg.max_epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch(epoch)

            preds, targets = self.evaluate(self.val_dl)
            val_metrics = compute_all_metrics(preds.flatten(), targets.flatten())
            val_mae = val_metrics["MAE"]

            elapsed = time.time() - t0
            logger.info(
                f"Epoch {epoch:3d} | train_loss={train_loss:.4f} | "
                f"val_MAE={val_mae:.4f} | val_RMSE={val_metrics['RMSE']:.4f} | {elapsed:.1f}s"
            )

            self.writer.add_scalar("Loss/train", train_loss, epoch)
            self.writer.add_scalar("MAE/val",    val_mae,    epoch)
            self.writer.add_scalar("RMSE/val",   val_metrics["RMSE"], epoch)
            history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

            if val_mae < self.best_val_mae:
                self.best_val_mae = val_mae
                self.epochs_no_improve = 0
                ckpt_path = self.cfg.checkpoint_dir / f"{self.name}_best.pt"
                torch.save(self.model.state_dict(), ckpt_path)
                logger.info(f"  Saved best model → {ckpt_path}")
            else:
                self.epochs_no_improve += 1
                if self.epochs_no_improve >= self.cfg.patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break

        self.writer.close()
        results_dir = Path("experiments/results")
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / f"{self.name}_history.json").write_text(json.dumps(history, indent=2))
        return {"best_val_mae": self.best_val_mae, "history": history}
