"""
SHAP DeepExplainer on the Context Encoder branch.
Produces beeswarm plot (Fig 8a) showing which context features
most influence taxi demand predictions.
"""
import sys
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import DATA_DIR, CHECKPOINT_DIR, FIGURES_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)

FEATURE_NAMES = [
    "Temperature", "Precipitation", "Wind Speed", "Humidity", "Visibility",
    "sin(Hour)", "cos(Hour)", "sin(DayOfWeek)", "cos(DayOfWeek)",
    "sin(Month)", "cos(Month)", "Special Event",
]


def run_shap_analysis(n_background: int = 200, n_test: int = 500) -> None:
    try:
        import shap
    except ImportError:
        logger.error("SHAP not installed. Run: pip install shap")
        return

    from src.models.cast_net.context_encoder import ContextEncoder

    # Load trained context encoder weights
    encoder = ContextEncoder()
    ckpt_path = CHECKPOINT_DIR / "cast_net_default_best.pt"
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu")
        ce_state = {k.replace("context_encoder.", ""): v for k, v in state.items() if k.startswith("context_encoder.")}
        encoder.load_state_dict(ce_state)
    encoder.eval()

    # Load context data
    context = np.load(DATA_DIR / "processed" / "context_features.npy").astype(np.float32)
    splits  = __import__("json").loads((DATA_DIR / "processed" / "splits.json").read_text())

    # Background: random sample from training set
    train_ctx = context[:splits["train_end"]]
    rng       = np.random.RandomState(42)
    bg_idx    = rng.choice(len(train_ctx), size=min(n_background, len(train_ctx)), replace=False)
    background = torch.from_numpy(train_ctx[bg_idx])

    # Test: random sample from test set
    test_ctx = context[splits["val_end"]:]
    test_idx = rng.choice(len(test_ctx), size=min(n_test, len(test_ctx)), replace=False)
    test_data = torch.from_numpy(test_ctx[test_idx])

    logger.info("Running SHAP DeepExplainer on Context Encoder...")
    explainer   = shap.DeepExplainer(encoder, background)
    shap_values = explainer.shap_values(test_data)   # [n_test, 12, hidden_dim]

    # Average SHAP magnitude across output dimensions
    if isinstance(shap_values, list):
        sv = np.stack(shap_values, axis=-1).mean(axis=-1)
    else:
        sv = np.abs(shap_values).mean(axis=-1) if shap_values.ndim == 3 else shap_values

    # Beeswarm plot
    import matplotlib.pyplot as plt
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    shap.summary_plot(
        sv,
        test_data.numpy(),
        feature_names=FEATURE_NAMES,
        plot_type="beeswarm",
        show=False,
        max_display=12,
    )
    plt.title("SHAP Values: Context Feature Importance (Context Encoder)", fontsize=11)
    plt.tight_layout()
    out_path = FIGURES_DIR / "fig8a_shap_beeswarm.pdf"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    logger.info(f"Saved SHAP beeswarm plot → {out_path}")
    plt.close()

    # Log top features
    mean_abs = np.abs(sv).mean(axis=0)
    ranked = sorted(zip(FEATURE_NAMES, mean_abs), key=lambda x: -x[1])
    logger.info("Top context features by mean |SHAP|:")
    for feat, val in ranked:
        logger.info(f"  {feat:<20s}: {val:.4f}")


if __name__ == "__main__":
    run_shap_analysis()
