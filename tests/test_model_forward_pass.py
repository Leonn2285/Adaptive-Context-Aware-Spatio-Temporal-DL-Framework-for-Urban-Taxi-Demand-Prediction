"""
Gate test: verify all models produce correct output shapes.
Run: python tests/test_model_forward_pass.py
"""
import sys
import torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

B, N, T_IN, H_PRED = 4, 263, 12, 3
HIDDEN = 64   # smaller for fast CPU tests


def make_inputs():
    demand  = torch.randn(B, N, T_IN)
    context = torch.randn(B, 12)
    adj     = torch.eye(N)
    return demand, context, adj


def test_context_encoder():
    from src.models.cast_net.context_encoder import ContextEncoder
    model = ContextEncoder(hidden_dim=HIDDEN)
    _, ctx, _ = make_inputs()
    out = model(ctx)
    assert out.shape == (B, HIDDEN), f"CE output: {out.shape}"
    print(f"  ContextEncoder: {out.shape} ✓")


def test_temporal_encoder():
    from src.models.cast_net.temporal_encoder import TemporalEncoder
    model = TemporalEncoder(t_in=T_IN, hidden_dim=HIDDEN)
    demand, _, _ = make_inputs()
    out = model(demand)
    assert out.shape == (B, N, HIDDEN), f"TSE output: {out.shape}"
    print(f"  TemporalEncoder: {out.shape} ✓")


def test_spatial_encoder():
    from src.models.cast_net.spatial_encoder import SpatialEncoder
    model = SpatialEncoder(t_in=T_IN, hidden_dim=HIDDEN)
    demand, _, adj = make_inputs()
    out = model(demand, adj=adj)
    assert out.shape == (B, N, HIDDEN), f"SGE output: {out.shape}"
    print(f"  SpatialEncoder: {out.shape} ✓")


def test_gcr():
    from src.models.cast_net.gated_router import GatedContextRouter
    model = GatedContextRouter(hidden_dim=HIDDEN)
    f_s = torch.randn(B, N, HIDDEN)
    f_t = torch.randn(B, N, HIDDEN)
    c   = torch.randn(B, HIDDEN)
    out = model(f_s, f_t, c)
    assert out.shape == (B, N, HIDDEN), f"GCR output: {out.shape}"
    alpha = model.last_alpha
    assert alpha is not None
    assert abs(alpha.sum(dim=-1).mean().item() - 1.0) < 1e-4, "α should sum to 1"
    print(f"  GatedContextRouter: {out.shape}, α={alpha[0].tolist()} ✓")


def test_stim():
    from src.models.cast_net.stim import STIM
    model = STIM(hidden_dim=HIDDEN)
    f_s   = torch.randn(B, N, HIDDEN)
    f_t   = torch.randn(B, N, HIDDEN)
    f_gcr = torch.randn(B, N, HIDDEN)
    out   = model(f_s, f_t, f_gcr)
    assert out.shape == (B, N, HIDDEN * 2), f"STIM output: {out.shape}"
    print(f"  STIM: {out.shape} ✓")


def test_cast_net_full():
    from src.models.cast_net.cast_net import CASTNet
    model = CASTNet(n_zones=N, t_in=T_IN, h_pred=H_PRED, hidden_dim=HIDDEN,
                    n_gcn_layers=2, dilations=[1, 2], n_heads=4, stim_heads=2)
    demand, context, adj = make_inputs()
    out = model(demand, context, adj=adj)
    assert out.shape == (B, N, H_PRED), f"CAST-Net output: {out.shape}"
    alpha = model.last_routing_weights
    print(f"  CASTNet full: {out.shape}, α={alpha[0].tolist()} ✓")
    print(f"  Parameters: {model.count_parameters():,}")


def test_conv_lstm():
    from src.models.baselines.conv_lstm import ConvLSTMBaseline
    model = ConvLSTMBaseline(t_in=T_IN, h_pred=H_PRED, n_zones=N)
    demand, _, _ = make_inputs()
    out = model(demand)
    assert out.shape == (B, N, H_PRED), f"ConvLSTM: {out.shape}"
    print(f"  ConvLSTMBaseline: {out.shape} ✓")


def test_dcrnn():
    from src.models.baselines.dcrnn import DCRNNBaseline
    model = DCRNNBaseline(t_in=T_IN, h_pred=H_PRED, hidden_dim=32)
    demand, _, adj = make_inputs()
    out = model(demand, adj=adj)
    assert out.shape == (B, N, H_PRED), f"DCRNN: {out.shape}"
    print(f"  DCRNNBaseline: {out.shape} ✓")


def test_ablations():
    from src.models.ablations.cast_net_no_gcr      import CASTNetNoGCR
    from src.models.ablations.cast_net_no_context  import CASTNetNoContext
    from src.models.ablations.cast_net_no_graph    import CASTNetNoGraph
    from src.models.ablations.cast_net_no_stim     import CASTNetNoSTIM

    demand, context, adj = make_inputs()
    for name, cls, use_ctx in [
        ("NoGCR",     CASTNetNoGCR,     False),
        ("NoContext", CASTNetNoContext,  False),
        ("NoGraph",   CASTNetNoGraph,   True),
        ("NoSTIM",    CASTNetNoSTIM,    True),
    ]:
        model = cls(hidden_dim=HIDDEN, t_in=T_IN, h_pred=H_PRED)
        if use_ctx:
            out = model(demand, context, adj=adj)
        else:
            out = model(demand, context, adj=adj) if name != "NoContext" else model(demand, adj=adj)
        assert out.shape == (B, N, H_PRED), f"{name}: {out.shape}"
        print(f"  Ablation {name}: {out.shape} ✓")


if __name__ == "__main__":
    print("=" * 60)
    print("Running CAST-Net model forward pass tests...")
    print("=" * 60)
    test_context_encoder()
    test_temporal_encoder()
    test_spatial_encoder()
    test_gcr()
    test_stim()
    test_cast_net_full()
    test_conv_lstm()
    test_dcrnn()
    test_ablations()
    print("=" * 60)
    print("All tests passed!")
