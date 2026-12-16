import torch
from attentive_mamba import BidirectionalAttentiveEncoder


def test_bidirectional_encoder_shape_and_grad():
    model = BidirectionalAttentiveEncoder(
        d_model=16, num_layers=2, window=4, dropout=0.0
    )
    x = torch.randn(2, 11, 16, requires_grad=True)
    y = model(x)
    assert y.shape == x.shape
    y.mean().backward()
    assert x.grad is not None
