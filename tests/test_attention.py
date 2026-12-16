import torch
from attentive_mamba import ChannelWiseLocalAttention


def explicit_reference(layer, x):
    # Deliberately slow reference for the exact mathematical definition.
    q = layer._causal_depthwise(layer.q_conv, x)
    k = layer._causal_depthwise(layer.k_conv, x)
    v = layer._causal_depthwise(layer.v_conv, x)
    b, t, c = x.shape
    outputs = []
    for ti in range(t):
        start = max(0, ti - layer.window + 1)
        scores = torch.einsum("bc,bjc->bj", q[:, ti], k[:, start:ti+1])
        scores = scores / (c ** 0.5)
        weights = torch.softmax(scores.float(), dim=-1).to(v.dtype)
        outputs.append(torch.einsum("bj,bjc->bc", weights, v[:, start:ti+1]))
    return torch.stack(outputs, dim=1)


def test_shape_and_finite():
    layer = ChannelWiseLocalAttention(16, window=4)
    x = torch.randn(2, 13, 16)
    y = layer(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_matches_explicit_reference():
    torch.manual_seed(7)
    layer = ChannelWiseLocalAttention(8, window=4).double()
    x = torch.randn(2, 9, 8, dtype=torch.double)
    torch.testing.assert_close(layer(x), explicit_reference(layer, x), rtol=1e-8, atol=1e-8)


def test_causality():
    torch.manual_seed(0)
    layer = ChannelWiseLocalAttention(8, window=4).eval()
    x1 = torch.randn(1, 12, 8)
    x2 = x1.clone()
    x2[:, 8:] += 100.0
    y1, y2 = layer(x1), layer(x2)
    torch.testing.assert_close(y1[:, :8], y2[:, :8])


def test_gradients():
    layer = ChannelWiseLocalAttention(8, window=3)
    x = torch.randn(2, 7, 8, requires_grad=True)
    layer(x).square().mean().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    for p in layer.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()


def test_rejects_wrong_channels():
    layer = ChannelWiseLocalAttention(8)
    try:
        layer(torch.randn(1, 5, 7))
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")
