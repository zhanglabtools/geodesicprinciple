import numpy as np
import pytest
import torch

from model import Block, GeodesicNet, ModelConfig, optimizer_groups


def test_paper_shapes_and_five_segments():
    model = GeodesicNet(ModelConfig()).eval()
    observed = []

    def observe(k, points):
        assert len(points) == 6
        assert all(p.shape == points[0].shape for p in points)
        observed.append(tuple(points[0].shape[1:]))

    with torch.inference_mode():
        logits = model(torch.randn(1, 3, 32, 32), observer=observe)
    assert logits.shape == (1, 10)
    assert observed == [(64, 32, 32), (128, 16, 16), (256, 8, 8), (512, 4, 4)]
    assert [int(np.prod(s)) for s in observed] == [65536, 32768, 16384, 8192]


def test_plain_removes_only_addition():
    residual = Block(4, 4, "batchnorm", True).eval()
    plain = Block(4, 4, "batchnorm", False).eval()
    plain.load_state_dict(residual.state_dict())
    x = torch.randn(2, 4, 8, 8)
    torch.testing.assert_close(residual(x), plain(x) + x)


@pytest.mark.parametrize("kind", ["resnet", "plain"])
def test_gradients_flow(kind):
    model = GeodesicNet(ModelConfig(kind=kind, channels=(2, 4, 8, 16)))
    loss = torch.nn.functional.cross_entropy(model(torch.randn(4, 3, 32, 32)), torch.arange(4))
    loss.backward()
    assert torch.isfinite(model.stem.weight.grad).all()
    assert model.stem.weight.grad.abs().sum() > 0
    assert model.stages[-1][-1].conv2.weight.grad.abs().sum() > 0


def test_regularization_factor_two_and_no_bias_decay():
    model = torch.nn.Linear(2, 2)
    w, b = model.weight.detach().clone(), model.bias.detach().clone()
    opt = torch.optim.SGD(optimizer_groups(model, 0.1, "paper_l2"), lr=0.2)
    for parameter in model.parameters():
        parameter.grad = torch.zeros_like(parameter)
    opt.step()
    torch.testing.assert_close(model.weight, w * (1 - 0.2 * 0.2))
    torch.testing.assert_close(model.bias, b)
