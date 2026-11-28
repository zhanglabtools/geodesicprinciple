import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

import train
from metric import evaluate_geometry, line_scores, transport_score


class TinyNet(nn.Module):
    stage_shapes = [(2, 1, 1)] * 4
    stage_segments = [5] * 4

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(2, 2) for _ in range(4)])
        self.fc = nn.Linear(2, 6)

    def forward(self, x, observer=None):
        for k, layer in enumerate(self.layers):
            points = [x]
            for _ in range(5):
                x = x + .1 * torch.tanh(layer(x))
                points.append(x)
            if observer:
                observer(k, points)
        return self.fc(x)


def dataset():
    return TensorDataset(torch.randn(5, 2, generator=torch.Generator().manual_seed(54)),
                         torch.arange(5))


def test_tail_accumulation_matches_full_windows():
    a = TinyNet()
    b = copy.deepcopy(a)
    opt_a = torch.optim.SGD(a.parameters(), lr=.01)
    opt_b = torch.optim.SGD(b.parameters(), lr=.01)
    data = dataset()
    train.train_epoch(a, DataLoader(data, batch_size=2), opt_a, torch.device('cpu'), 2, 1, 50)
    for x, y in DataLoader(data, batch_size=4):
        opt_b.zero_grad()
        nn.functional.cross_entropy(b(x), y).backward()
        opt_b.step()
    for x, y in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(x, y, rtol=1e-6, atol=1e-7)


def test_disk_geometry_matches_direct_calculation(tmp_path):
    model = TinyNet().eval()
    data = dataset()
    indices = [3, 1, 0, 4]
    loader = DataLoader(train.MetricSubset(data, indices), batch_size=2)
    observed = []
    with torch.no_grad():
        model(data.tensors[0][indices], observer=lambda k, points: observed.append(points))
    rows = evaluate_geometry(model, loader, torch.device('cpu'), tmp_path)
    assert len(rows) == 4
    np.testing.assert_array_equal(np.load(tmp_path/'samples.npz')['sample_ids'], indices)
    for row, points in zip(rows, observed):
        assert row['lss_mean'] == pytest.approx(line_scores(points)['lss'].mean(), rel=1e-6)
        expected = transport_score(points[0].numpy(), points[-1].numpy())
        assert row['ots'] == expected['ots']
    assert not list(tmp_path.glob('temp_*'))


def test_interrupted_training_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(train, 'load_data', lambda root: (dataset(), dataset()))
    monkeypatch.setattr(train, 'ObservedResNetK4N5', TinyNet)
    config = json.loads((Path(train.__file__).parent/'config.json').read_text())
    config.update(epochs=2, batch_size=2, accumulation_steps=2, eval_batch_size=2,
                  workers=0, cpu_threads=4, metric_samples=4, metric_batch_size=2, milestones=[1])
    baseline = {**config, 'output': str(tmp_path/'baseline')}
    resumed = {**config, 'output': str(tmp_path/'resumed')}
    train.run(baseline, device='cpu')
    real_epoch = train.train_epoch
    def interrupt(*args, **kwargs):
        if args[5] == 2:
            raise RuntimeError('intentional interruption')
        return real_epoch(*args, **kwargs)
    monkeypatch.setattr(train, 'train_epoch', interrupt)
    with pytest.raises(RuntimeError, match='intentional'):
        train.run(resumed, device='cpu')
    monkeypatch.setattr(train, 'train_epoch', real_epoch)
    train.run(resumed, resume=True, device='cpu')
    a = torch.load(Path(baseline['output'])/'last.pt', weights_only=True)
    b = torch.load(Path(resumed['output'])/'last.pt', weights_only=True)
    assert a['epoch'] == b['epoch'] == 2
    assert len(a['geometry']) == len(b['geometry']) == 12
    assert a['history'] == b['history']
    assert a['scheduler'] == b['scheduler']
    for name in a['model']:
        torch.testing.assert_close(a['model'][name], b['model'][name], rtol=0, atol=0)


def test_full_model_matches_torchvision():
    from model import ObservedResNetK4N5
    from torchvision.models.resnet import ResNet, Bottleneck
    model = ObservedResNetK4N5().eval()
    expected = ResNet(Bottleneck, [6, 6, 6, 6]).eval()
    expected.load_state_dict(model.state_dict())
    x = torch.randn(1, 3, 224, 224)
    seen = []
    with torch.inference_mode():
        result = model(x, observer=lambda k, points: seen.append((len(points), tuple(points[0].shape[1:]))))
        torch.testing.assert_close(result, expected(x), rtol=0, atol=0)
    assert seen == [(6, shape) for shape in model.stage_shapes]
    assert sum(p.numel() for p in model.parameters()) == 39716136
