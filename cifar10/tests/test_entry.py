import csv
import json
from pathlib import Path
import pytest
import torch
from torch.utils.data import TensorDataset
import train
from model import ModelConfig


def fake_dataset():
    return TensorDataset(torch.randn(4, 3, 32, 32, generator=torch.Generator().manual_seed(54)),
                         torch.arange(4))


def test_config_training_geometry_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(train, 'cifar_dataset', lambda *a, **kw: fake_dataset())
    monkeypatch.setattr(train, 'ModelConfig', lambda **kw: ModelConfig(channels=(2,4,8,16), **kw))
    c = json.loads(Path(train.__file__).with_name('config.json').read_text())
    c.update(epochs=2, batch_size=2, metric_samples=4, metric_batch_size=2,
             device='cpu', workers=0, cpu_threads=4, deterministic=True, milestones=[1])
    baseline = {**c, 'output': str(tmp_path/'baseline')}
    resumed = {**c, 'output': str(tmp_path/'resumed')}
    train.run(baseline)
    real_accuracy = train.accuracy
    calls = 0
    def interrupt(*a, **kw):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('intentional epoch 2 interruption')
        return real_accuracy(*a, **kw)
    monkeypatch.setattr(train, 'accuracy', interrupt)
    with pytest.raises(RuntimeError, match='intentional'):
        train.run(resumed)
    monkeypatch.setattr(train, 'accuracy', real_accuracy)
    train.run(resumed, resume=True)
    a = torch.load(tmp_path/'baseline/last.pt', weights_only=True)
    b = torch.load(tmp_path/'resumed/last.pt', weights_only=True)
    for name in a['model']:
        torch.testing.assert_close(a['model'][name], b['model'][name], rtol=0, atol=0)
    assert a['scheduler'] == b['scheduler']
    assert a['optimizer']['param_groups'][0]['weight_decay'] == .001
    assert a['train_config']['lr'] == .01
    with (tmp_path/'resumed/ots_history.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12
    assert {int(r['epoch']) for r in rows} == {0, 1, 2}
    assert (tmp_path/'resumed/geometry/summary.json').exists()
