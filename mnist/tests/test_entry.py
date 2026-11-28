import json
from pathlib import Path
import pytest
import train


def test_config_entry_synthetic(tmp_path):
    config = json.loads(Path(train.__file__).with_name('config.json').read_text())
    config.update(output=str(tmp_path/'synthetic'), width=16, epochs=1, batch_size=20,
                  synthetic_data=True, train_limit=40, test_limit=40, ot_samples=10,
                  probe_per_class=1, trajectory_per_class=1, device='cpu')
    train.run(config)
    result = json.loads((tmp_path/'synthetic/results.json').read_text())
    assert result['config']['synthetic_data'] is True
    assert result['config']['learning_rate'] == .05
    assert len(result['runs']) == 2
    assert all(0 <= row['ots'] <= 1 for row in result['runs'])
    assert (tmp_path/'synthetic/trajectories.png').exists()
    with pytest.raises(FileExistsError):
        train.run(config)
    with pytest.raises(ValueError, match='不支持断点'):
        train.run(config, resume=True)
