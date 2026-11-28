"""ImageNet 训练入口：读取配置 → 准备数据 → 训练/验证 → OTS/LSS → 保存。"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
os.environ.setdefault('OMP_NUM_THREADS', '8')
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from model import ObservedResNetK4N5, optimizer_groups
from metric import evaluate_geometry


def load_data(root):
    """已解压的 ImageNet：root/train/类别/*.JPEG 和 root/val/类别/*.JPEG。"""
    normalize = transforms.Normalize((.485, .456, .406), (.229, .224, .225))
    train = datasets.ImageFolder(Path(root) / 'train', transforms.Compose([
        transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize]))
    val = datasets.ImageFolder(Path(root) / 'val', transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), normalize]))
    if train.class_to_idx != val.class_to_idx or len(train.classes) != 1000:
        raise ValueError('训练/验证集必须有相同的 1000 类')
    if len(train) != 1281167 or len(val) != 50000:
        raise ValueError('需要完整 ImageNet-1K：训练 1281167 张，验证 50000 张')
    if not np.all(np.bincount(val.targets, minlength=1000) == 50):
        raise ValueError('验证集每类应有 50 张图片')
    return train, val


class MetricSubset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = int(self.indices[i])
        image, label = self.dataset[index]
        return image, label, index


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def write_csv(path, rows):
    if rows:
        with Path(path).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def train_epoch(model, loader, optimizer, device, accumulation, epoch, log_every):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = correct = count = 0
    for i, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        # 尾部不足 8 批时，按该累积窗口的实际样本数归一化。
        window_start = (i // accumulation) * accumulation * loader.batch_size
        window_size = min(accumulation * loader.batch_size, len(loader.dataset) - window_start)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == 'cuda'):
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y, reduction='sum')
        if not torch.isfinite(loss):
            raise FloatingPointError(f'第 {epoch} 轮第 {i+1} 批 loss 非有限')
        (loss / window_size).backward()  # BF16 无需 GradScaler。
        if (i + 1) % accumulation == 0 or i + 1 == len(loader):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        loss_sum += loss.detach().item()
        correct += int(logits.detach().argmax(1).eq(y).sum())
        count += len(y)
        if i == 0 or (i + 1) % log_every == 0 or i + 1 == len(loader):
            print(f'Epoch {epoch} [{i+1}/{len(loader)}] CE={loss_sum/count:.4f} '
                  f'train={100*correct/count:.2f}%', flush=True)
    return {'train_ce': loss_sum/count, 'online_train_accuracy': 100*correct/count}


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    correct1 = correct5 = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        predictions = model(x).topk(min(5, model.fc.out_features), dim=1).indices
        correct1 += int(predictions[:, 0].eq(y).sum())
        correct5 += int(predictions.eq(y[:, None]).any(dim=1).sum())
        total += len(y)
    return {'val_top1': 100*correct1/total, 'val_top5': 100*correct5/total}


def run(c, resume=False, device=None):
    c = prepare_config(c)
    requested = device or c.get('device', 'auto')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if requested == 'auto' else requested)
    out = Path(c['output'])
    if not resume and out.exists() and any(out.iterdir()):
        raise FileExistsError('输出目录非空：使用 --resume 或更换 output')
    if device.type == 'cuda' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('这套训练设置需要支持 BF16 的 CUDA GPU')
    torch.set_num_threads(c['cpu_threads'])
    random.seed(c['seed']); np.random.seed(c['seed']); torch.manual_seed(c['seed'])
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    train, val = load_data(c['data_root'])
    indices = np.sort(np.random.default_rng(c['metric_seed']).choice(
        len(val), c['metric_samples'], replace=False))
    generator = torch.Generator().manual_seed(c['seed'])
    loader_args = dict(num_workers=c['workers'], pin_memory=device.type == 'cuda',
                       worker_init_fn=seed_worker)
    train_loader = DataLoader(train, batch_size=c['batch_size'], shuffle=True,
                              generator=generator, **loader_args)
    val_loader = DataLoader(val, batch_size=c['eval_batch_size'], **loader_args)
    metric_loader = DataLoader(MetricSubset(val, indices), batch_size=c['metric_batch_size'],
                               num_workers=0, pin_memory=device.type == 'cuda')
    model = ObservedResNetK4N5().to(device)
    optimizer = torch.optim.SGD(optimizer_groups(model, c['weight_decay']),
                                lr=c['lr'], momentum=c['momentum'])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, c['milestones'], c['lr_factor'])
    source_hash = hashlib.sha256(b''.join((Path(__file__).parent / name).read_bytes()
                        for name in ['train.py', 'model.py', 'metric.py'])).hexdigest()
    start, history, geometry = 0, [], []
    if resume:
        state = torch.load(out / 'last.pt', map_location='cpu', weights_only=True)
        if state['config'] != c or state['source_hash'] != source_hash:
            raise ValueError('恢复时配置与核心源码必须保持不变')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['torch_rng']); random.setstate(state['python_rng'])
        ns = state['numpy_rng']
        np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), *ns[2:]))
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        start, history, geometry = state['epoch'], state['history'], state['geometry']
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(c, indent=2), encoding='utf-8')
    np.save(out / 'metric_indices.npy', indices)

    def measure(epoch):
        rows = evaluate_geometry(model, metric_loader, device, out / 'geometry' / f'epoch_{epoch:04d}')
        geometry.extend({'epoch': epoch, **row} for row in rows)

    def save(epoch):
        ns = np.random.get_state()
        state = dict(epoch=epoch, config=c, source_hash=source_hash, model=model.state_dict(),
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     history=history, geometry=geometry, torch_rng=torch.get_rng_state(),
                     python_rng=random.getstate(), numpy_rng=[ns[0], ns[1].tolist(), *ns[2:]],
                     cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [])
        torch.save(state, out / 'last.tmp.pt')
        (out / 'last.tmp.pt').replace(out / 'last.pt')

    if not resume:
        save(0)  # 初始指标计算中断，也可以从初始权重恢复。
    if not geometry:
        measure(0)
        save(0)
    write_csv(out / 'training.csv', history)
    write_csv(out / 'metrics.csv', geometry)
    for epoch in range(start + 1, c['epochs'] + 1):
        generator.manual_seed(c['seed'] + epoch)
        lr = optimizer.param_groups[0]['lr']
        row = train_epoch(model, train_loader, optimizer, device, c['accumulation_steps'],
                          epoch, c['log_every'])
        scheduler.step()
        row.update(validate(model, val_loader, device))
        measure(epoch)
        history.append({'epoch': epoch, 'lr': lr, **row})
        save(epoch)
        write_csv(out / 'training.csv', history)
        write_csv(out / 'metrics.csv', geometry)
        print(f'Epoch {epoch}: Top1={row["val_top1"]:.3f}% Top5={row["val_top5"]:.3f}%', flush=True)






def prepare_config(config):
    config = dict(config)
    root = Path(__file__).resolve().parent
    for key in ['data_root', 'output']:
        config[key] = str((root / config[key]).resolve())
    return config




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.json')))
    parser.add_argument('--resume', action='store_true', help='从当前 output 下的检查点恢复')
    parser.add_argument('--check-config', action='store_true', help='显示配置，不下载或训练')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    config = prepare_config(config)
    if args.check_config:
        print(json.dumps(config, indent=2, ensure_ascii=False))
        return
    run(config, resume=args.resume)


if __name__ == '__main__':
    main()
