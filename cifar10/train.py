"""CIFAR-10 K=4：数据、训练、验证、指标和检查点。启动：python train.py。"""


import argparse
import csv
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from model import GeodesicNet, ModelConfig, optimizer_groups
from metric import accuracy, collect, evaluate_geometry, stage_line_rows, write_csv, write_json

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def cifar_dataset(root, train, augment=False, download=False):
    operations = []
    if augment:
        operations += [transforms.RandomCrop(32, padding=4),
                       transforms.RandomHorizontalFlip()]
    operations += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return datasets.CIFAR10(root, train=train, download=download,
                            transform=transforms.Compose(operations))


class IndexedSubset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original = int(self.indices[index])
        image, label = self.dataset[original]
        return image, label, original


def sample_indices(size, n_samples, seed):
    if n_samples == 0:
        return np.arange(size, dtype=np.int64)
    if n_samples < 2 or n_samples > size:
        raise ValueError(f"n_samples must be 0 (all), or between 2 and {size}")
    return np.sort(np.random.default_rng(seed).choice(size, n_samples, replace=False))


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_loader(dataset, batch_size, workers, device, shuffle=False, generator=None):
    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size must be positive and workers nonnegative")
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=device.type == "cuda",
                      generator=generator, worker_init_fn=seed_worker,
                      persistent_workers=False, drop_last=False)


def seed_everything(seed, deterministic=False):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: install matching CUDA PyTorch or use --device cpu")
    return device


def environment_info():
    import scipy
    import torchvision
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "torch_cpu_threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def save_checkpoint(path, state):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temp)
    temp.replace(path)


def rng_state(generator):
    state = np.random.get_state()
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy": [state[0], torch.from_numpy(state[1].astype(np.int64)),
                      state[2], state[3], state[4]],
            "loader": generator.get_state()}


def restore_rng(state, generator):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    np_state = state["numpy"]
    np.random.set_state((np_state[0], np_state[1].cpu().numpy().astype(np.uint32),
                         np_state[2], np_state[3], np_state[4]))
    generator.set_state(state["loader"].cpu())
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def require_empty_dir(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output already contains files: {path}. Choose another --out.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["resnet", "plain"], default="resnet")
    p.add_argument("--normalization", choices=["batchnorm", "none"], default="batchnorm")
    p.add_argument("--gamma", type=float, default=0.005)
    p.add_argument("--regularization", choices=["paper_l2", "weight_decay"], default="paper_l2")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--milestones", nargs="+", type=int, default=[100, 150])
    p.add_argument("--lr-factor", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-root", default="data")
    p.add_argument("--download", action="store_true")
    p.add_argument("--no-augmentation", action="store_true")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", action="store_true", help="Optional CUDA mixed precision; off by default")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--metric-split", choices=["train", "test"], default="test")
    p.add_argument("--metric-samples", type=int, default=1000, help="0 means the entire selected split")
    p.add_argument("--metric-seed", type=int, default=2026)
    p.add_argument("--metric-batch-size", type=int, default=16)
    p.add_argument("--lss-every", type=int, default=10, help="0 disables intermediate LSS")
    p.add_argument("--ots-every", type=int, default=0, help="0: final only; 1: OTS and LSS each epoch")
    p.add_argument("--initial-geometry", action="store_true", help="Measure epoch 0 before training")
    p.add_argument("--log-every", type=int, default=25, help="Training-batch progress interval")
    p.add_argument("--cpu-threads", type=int, default=0, help="0 keeps PyTorch's default")
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--skip-final-geometry", action="store_true")
    p.add_argument("--keep-features", action="store_true")
    p.add_argument("--out", default=None)
    p.add_argument("--resume", default=None, help="Load saved settings and continue from last.pt")
    return p


def prune_history(path, epoch):
    if not path.exists():
        return
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["epoch"]) <= epoch]
    if rows:
        write_csv(path, rows)
    else:
        path.unlink()


def _train(args):
    checkpoint = None
    if args.resume:
        allowed = {"--resume", "--device", "--workers", "--data-root", "--download"}
        provided = {"--resume"}  # 新入口恢复时只使用检查点中的参数。
        if provided - allowed:
            raise ValueError("Resume restores saved hyperparameters; only device/workers/data-root/download may change")
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        saved = vars(parser().parse_args([]))
        saved.update(checkpoint["train_config"])
        saved["out"] = str(Path(args.resume).resolve().parent)
        saved["resume"] = args.resume
        for name in ["device", "workers", "data_root", "download"]:
            if "--" + name.replace("_", "-") in provided:
                saved[name] = getattr(args, name)
        args = argparse.Namespace(**saved)
        print("Restored training settings from checkpoint.", flush=True)
    if args.epochs < 1 or args.lr <= 0 or args.gamma < 0 or not 0 <= args.momentum < 1:
        raise ValueError("Invalid epochs/lr/gamma/momentum")
    if (args.checkpoint_every < 1 or args.lss_every < 0 or args.ots_every < 0
            or args.log_every < 1 or args.cpu_threads < 0 or not 0 < args.lr_factor <= 1):
        raise ValueError("Invalid checkpoint/LSS interval or LR factor")
    if sorted(set(args.milestones)) != args.milestones or min(args.milestones) < 1:
        raise ValueError("Milestones must be positive, sorted, and distinct")
    device = choose_device(args.device)
    if args.cpu_threads:
        torch.set_num_threads(args.cpu_threads)
    if args.amp and device.type != "cuda":
        raise ValueError("--amp requires a CUDA device")
    seed_everything(args.seed, args.deterministic)
    if args.out is None:
        args.out = f"runs/{args.model}_gamma{args.gamma:g}_seed{args.seed}"
    output = Path(args.out)
    if checkpoint is None:
        require_empty_dir(output)
    global _ACTIVE_OUTPUT
    _ACTIVE_OUTPUT = output
    live = {"phase": "loading", "pid": os.getpid(), "epoch": 0, "epochs": args.epochs,
            "model": args.model, "gamma": args.gamma, "regularization": args.regularization,
            "device": str(device), "metric_samples": args.metric_samples,
            "metric_split": args.metric_split, "stages": [], "batch": 0, "batches": 0}
    if checkpoint and (output / "status.json").exists():
        previous = json.loads((output / "status.json").read_text(encoding="utf-8"))
        live["stages"] = [r for r in previous.get("stages", [])
                          if r.get("metric_epoch", 0) <= checkpoint["epoch"]]

    def status(**values):
        live.update(values)
        live["updated_at"] = datetime.now(timezone.utc).isoformat()
        # A single writer atomically replaces the status snapshot for live readers.
        temp = output / "status.tmp.json"
        write_json(temp, live)
        for attempt in range(3):
            try:
                temp.replace(output / "status.json")
                break
            except PermissionError:
                # A Windows reader can briefly hold the old snapshot open.
                if attempt == 2:
                    print("Live status reader is busy; retrying at the next update.", flush=True)
                else:
                    time.sleep(0.02)

    status()
    generator = torch.Generator().manual_seed(args.seed)
    train_set = cifar_dataset(args.data_root, True, not args.no_augmentation, args.download)
    clean_train = cifar_dataset(args.data_root, True)
    test_set = cifar_dataset(args.data_root, False, download=args.download)
    train_loader = make_loader(train_set, args.batch_size, args.workers, device, True, generator)
    train_eval = make_loader(clean_train, args.batch_size, args.workers, device)
    test_loader = make_loader(test_set, args.batch_size, args.workers, device)
    metric_set = clean_train if args.metric_split == "train" else test_set
    selected = sample_indices(len(metric_set), args.metric_samples, args.metric_seed)
    metric_loader = make_loader(IndexedSubset(metric_set, selected), args.metric_batch_size,
                               args.workers, device)
    config = ModelConfig(kind=args.model, normalization=args.normalization)
    model = GeodesicNet(config).to(device)
    optimizer = torch.optim.SGD(optimizer_groups(model, args.gamma, args.regularization),
                                lr=args.lr, momentum=args.momentum)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, args.milestones, args.lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    start_epoch = 0
    if checkpoint:
        if checkpoint["model_config"] != config.to_dict():
            raise ValueError("Model configuration mismatch")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        restore_rng(checkpoint["rng"], generator)
        start_epoch = checkpoint["epoch"]
        prune_history(output / "training.csv", start_epoch)
        prune_history(output / "lss_history.csv", start_epoch)
        prune_history(output / "ots_history.csv", start_epoch)
    write_json(output / "config.json", {"train": vars(args), "model": config.to_dict(),
               "effective_sgd_weight_decay": optimizer.param_groups[0]["weight_decay"],
               "environment": environment_info(), "checkpoint_selection": "fixed final epoch"})
    status(initial_lr=args.lr, lr=optimizer.param_groups[0]["lr"],
           effective_sgd_weight_decay=optimizer.param_groups[0]["weight_decay"])
    print(f"Optimizer: SGD initial_lr={args.lr:g} "
          f"weight_decay={optimizer.param_groups[0]['weight_decay']:g} "
          f"momentum={args.momentum:g}; milestones={args.milestones}, factor={args.lr_factor:g}",
          flush=True)

    def measure_epoch(epoch):
        status(phase="geometry", epoch=epoch, geometry_stage=0)

        def on_stage(k, row):
            rows = {r["stage"]: r for r in live["stages"]}
            rows[k + 1] = {**row, "metric_epoch": epoch}
            status(stages=[rows[s] for s in sorted(rows)], geometry_stage=k + 1)

        measured = evaluate_geometry(model, metric_loader, device,
            output / "live_geometry" / f"epoch_{epoch:04d}",
            metadata={"split": args.metric_split, "seed": args.seed, "metric_seed": args.metric_seed,
                      "gamma": args.gamma, "regularization": args.regularization,
                      "model": args.model, "epoch": epoch, "model_config": config.to_dict()},
            on_stage=on_stage)
        history = [{"epoch": epoch, **r} for r in measured]
        write_csv(output / "ots_history.csv", history, append=True)
        status(last_metrics_epoch=epoch)
        return measured

    if args.initial_geometry and checkpoint is None:
        measure_epoch(0)
    for epoch in range(start_epoch + 1, args.epochs + 1):
        started = time.perf_counter()
        model.train()
        loss_sum, correct, count = 0.0, 0, 0
        lr = optimizer.param_groups[0]["lr"]
        status(phase="training", epoch=epoch, batch=0, batches=len(train_loader), lr=lr)
        for batch_index, (images, labels) in enumerate(train_loader, start=1):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.amp):
                logits = model(images)
                loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * labels.numel()
            correct += int((logits.argmax(1) == labels).sum())
            count += labels.numel()
            if batch_index == 1 or batch_index % args.log_every == 0 or batch_index == len(train_loader):
                elapsed = time.perf_counter() - started
                speed = count / elapsed
                status(batch=batch_index, train_ce=loss_sum/count,
                       train_accuracy_percent=100*correct/count, images_per_second=speed,
                       epoch_training_eta_seconds=(len(train_set)-count)/speed)
                print(f"Epoch {epoch}/{args.epochs} batch {batch_index}/{len(train_loader)} "
                      f"CE={loss_sum/count:.4f} train={100*correct/count:.2f}% "
                      f"speed={speed:.1f} img/s", flush=True)
        scheduler.step()
        status(phase="test_accuracy")
        test = accuracy(model, test_loader, device)
        row = {"epoch": epoch, "lr": lr, "online_train_ce": loss_sum / count,
               "online_train_accuracy_percent": 100 * correct / count,
               "test_ce": test["cross_entropy"], "test_accuracy_percent": test["accuracy_percent"],
               "seconds": time.perf_counter() - started}
        write_csv(output / "training.csv", [row], append=True)
        print(f"Epoch {epoch}/{args.epochs} lr={lr:g} train={100*correct/count:.2f}% "
              f"test={test['accuracy_percent']:.2f}%", flush=True)
        status(test_accuracy_percent=test["accuracy_percent"], test_ce=test["cross_entropy"])
        ots_due = args.ots_every and (epoch == 1 or epoch % args.ots_every == 0 or epoch == args.epochs)
        if ots_due:
            measured = measure_epoch(epoch)
            line_keys = ["stage", "shape", "dimension", "n_segments", "n_samples"]
            rows = [{"epoch": epoch, **{k: v for k, v in r.items()
                    if k in line_keys or k.startswith(("lss_", "lsr_"))}} for r in measured]
            write_csv(output / "lss_history.csv", rows, append=True)
        elif args.lss_every and (epoch == 1 or epoch % args.lss_every == 0 or epoch == args.epochs):
            collected = collect(model, metric_loader, device)
            rows = [{"epoch": epoch, **r} for r in stage_line_rows(collected, model)]
            write_csv(output / "lss_history.csv", rows, append=True)
            print("  LSS: " + ", ".join(f"stage {r['stage']}={r['lss_mean']:.4g}" for r in rows), flush=True)
        if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
            save_checkpoint(output / "last.pt", {
                "format_version": 1, "epoch": epoch, "model_config": config.to_dict(),
                "train_config": vars(args), "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "rng": rng_state(generator)})
        status(phase="epoch_complete", completed_epoch=epoch,
               epoch_total_seconds=time.perf_counter()-started)
    status(phase="final_evaluation")
    final_accuracy = {"train": accuracy(model, train_eval, device),
                      "test": accuracy(model, test_loader, device)}
    write_json(output / "accuracy.json", final_accuracy)
    if not args.skip_final_geometry:
        geometry_output = output / "geometry"
        if (geometry_output / "summary.json").exists():
            print("Final geometry already exists; use evaluate.py with a new output directory to recompute.")
        else:
            evaluate_geometry(model, metric_loader, device, geometry_output,
                              metadata={"split": args.metric_split, "seed": args.seed,
                              "metric_seed": args.metric_seed, "gamma": args.gamma,
                              "regularization": args.regularization, "model": args.model,
                              "epoch": args.epochs, "accuracy": final_accuracy,
                              "model_config": config.to_dict(), "train_config": vars(args),
                              "environment": environment_info()},
                              keep_features=args.keep_features)
    status(phase="complete", completed_epoch=args.epochs,
           final_accuracy=final_accuracy, test_accuracy_percent=final_accuracy["test"]["accuracy_percent"])
    print(f"Finished. Outputs: {output.resolve()}")



def prepare_config(config):
    config = dict(config)
    root = Path(__file__).resolve().parent
    for key in ['data_root', 'output']:
        config[key] = str((root / config[key]).resolve())
    return config




def run(config, resume=False, device=None):
    config = prepare_config(config)
    args = parser().parse_args([])
    mapping = {'output': 'out', 'weight_decay': 'gamma'}
    for key, value in config.items():
        name = mapping.get(key, key)
        if not hasattr(args, name):
            raise ValueError(f'Unknown configuration: {key}')
        setattr(args, name, value)
    args.regularization = 'weight_decay'
    if device is not None:
        args.device = device
    if resume:
        args.resume = str(Path(config['output']) / 'last.pt')
    _train(args)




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
