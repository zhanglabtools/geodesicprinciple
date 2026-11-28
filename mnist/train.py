"""MNIST：数据、训练、评估与绘图。启动：python train.py。"""


from __future__ import annotations
import argparse
import json
import math
import random
import warnings
from pathlib import Path
from typing import Iterable
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import datasets, transforms
from model import ARCHITECTURES, GeodesicMLP
from metric import (weight_energy_terms, empirical_energy_terms, _aggregate_weight_energy, model_outer_weight_energy_diagnostics, line_shape_scores, evaluate, score_trajectory, optimal_assignment_score, model_optimal_transport_score, projected_trajectory)


def seed_everything(seed: int, seed_cuda: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible comparisons."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if seed_cuda:
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def subset_dataset(dataset: Dataset, limit: int | None, seed: int) -> Dataset:
    if limit is None or limit >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:limit].tolist()
    return Subset(dataset, indices)


def balanced_images(dataset: Dataset, per_class: int) -> tuple[Tensor, Tensor]:
    """Select a deterministic, class-balanced trajectory visualization set."""
    buckets: list[list[Tensor]] = [[] for _ in range(10)]
    for image, label in dataset:
        class_id = int(label)
        if len(buckets[class_id]) < per_class:
            buckets[class_id].append(image)
        if all(len(bucket) >= per_class for bucket in buckets):
            break
    if not all(buckets):
        raise RuntimeError("The selected dataset does not contain every MNIST class")

    images: list[Tensor] = []
    labels: list[int] = []
    for class_id, bucket in enumerate(buckets):
        images.extend(bucket)
        labels.extend([class_id] * len(bucket))
    return torch.stack(images), torch.tensor(labels, dtype=torch.long)


def random_images(dataset: Dataset, count: int, seed: int) -> Tensor:
    count = min(count, len(dataset))
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    return torch.stack([dataset[index][0] for index in indices])


def synthetic_mnist_datasets(
    train_count: int, test_count: int, seed: int
) -> tuple[TensorDataset, TensorDataset]:
    """Create learnable MNIST-shaped data for an offline pipeline smoke test."""
    generator = torch.Generator().manual_seed(seed)
    prototypes = torch.rand(10, 1, 28, 28, generator=generator)

    def make_dataset(count: int) -> TensorDataset:
        labels = torch.arange(count, dtype=torch.long) % 10
        permutation = torch.randperm(count, generator=generator)
        labels = labels[permutation]
        noise = 0.12 * torch.randn(count, 1, 28, 28, generator=generator)
        images = (prototypes[labels] + noise).clamp(0.0, 1.0)
        return TensorDataset(images, labels)

    return make_dataset(train_count), make_dataset(test_count)


def build_optimizer(
    model: nn.Module, optimizer_name: str, learning_rate: float, weight_decay: float
) -> torch.optim.Optimizer:
    if optimizer_name == "adam":
        # Adam's coupled weight_decay implements an L2 penalty, unlike AdamW.
        return torch.optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
    if optimizer_name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=0.9,
            weight_decay=weight_decay,
        )
    raise ValueError(f"Unknown optimizer: {optimizer_name}")


def train_one(
    model: GeodesicMLP,
    train_loader: DataLoader,
    test_loader: DataLoader,
    probe_images: Tensor,
    device: torch.device,
    epochs: int,
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float,
    checkpoint_path: Path,
) -> list[dict[str, float]]:
    model.to(device)
    optimizer = build_optimizer(model, optimizer_name, learning_rate, weight_decay)
    criterion = nn.CrossEntropyLoss()
    history: list[dict[str, float]] = []
    best_accuracy = -math.inf
    initial_weight_energy = model_outer_weight_energy_diagnostics(
        model, probe_images, device
    )["aggregate"]
    # Weight-collapse detection should depend only on W1, not on changes in
    # the sampled activations that define empirical G.
    initial_outer_energy = float(initial_weight_energy["isotropic_energy"])

    if optimizer_name == "adam" and weight_decay > 0:
        print(
            "warning: coupled Adam L2 can collapse a deep plain ReLU network; "
            "SGD (the default) is recommended for the paper's L2 objective",
            flush=True,
        )

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_count = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Training loss became non-finite. Lower --learning-rate "
                    "or use the default SGD optimizer."
                )
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * labels.numel()
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_count += labels.numel()

        test_loss, test_accuracy = evaluate(model, test_loader, device)
        lss, lsr = score_trajectory(model, probe_images, device)
        weight_energy = model_outer_weight_energy_diagnostics(
            model, probe_images, device
        )["aggregate"]
        retained_energy = (
            weight_energy["isotropic_energy"] / initial_outer_energy
            if initial_outer_energy > 1e-30
            else 0.0
        )
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss_sum / train_count,
            "train_accuracy": train_correct / train_count,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "lss": lss,
            "lsr": lsr,
            "weight_energy_frobenius_term": weight_energy["frobenius_term"],
            "weight_energy_ones_term": weight_energy["ones_term"],
            "weight_energy_anisotropic_term": weight_energy["anisotropic_term"],
            "weight_energy_isotropic": weight_energy["isotropic_energy"],
            "weight_energy_total": weight_energy["total_energy"],
            "weight_energy_ones_to_fro_ratio": weight_energy["ones_to_fro_ratio"],
            "weight_energy_anisotropic_to_isotropic_ratio": weight_energy[
                "anisotropic_to_isotropic_ratio"
            ],
            "weight_energy_ones_fraction_of_total": weight_energy[
                "ones_fraction_of_total"
            ],
            "weight_energy_retained_fraction": retained_energy,
        }
        history.append(row)
        print(
            f"epoch={epoch:03d} "
            f"train_acc={row['train_accuracy']:.4f} "
            f"test_acc={test_accuracy:.4f} LSS={lss:.4f} LSR={lsr:.4f} "
            f"E_fro={weight_energy['frobenius_term']:.6g} "
            f"E_ones={weight_energy['ones_term']:.6g} "
            f"E_aniso={weight_energy['anisotropic_term']:.6g} "
            f"E_total={weight_energy['total_energy']:.6g} "
            f"E_ones/E_fro={weight_energy['ones_to_fro_ratio']:.6g} "
            f"E_iso/E_iso_init={retained_energy:.6g}",
            flush=True,
        )

        if epoch >= 2 and row["train_accuracy"] < 0.2 and retained_energy < 1e-8:
            raise RuntimeError(
                "The outer weights collapsed to zero. Use --optimizer sgd "
                "(recommended), lower --weight-decays, or reduce the depth."
            )

        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            torch.save(model.state_dict(), checkpoint_path)

    try:
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch < 2.0 compatibility.
        state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    return history


def plot_trajectories(
    runs: list[dict],
    architectures: list[str],
    weight_decays: list[float],
    labels: Tensor,
    output_path: Path,
) -> None:
    rows = len(weight_decays)
    columns = len(architectures)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(6.0 * columns, 5.0 * rows),
        squeeze=False,
        constrained_layout=True,
    )
    color_map = plt.get_cmap("tab10")
    labels_np = labels.numpy()
    by_condition = {(run["weight_decay"], run["architecture"]): run for run in runs}

    for row_index, weight_decay in enumerate(weight_decays):
        for column_index, architecture in enumerate(architectures):
            axis = axes[row_index, column_index]
            run = by_condition[(weight_decay, architecture)]
            tracks = run["projected_trajectory"]
            for sample_index, track in enumerate(tracks):
                axis.plot(
                    track[:, 0],
                    track[:, 1],
                    color=color_map(labels_np[sample_index]),
                    linewidth=0.8,
                    alpha=0.75,
                )
            axis.set_title(f"{architecture} | weight decay={weight_decay:g}")
            axis.set_xlabel("random projection 1")
            axis.set_ylabel("random projection 2")
            axis.text(
                0.03,
                0.97,
                f"LSS={run['lss']:.3f}\nOTS={run['ots']:.3f}",
                transform=axis.transAxes,
                va="top",
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
            )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_histories(runs: list[dict], output_path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.5), constrained_layout=True)
    for run in runs:
        history = run["history"]
        epochs = [int(row["epoch"]) for row in history]
        label = f"{run['architecture']}, wd={run['weight_decay']:g}"
        axes[0].plot(
            epochs,
            [row["test_accuracy"] for row in history],
            marker="o",
            markersize=3,
            label=label,
        )
        axes[1].plot(
            epochs,
            [row["lss"] for row in history],
            marker="o",
            markersize=3,
            label=label,
        )
        axes[2].plot(
            epochs,
            [row["weight_energy_ones_to_fro_ratio"] for row in history],
            marker="o",
            markersize=3,
            label=label,
        )
    axes[0].set(title="Test accuracy", xlabel="epoch", ylabel="accuracy")
    axes[1].set(title="Line-shape score", xlabel="epoch", ylabel="LSS (lower is straighter)")
    axes[2].set(
        title="Relative weight-energy term",
        xlabel="epoch",
        ylabel=r"$E_{ones}/E_{fro}$ (outer $W_1$ only)",
    )
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_energy_terms(runs: list[dict], output_path: Path) -> None:
    """Plot the three outer-W1 energy contributions over training."""
    fields = (
        ("weight_energy_frobenius_term", r"$E_{fro}$"),
        ("weight_energy_ones_term", r"$E_{ones}$"),
        ("weight_energy_anisotropic_term", r"$E_{aniso}$"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.5), constrained_layout=True)
    for run in runs:
        history = run["history"]
        epochs = [int(row["epoch"]) for row in history]
        label = f"{run['architecture']}, wd={run['weight_decay']:g}"
        for axis, (field, title) in zip(axes, fields):
            axis.plot(
                epochs,
                [row[field] for row in history],
                marker="o",
                markersize=3,
                label=label,
            )
            axis.set(title=title, xlabel="epoch", ylabel="aggregate outer-W1 energy")
    axes[2].axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def condition_name(architecture: str, weight_decay: float) -> str:
    return f"{architecture}_wd_{weight_decay:.0e}".replace("+", "")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architectures", nargs="+", choices=ARCHITECTURES, default=list(ARCHITECTURES))
    parser.add_argument("--weight-decays", nargs="+", type=float, default=[5e-4])
    parser.add_argument("--width", type=int, default=1000)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--optimizer", choices=("adam", "sgd"), default="sgd")
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--trajectory-per-class", type=int, default=10)
    parser.add_argument("--probe-per-class", type=int, default=20)
    parser.add_argument("--ot-samples", type=int, default=512)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/mnist_geodesic"))
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--synthetic-data",
        action="store_true",
        help="use learnable MNIST-shaped fake data only for an offline pipeline test",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="1 epoch, width 128, and small subsets for a fast end-to-end smoke test",
    )
    return parser.parse_args(argv)


def choose_device(requested: str) -> torch.device:
    if requested in {"cpu", "mps"}:
        return torch.device(requested)

    cuda_error: str | None = None
    if not torch.cuda.is_available():
        cuda_error = "CUDA is not available in this PyTorch installation"
    else:
        try:
            # Suppress PyTorch's long generic compatibility warning so that we
            # can report the exact GPU/wheel mismatch and the project command
            # that fixes it.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                capability = torch.cuda.get_device_capability(0)
                device_name = torch.cuda.get_device_name(0)
            required_arch = f"sm_{capability[0]}{capability[1]}"
            built_arches = torch.cuda.get_arch_list()
            has_native_kernel = any(
                arch == required_arch or arch.startswith(f"{required_arch}a")
                for arch in built_arches
            )
            if built_arches and not has_native_kernel:
                cuda_error = (
                    f"{device_name} requires {required_arch}, but "
                    f"torch {torch.__version__} contains {', '.join(built_arches)}. "
                    "See README.md to install a matching PyTorch CUDA build in an "
                    "isolated environment"
                )
            else:
                # is_available() can still be true when a CUDA runtime or
                # driver problem prevents real kernels from executing.
                probe = torch.ones(1, device="cuda")
                _ = (probe + 1).cpu()
                return torch.device("cuda")
        except Exception as error:
            cuda_error = str(error)

    if requested == "cuda":
        raise RuntimeError(f"CUDA requested but unusable: {cuda_error}")
    if cuda_error:
        print(f"warning: {cuda_error}; falling back to CPU", flush=True)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def validate_positive(values: Iterable[float], name: str, allow_zero: bool = False) -> None:
    invalid = [value for value in values if value < 0 or (value == 0 and not allow_zero)]
    if invalid:
        relation = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must contain only {relation} values: {invalid}")


def _train(args) -> None:
    if args.quick:
        args.width = min(args.width, 128)
        args.epochs = 1
        args.train_limit = min(args.train_limit or 4096, 4096)
        args.test_limit = min(args.test_limit or 1024, 1024)
        args.trajectory_per_class = min(args.trajectory_per_class, 3)
        args.probe_per_class = min(args.probe_per_class, 5)
        args.ot_samples = min(args.ot_samples, 128)

    validate_positive(args.weight_decays, "weight decays", allow_zero=True)
    validate_positive([args.width, args.blocks, args.epochs, args.batch_size], "size arguments")
    validate_positive(
        [args.trajectory_per_class, args.probe_per_class, args.ot_samples],
        "metric sample sizes",
    )
    if args.train_limit is not None:
        validate_positive([args.train_limit], "train limit")
    if args.test_limit is not None:
        validate_positive([args.test_limit], "test limit")
    if args.num_workers < 0:
        raise ValueError("num-workers must be non-negative")
    learning_rate = args.learning_rate
    if learning_rate is None:
        learning_rate = 1e-3 if args.optimizer == "adam" else 5e-2

    device = choose_device(args.device)
    seed_everything(args.seed, seed_cuda=device.type == "cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device} output_dir={args.output_dir.resolve()}", flush=True)

    if args.synthetic_data:
        synthetic_train_count = args.train_limit or 4096
        synthetic_test_count = args.test_limit or 1024
        full_train, full_test = synthetic_mnist_datasets(
            synthetic_train_count, synthetic_test_count, args.seed
        )
    else:
        transform = transforms.ToTensor()
        full_train = datasets.MNIST(
            args.data_dir, train=True, download=args.download, transform=transform
        )
        full_test = datasets.MNIST(
            args.data_dir, train=False, download=args.download, transform=transform
        )
    train_dataset = subset_dataset(full_train, args.train_limit, args.seed)
    test_dataset = subset_dataset(full_test, args.test_limit, args.seed + 1)

    pin_memory = device.type == "cuda"
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    probe_images, _ = balanced_images(test_dataset, args.probe_per_class)
    trajectory_images, trajectory_labels = balanced_images(
        test_dataset, args.trajectory_per_class
    )
    ot_images = random_images(test_dataset, args.ot_samples, args.seed + 2)
    projection_generator = torch.Generator().manual_seed(args.seed + 3)
    projection = torch.randn(
        args.width, 2, generator=projection_generator
    ) / math.sqrt(args.width)

    runs: list[dict] = []
    for weight_decay in args.weight_decays:
        for architecture in args.architectures:
            print(f"\n=== {architecture} | weight_decay={weight_decay:g} ===", flush=True)
            # The same seed gives both architectures comparable initial linear maps.
            seed_everything(args.seed, seed_cuda=device.type == "cuda")
            train_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                shuffle=True,
                generator=torch.Generator().manual_seed(args.seed),
                num_workers=args.num_workers,
                pin_memory=pin_memory,
            )
            model = GeodesicMLP(
                width=args.width,
                blocks=args.blocks,
                architecture=architecture,
            )
            checkpoint_path = args.output_dir / f"{condition_name(architecture, weight_decay)}.pt"
            history = train_one(
                model=model,
                train_loader=train_loader,
                test_loader=test_loader,
                probe_images=probe_images,
                device=device,
                epochs=args.epochs,
                optimizer_name=args.optimizer,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                checkpoint_path=checkpoint_path,
            )
            test_loss, test_accuracy = evaluate(model, test_loader, device)
            lss, lsr = score_trajectory(model, trajectory_images, device)
            ots = model_optimal_transport_score(model, ot_images, device)
            weight_energy = model_outer_weight_energy_diagnostics(
                model, probe_images, device
            )
            projected = projected_trajectory(
                model, trajectory_images, projection, device
            )
            runs.append(
                {
                    "architecture": architecture,
                    "weight_decay": weight_decay,
                    "test_loss": test_loss,
                    "test_accuracy": test_accuracy,
                    "lss": lss,
                    "lsr": lsr,
                    "ots": ots,
                    "outer_weight_energy": weight_energy,
                    "history": history,
                    "checkpoint": str(checkpoint_path.resolve()),
                    "projected_trajectory": projected,
                }
            )
            print(
                f"final test_acc={test_accuracy:.4f} LSS={lss:.4f} "
                f"LSR={lsr:.4f} OTS={ots:.4f}\n"
                f"outer-W1 weight energy: "
                f"E_fro={weight_energy['aggregate']['frobenius_term']:.6g}, "
                f"E_ones={weight_energy['aggregate']['ones_term']:.6g}, "
                f"E_aniso={weight_energy['aggregate']['anisotropic_term']:.6g}, "
                f"E_total={weight_energy['aggregate']['total_energy']:.6g}, "
                f"E_aniso/E_iso="
                f"{weight_energy['aggregate']['anisotropic_to_isotropic_ratio']:.6g}, "
                f"E_ones/E_fro="
                f"{weight_energy['aggregate']['ones_to_fro_ratio']:.6g}, "
                f"E_ones/E_total="
                f"{weight_energy['aggregate']['ones_fraction_of_total']:.6g}",
                flush=True,
            )

    plot_trajectories(
        runs,
        architectures=args.architectures,
        weight_decays=args.weight_decays,
        labels=trajectory_labels,
        output_path=args.output_dir / "trajectories.png",
    )
    plot_histories(runs, args.output_dir / "training_curves.png")
    plot_energy_terms(runs, args.output_dir / "energy_terms.png")

    serializable_runs = [
        {key: value for key, value in run.items() if key != "projected_trajectory"}
        for run in runs
    ]
    result = {
        "paper": "arXiv:2102.09235v3",
        "config": {
            "architectures": args.architectures,
            "weight_decays": args.weight_decays,
            "width": args.width,
            "blocks": args.blocks,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "optimizer": args.optimizer,
            "learning_rate": learning_rate,
            "initialization": (
                "kaiming_normal_relu_hidden+xavier_normal_classifier; "
                "ResNet outer branch weights scaled by 1/block_count"
            ),
            "seed": args.seed,
            "train_samples": len(train_dataset),
            "test_samples": len(test_dataset),
            "energy_probe_samples": len(probe_images),
            "ot_samples": len(ot_images),
            "synthetic_data": args.synthetic_data,
        },
        "runs": serializable_runs,
    }
    with (args.output_dir / "results.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(f"\nSaved experiment artifacts to {args.output_dir.resolve()}", flush=True)



def prepare_config(config):
    config = dict(config)
    root = Path(__file__).resolve().parent
    for key in ['data_root', 'output']:
        config[key] = str((root / config[key]).resolve())
    return config




def run(config, resume=False, device=None):
    if resume:
        raise ValueError('选定的历史 MNIST 实现不支持断点恢复，请更换 output 从头运行')
    config = prepare_config(config)
    output = Path(config['output'])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('output 目录非空，请选择新目录以免覆盖结果')
    args = parse_args([])
    mapping = {'data_root': 'data_dir', 'output': 'output_dir', 'lr': 'learning_rate',
               'workers': 'num_workers', 'weight_decay': 'weight_decays'}
    for key, value in config.items():
        name = mapping.get(key, key)
        if not hasattr(args, name):
            raise ValueError(f'Unknown configuration: {key}')
        if key == 'weight_decay':
            value = [value]
        if key in ['data_root', 'output']:
            value = Path(value)
        setattr(args, name, value)
    if device is not None:
        args.device = device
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
