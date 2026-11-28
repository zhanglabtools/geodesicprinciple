"""CIFAR-10 四空间：完整特征 LSS/LSR、全局 OTS 与指标保存。"""


import csv
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.optimize import linear_sum_assignment


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(value), indent=2, ensure_ascii=False,
                               allow_nan=False), encoding="utf-8")


def write_csv(path, rows, append=False):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not append or not path.exists() or path.stat().st_size == 0
    with path.open("a" if append else "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if header:
            writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def line_scores(points, eps=1e-12):
    """Return per-sample LSS and LSR for n+1 equally shaped tensors.

    Norms use every feature coordinate. Any zero-length step makes the paper's
    LSS undefined (NaN). Cancellation of nonzero unit steps gives +inf. We do
    not insert eps into the mathematical score or silently count failures as 1.
    """
    if len(points) < 2 or any(p.shape != points[0].shape for p in points):
        raise ValueError("Need at least two equally shaped trajectory points")
    if eps <= 0 or points[0].ndim < 2:
        raise ValueError("eps must be positive and points must include a batch axis")
    first = points[0].detach().flatten(1).to(torch.float64)
    if not torch.isfinite(first).all():
        raise ValueError("Non-finite trajectory")
    previous = first
    unit_sum = torch.zeros_like(first)
    path_length = torch.zeros(first.shape[0], device=first.device, dtype=first.dtype)
    invalid = torch.zeros(first.shape[0], device=first.device, dtype=torch.bool)
    for point in points[1:]:
        current = point.detach().flatten(1).to(torch.float64)
        if not torch.isfinite(current).all():
            raise ValueError("Non-finite trajectory")
        step = current - previous
        length = torch.linalg.vector_norm(step, dim=1)
        invalid |= length <= eps
        unit_sum += step / length.clamp_min(eps)[:, None]
        path_length += length
        previous = current
    result_length = torch.linalg.vector_norm(unit_sum, dim=1)
    chord = torch.linalg.vector_norm(previous - first, dim=1)
    lss = (len(points) - 1) / result_length
    lss[result_length <= eps] = torch.inf
    lss[invalid] = torch.nan
    lsr = path_length / chord
    lsr[(chord <= eps) & (path_length > eps)] = torch.inf
    lsr[(chord <= eps) & (path_length <= eps)] = torch.nan
    return {"lss": lss.cpu().numpy(), "lsr": lsr.cpu().numpy(),
            "zero_step": invalid.cpu().numpy()}


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    has_inf = np.isinf(values).any()
    return {
        "mean": float("inf") if has_inf else (float(finite.mean()) if finite.size else float("nan")),
        "finite_mean": float(finite.mean()) if finite.size else float("nan"),
        "finite_std": float(finite.std(ddof=0)) if finite.size else float("nan"),
        "finite_count": int(finite.size), "nan_count": int(np.isnan(values).sum()),
        "inf_count": int(np.isinf(values).sum()), "sample_count": int(values.size),
    }


def assignment_cost(x, y, row_chunk=256, feature_chunk=2048):
    """Build an m*m float64 assignment matrix with bounded feature scratch.

    Row/column terms in squared Euclidean costs cannot change a bijective
    optimum. Thus -2 (x-mean(x)) @ (y-mean(y)).T gives the same assignment as
    ||x_i-y_j||^2 and avoids cancellation from large offsets. Centering changes
    only separable row/column terms, not the OT objective's minimizers.
    """
    if x.shape != y.shape or x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError("Expected paired [m,d] endpoints, m>=2, d>=1")
    if min(row_chunk, feature_chunk) < 1:
        raise ValueError("Chunk sizes must be positive")
    m, d = x.shape
    cost = np.zeros((m, m), dtype=np.float64)
    for start in range(0, d, feature_chunk):
        stop = min(d, start + feature_chunk)
        a = np.array(x[:, start:stop], dtype=np.float64, copy=True)
        b = np.array(y[:, start:stop], dtype=np.float64, copy=True)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Non-finite endpoints")
        a -= a.mean(axis=0)
        b -= b.mean(axis=0)
        for row in range(0, m, row_chunk):
            end = min(m, row + row_chunk)
            cost[row:end] -= 2.0 * (a[row:end] @ b.T)
    return cost


def transport_score(x, y, row_chunk=256, feature_chunk=2048):
    """One exact global assignment on the selected sample set.

    y[i] must be the output corresponding to x[i]. The returned permutation
    maps each input row to an output row. Tied optima can have different OTS.
    """
    cost = assignment_cost(x, y, row_chunk, feature_chunk)
    rows, columns = linear_sum_assignment(cost)
    permutation = np.empty(x.shape[0], dtype=np.int64)
    permutation[rows] = columns
    optimal_cost, identity_cost = 0.0, 0.0
    for start in range(0, x.shape[1], feature_chunk):
        stop = min(x.shape[1], start + feature_chunk)
        a = np.asarray(x[:, start:stop], dtype=np.float64)
        b = np.asarray(y[:, start:stop], dtype=np.float64)
        identity_cost += np.square(a - b).sum()
        optimal_cost += np.square(a - b[permutation]).sum()
    m = len(permutation)
    return {"ots": float(np.mean(permutation == np.arange(m))),
            "fixed_points": int(np.sum(permutation == np.arange(m))),
            "n_samples": m, "permutation": permutation,
            "optimal_cost_mean": float(optimal_cost / m),
            "identity_cost_mean": float(identity_cost / m),
            "identity_is_optimal_within_tolerance": bool(np.isclose(
                optimal_cost, identity_cost, rtol=1e-9, atol=1e-12))}


@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    total, correct, loss = 0, 0, 0.0
    for batch in loader:
        x, y = batch[:2]
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        correct += int((logits.argmax(1) == y).sum())
        total += y.numel()
    if total == 0:
        raise ValueError("Empty evaluation dataset")
    return {"accuracy_percent": 100.0 * correct / total, "cross_entropy": loss / total,
            "n_samples": total}


@torch.inference_mode()
def collect(model, loader, device, output=None, eps=1e-12):
    """The loader must be an IndexedSubset with a sequential sampler.

    Each batch writes all four stages, but only endpoints are stored on disk.
    A single stage's trajectory is released before moving to the next stage.
    """
    from torch.utils.data import SequentialSampler
    if not isinstance(loader.sampler, SequentialSampler):
        raise ValueError("Metric loader must have shuffle=False")
    model.eval()
    n = len(loader.dataset)
    ids = np.empty(n, dtype=np.int64)
    labels = np.empty(n, dtype=np.int64)
    scores = [{"lss": np.empty(n), "lsr": np.empty(n),
               "zero_step": np.empty(n, dtype=bool)} for _ in range(4)]
    paths, maps = [], []
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        for k, shape in enumerate(model.stage_shapes):
            pair_paths = [output / f"stage_{k+1}_{tag}.npy" for tag in ("input", "output")]
            paths.append(pair_paths)
            maps.append([np.lib.format.open_memmap(p, mode="w+", dtype=np.float32,
                         shape=(n, int(np.prod(shape)))) for p in pair_paths])
    offset, correct = 0, 0
    try:
        for images, targets, batch_ids in loader:
            count = len(images)
            sl = slice(offset, offset + count)

            def observe(k, points):
                result = line_scores(points, eps)
                for name in scores[k]:
                    scores[k][name][sl] = result[name]
                if maps:
                    maps[k][0][sl] = points[0].detach().flatten(1).cpu().numpy()
                    maps[k][1][sl] = points[-1].detach().flatten(1).cpu().numpy()

            logits = model(images.to(device), observer=observe)
            correct += int((logits.argmax(1).cpu() == targets).sum())
            ids[sl], labels[sl] = batch_ids.numpy(), targets.numpy()
            offset += count
    finally:
        for pair in maps:
            for array in pair:
                array.flush()
                array._mmap.close()
    if offset != n or len(np.unique(ids)) != n:
        raise ValueError("Metric samples must be complete and unique")
    return {"scores": scores, "paths": paths, "sample_ids": ids, "labels": labels,
            "sample_accuracy_percent": 100 * correct / n}


def stage_line_rows(collected, model):
    rows = []
    for k, (score, shape) in enumerate(zip(collected["scores"], model.stage_shapes)):
        lss, lsr = summarize(score["lss"]), summarize(score["lsr"])
        row = {"stage": k + 1, "shape": "x".join(map(str, shape)),
               "dimension": int(np.prod(shape)),
               "n_segments": model.config.blocks_per_stage,
               "n_samples": len(collected["sample_ids"])}
        row.update({f"lss_{key}": value for key, value in lss.items() if key != "sample_count"})
        row.update({f"lsr_{key}": value for key, value in lsr.items() if key != "sample_count"})
        rows.append(row)
    return rows


def evaluate_geometry(model, loader, device, output, metadata=None, keep_features=False,
                      row_chunk=256, feature_chunk=2048, eps=1e-12, on_stage=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    features = output / "features"
    print(f"Collecting paired endpoints for {len(loader.dataset)} samples...", flush=True)
    collected = collect(model, loader, device, features, eps)
    np.savez_compressed(output / "samples.npz", sample_ids=collected["sample_ids"],
                        labels=collected["labels"])
    np.savez_compressed(output / "per_sample_lines.npz", **{
        f"stage_{k+1}_{name}": values for k, score in enumerate(collected["scores"])
        for name, values in score.items()})
    rows = stage_line_rows(collected, model)
    for k, (row, pair) in enumerate(zip(rows, collected["paths"])):
        print(f"Stage {k+1}: exact global assignment, d={row['dimension']}...", flush=True)
        x, y = [np.load(path, mmap_mode="r") for path in pair]
        try:
            ot = transport_score(x, y, row_chunk, feature_chunk)
        finally:
            x._mmap.close()
            y._mmap.close()
        permutation = ot.pop("permutation")
        np.savez_compressed(output / f"stage_{k+1}_assignment.npz",
                            permutation=permutation,
                            input_ids=collected["sample_ids"],
                            matched_output_ids=collected["sample_ids"][permutation])
        row.update({key: value for key, value in ot.items() if key != "n_samples"})
        print(f"  LSS={row['lss_mean']:.6g}  OTS={row['ots']:.6g}", flush=True)
        if on_stage is not None:
            on_stage(k, dict(row))
        if not keep_features:
            for path in pair:
                path.unlink()
    if not keep_features:
        features.rmdir()
    metadata = dict(metadata or {})
    metadata.update({"sample_accuracy_percent": collected["sample_accuracy_percent"],
                     "ots_solver": "scipy.optimize.linear_sum_assignment (Jonker-Volgenant)",
                     "cost_dtype": "float64", "metric_eps": eps,
                     "assignment_scope": "one global assignment per selected sample set and stage",
                     "ties": "Solver-selected optimum; OTS need not be unique for tied optima.",
                     "kept_features": keep_features})
    write_csv(output / "stage_metrics.csv", rows)
    write_json(output / "summary.json", {"metadata": metadata, "stages": rows})
    return rows
