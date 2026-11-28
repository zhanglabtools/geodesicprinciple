"""OTS/LSS：使用完整特征，核心公式与原实验相同。"""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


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
def evaluate_geometry(model, loader, device, output):
    """逐批采集轨迹；端点暂存磁盘，最后对所有样本做一次全局 OT。"""
    import csv
    import math
    import shutil
    from pathlib import Path
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    n = len(loader.dataset)
    needed = 8 * n * sum(math.prod(s) for s in model.stage_shapes)
    if shutil.disk_usage(output).free < needed + 2 * 1024**3:
        raise OSError('指标计算需要约 %.1f GiB 可用磁盘空间' % (needed / 1024**3 + 2))
    model.eval()
    endpoints, paths = [], []
    scores = [dict(lss=[], lsr=[], zero_step=[]) for _ in range(4)]
    sample_ids, labels = [], []
    try:
        for k, shape in enumerate(model.stage_shapes):
            pair = [output / f'temp_stage{k+1}_{tag}.npy' for tag in ['input', 'output']]
            paths.append(pair)
            endpoints.append([np.lib.format.open_memmap(p, mode='w+', dtype=np.float32,
                              shape=(n, math.prod(shape))) for p in pair])
        offset = 0
        for images, targets, ids in loader:
            batch = slice(offset, offset + len(images))
            def observe(k, points):
                values = line_scores(points)
                for name in scores[k]:
                    scores[k][name].append(values[name])
                endpoints[k][0][batch] = points[0].flatten(1).cpu().numpy()
                endpoints[k][1][batch] = points[-1].flatten(1).cpu().numpy()
            model(images.to(device), observer=observe)  # FP32，不使用 autocast。
            sample_ids.extend(ids.tolist())
            labels.extend(targets.tolist())
            offset += len(images)
    finally:
        for pair in endpoints:
            for array in pair:
                array.flush()
                array._mmap.close()
    if offset != n or len(set(sample_ids)) != n:
        raise ValueError('指标样本必须完整且不重复')
    np.savez_compressed(output / 'samples.npz', sample_ids=sample_ids, labels=labels)
    rows = []
    for k, pair in enumerate(paths):
        row = dict(stage=k+1, dimension=math.prod(model.stage_shapes[k]),
                   n_segments=model.stage_segments[k], n_samples=n)
        values = {name: np.concatenate(parts) for name, parts in scores[k].items()}
        np.savez_compressed(output / f'stage{k+1}_lines.npz', **values)
        for name in ['lss', 'lsr']:
            row.update({f'{name}_{key}': value for key, value in summarize(values[name]).items()})
        x, y = [np.load(p, mmap_mode='r') for p in pair]
        try:
            ot = transport_score(x, y)
        finally:
            x._mmap.close()
            y._mmap.close()
        np.savez_compressed(output / f'stage{k+1}_assignment.npz',
                            permutation=ot.pop('permutation'), sample_ids=sample_ids)
        row.update(ot)
        rows.append(row)
        for p in pair:
            p.unlink()  # 只清理本轮生成的两个临时端点文件。
        print(f'Stage {k+1}: OTS={row["ots"]:.4f}, LSS={row["lss_mean"]:.6f}', flush=True)
    with (output / 'metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
