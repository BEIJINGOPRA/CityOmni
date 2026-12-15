import argparse
import json
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn as nn

FLOW_D_IN = 40
HORIZON = 12
DEFAULT_LAGS = (288, 576, 864, 2016)
DEFAULT_SPATIAL_K = 8


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def time_features(t: Any) -> np.ndarray:
    arr = np.asarray(t, dtype=np.float64)
    frac_day = np.mod(arr, 288.0) / 288.0
    frac_week = np.mod(arr, 2016.0) / 2016.0
    feats = np.stack(
        [
            np.sin(2.0 * np.pi * frac_day),
            np.cos(2.0 * np.pi * frac_day),
            np.sin(2.0 * np.pi * frac_week),
            np.cos(2.0 * np.pi * frac_week),
        ],
        axis=-1,
    )
    return feats.astype(np.float32)


def _normalize_coords(sp_gt: np.ndarray) -> np.ndarray:
    coords = np.asarray(sp_gt, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(f'expected 2D coordinates with >= 2 columns, got shape {coords.shape}')
    coords = np.nan_to_num(coords[:, :2], nan=0.0, posinf=0.0, neginf=0.0)
    if len(coords) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    lo = np.min(coords, axis=0, keepdims=True)
    hi = np.max(coords, axis=0, keepdims=True)
    span = hi - lo
    safe_span = np.where(span > 1e-12, span, 1.0)
    normed = np.where(span > 1e-12, (coords - lo) / safe_span, 0.0)
    normed = np.clip(normed, 0.0, 1.0)
    return np.ascontiguousarray(normed, dtype=np.float32)


def compute_spatial_neighbors(
    sp_gt: np.ndarray,
    k: int = DEFAULT_SPATIAL_K,
) -> np.ndarray:
    k_int = int(k)
    if k_int < 1:
        raise ValueError(f'k must be at least 1, got {k_int}')
    coords = np.asarray(sp_gt, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(f'expected 2D coordinates with >= 2 columns, got shape {coords.shape}')
    coords = np.nan_to_num(coords[:, :2], nan=0.0, posinf=0.0, neginf=0.0)
    n = int(coords.shape[0])
    if n == 0:
        return np.zeros((0, k_int), dtype=np.int64)
    if n == 1:
        return np.zeros((1, k_int), dtype=np.int64)

    k_query = min(n, k_int + 1)
    tree = cKDTree(coords)
    _, raw_idx = tree.query(coords, k=k_query)
    idx = np.asarray(raw_idx, dtype=np.int64).reshape(n, k_query)

    self_ids = np.arange(n, dtype=np.int64)
    if k_query == k_int + 1 and np.all(idx[:, 0] == self_ids):
        return np.ascontiguousarray(idx[:, 1:], dtype=np.int64)

    nbrs = np.empty((n, k_int), dtype=np.int64)
    for i in range(n):
        others = idx[i][idx[i] != i]
        cnt = len(others)
        if cnt >= k_int:
            nbrs[i] = others[:k_int]
        else:
            nbrs[i, :cnt] = others
            nbrs[i, cnt:] = i
    return np.ascontiguousarray(nbrs, dtype=np.int64)


def compute_neighbor_series(
    x: np.ndarray,
    nbrs: np.ndarray,
    chunk_t: int = 4096,
) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float32)
    nbr_arr = np.asarray(nbrs, dtype=np.int64)
    if x_arr.ndim != 2:
        raise ValueError(f'expected 2D flow array, got shape {x_arr.shape}')
    t_len, n_nodes = int(x_arr.shape[0]), int(x_arr.shape[1])
    if nbr_arr.ndim != 2 or int(nbr_arr.shape[0]) != n_nodes:
        raise ValueError(f'nbrs shape {nbr_arr.shape} incompatible with num_nodes={n_nodes}')
    k = int(nbr_arr.shape[1])
    if t_len == 0 or n_nodes == 0 or k == 0:
        return np.zeros((t_len, n_nodes), dtype=np.float32)

    all_finite = bool(np.all(np.isfinite(x_arr)))
    nbr_x = np.empty((t_len, n_nodes), dtype=np.float32)
    step = max(1, int(chunk_t))
    for t0 in range(0, t_len, step):
        t1 = min(t0 + step, t_len)
        xb = x_arr[t0:t1]
        if all_finite:
            acc = np.zeros((t1 - t0, n_nodes), dtype=np.float64)
            for j in range(k):
                acc += xb[:, nbr_arr[:, j]]
            nbr_x[t0:t1] = (acc / float(k)).astype(np.float32)
        else:
            acc = np.zeros((t1 - t0, n_nodes), dtype=np.float64)
            cnt = np.zeros((t1 - t0, n_nodes), dtype=np.float64)
            for j in range(k):
                vals = xb[:, nbr_arr[:, j]]
                fin = np.isfinite(vals)
                acc += np.where(fin, vals, 0.0)
                cnt += fin.astype(np.float64)
            safe_cnt = np.where(cnt > 0.0, cnt, 1.0)
            nbr_x[t0:t1] = np.where(cnt > 0.0, acc / safe_cnt, 0.0).astype(np.float32)
    return np.ascontiguousarray(nbr_x, dtype=np.float32)


class _ResidualBlock(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class FlowHead(nn.Module):
    def __init__(
        self,
        d_in: int = FLOW_D_IN,
        num_nodes: int = 1,
        hidden: int = 256,
        residual: bool = True,
    ):
        super().__init__()
        self.d_in = int(d_in)
        self.num_nodes = int(num_nodes)
        self.hidden = int(hidden)
        self.residual = bool(residual)
        self.in_proj = nn.Sequential(
            nn.Linear(self.d_in, self.hidden),
            nn.GELU(),
        )
        self.block1 = _ResidualBlock(self.hidden)
        self.block2 = _ResidualBlock(self.hidden)
        self.out_norm = nn.LayerNorm(self.hidden)
        self.out_proj = nn.Linear(self.hidden, HORIZON)
        self.node_bias = nn.Embedding(self.num_nodes, HORIZON)
        nn.init.zeros_(self.node_bias.weight)

    def forward(
        self,
        x: torch.Tensor,
        node_idx: torch.Tensor,
        last: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.block1(h)
        h = self.block2(h)
        out = self.out_proj(self.out_norm(h)) + self.node_bias(node_idx)
        if self.residual and last is not None:
            if last.dim() == out.dim() - 1:
                out = last.unsqueeze(-1) + out
            else:
                out = last + out
        return out


class FlowHeadNoBias(nn.Module):
    def __init__(
        self,
        d_in: int = FLOW_D_IN,
        hidden: int = 256,
        residual: bool = True,
    ):
        super().__init__()
        self.d_in = int(d_in)
        self.hidden = int(hidden)
        self.residual = bool(residual)
        self.in_proj = nn.Sequential(
            nn.Linear(self.d_in, self.hidden),
            nn.GELU(),
        )
        self.block1 = _ResidualBlock(self.hidden)
        self.block2 = _ResidualBlock(self.hidden)
        self.out_norm = nn.LayerNorm(self.hidden)
        self.out_proj = nn.Linear(self.hidden, HORIZON)

    def forward(
        self,
        x: torch.Tensor,
        last: Optional[torch.Tensor] = None,
        node_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.block1(h)
        h = self.block2(h)
        out = self.out_proj(self.out_norm(h))
        if self.residual and last is not None:
            if last.dim() == out.dim() - 1:
                out = last.unsqueeze(-1) + out
            else:
                out = last + out
        return out


def split_flow_bounds(
    num_steps: int,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    gap_steps: int = 12,
    min_lag: int = 2016,
) -> Dict[str, Tuple[int, int]]:
    total = int(num_steps)
    gap = int(gap_steps)
    lag_start = int(min_lag)
    if lag_start < 12:
        raise ValueError(f'min_lag must be at least 12, got {lag_start}')
    if gap < 0:
        raise ValueError(f'gap_steps must be non-negative, got {gap}')
    if train_ratio <= 0.0 or val_ratio <= 0.0 or (train_ratio + val_ratio) >= 1.0:
        raise ValueError(f'invalid split ratios: train={train_ratio}, val={val_ratio}')

    tr_cut = int(total * train_ratio)
    tr_end = tr_cut - gap
    val_start = tr_cut
    val_cut = int(total * (train_ratio + val_ratio))
    val_end = val_cut - gap
    te_start = val_cut
    te_end = total - HORIZON

    if tr_end <= lag_start:
        raise ValueError(
            f'empty train range: min_lag={lag_start}, tr_end={tr_end}, num_steps={total}'
        )
    if val_end <= val_start:
        raise ValueError(
            f'empty val range: val_start={val_start}, val_end={val_end}, num_steps={total}'
        )
    if te_end <= te_start:
        raise ValueError(
            f'empty test range: te_start={te_start}, te_end={te_end}, num_steps={total}'
        )

    return {
        'train': (lag_start, tr_end),
        'val': (val_start, val_end),
        'test': (te_start, te_end),
    }


def _apply_data_fraction(
    bounds: Tuple[int, int],
    data_fraction: float,
) -> Tuple[int, int]:
    frac = float(data_fraction)
    if not np.isfinite(frac) or frac <= 0.0 or frac > 1.0:
        raise ValueError(f'data_fraction must be in (0, 1], got {data_fraction}')
    tr_lo, tr_hi = int(bounds[0]), int(bounds[1])
    span = tr_hi - tr_lo
    if span <= 0:
        raise ValueError(f'invalid train bounds: ({tr_lo}, {tr_hi})')
    eff_hi = min(tr_hi, tr_lo + max(1, int(span * frac)))
    return tr_lo, eff_hi


def load_flow_dataset(
    data_dir: str,
    mean: Optional[float] = None,
    std: Optional[float] = None,
    spatial_k: int = DEFAULT_SPATIAL_K,
) -> Dict[str, Any]:
    npz_path = os.path.join(data_dir, 'data.npz')
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f'flow data.npz not found: {npz_path}')
    with np.load(npz_path, allow_pickle=True) as z:
        x = z['data']
        if x.ndim == 3:
            x = x[..., 0]
        x = np.asarray(x, dtype=np.float32)
        npz_mean = (
            float(np.asarray(z['mean']).reshape(-1)[0])
            if 'mean' in z.files
            else None
        )
        npz_std = (
            float(np.asarray(z['std']).reshape(-1)[0])
            if 'std' in z.files
            else None
        )

    sp_path = os.path.join(data_dir, 'sp_gt.npy')
    if os.path.isfile(sp_path):
        sp_gt = np.load(sp_path)
    else:
        coord_path = os.path.join(data_dir, 'geo_feature', 'coordinate.npy')
        if not os.path.isfile(coord_path):
            raise FileNotFoundError(f'neither sp_gt.npy nor geo_feature/coordinate.npy found in {data_dir}')
        sp_gt = np.load(coord_path)
    sp_gt = np.asarray(sp_gt[:, :2], dtype=np.float32)

    num_nodes = min(int(x.shape[1]), int(len(sp_gt)))
    x = np.ascontiguousarray(x[:, :num_nodes], dtype=np.float32)
    sp_gt = _normalize_coords(sp_gt[:num_nodes, :2])
    nbrs = compute_spatial_neighbors(sp_gt, k=spatial_k)
    nbr_x = compute_neighbor_series(x, nbrs)

    meta: Dict[str, Any] = {}
    meta_path = os.path.join(data_dir, 'meta.json')
    if os.path.isfile(meta_path):
        with open(meta_path, 'r', encoding='utf-8') as handle:
            meta = json.load(handle)

    if mean is not None:
        mean_val = float(mean)
    elif 'mean' in meta and meta['mean'] is not None:
        mean_val = float(meta['mean'])
    elif npz_mean is not None:
        mean_val = float(npz_mean)
    else:
        mean_val = 0.0

    if std is not None:
        std_val = float(std)
    elif 'std' in meta and meta['std'] is not None:
        std_val = float(meta['std'])
    elif npz_std is not None:
        std_val = float(npz_std)
    else:
        std_val = 1.0
    name = str(meta.get('name', os.path.basename(os.path.normpath(data_dir))))

    return {
        'name': name,
        'data_dir': os.path.abspath(data_dir),
        'x': x,
        'sp_gt': sp_gt,
        'geo': sp_gt,
        'nbrs': nbrs,
        'nbr_x': nbr_x,
        'mean': mean_val,
        'std': std_val,
        'num_steps': int(x.shape[0]),
        'num_nodes': int(num_nodes),
        'T': int(x.shape[0]),
        'N': int(num_nodes),
        'meta': meta,
    }


def build_window_features(
    x: np.ndarray,
    sp_gt: np.ndarray,
    t_indices: Any,
    node_indices: Any,
    lags: Sequence[int] = DEFAULT_LAGS,
    nbr_x: Optional[np.ndarray] = None,
    disable_fourier: bool = False,
    disable_spatial: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    t_arr = np.asarray(t_indices, dtype=np.int64).reshape(-1)
    n_arr = np.asarray(node_indices, dtype=np.int64).reshape(-1)
    if t_arr.shape != n_arr.shape:
        raise ValueError(f't_indices shape {t_arr.shape} != node_indices shape {n_arr.shape}')

    lag_tuple = tuple(int(v) for v in lags)
    if len(lag_tuple) != 4:
        raise ValueError(f'expected 4 seasonal lags, got {len(lag_tuple)}')
    if any(v < 1 for v in lag_tuple):
        raise ValueError(f'all seasonal lags must be positive, got {lag_tuple}')

    max_lag = max(lag_tuple)
    min_required = max(12, max_lag)
    num_samples = len(t_arr)
    if num_samples == 0:
        return (
            np.zeros((0, FLOW_D_IN), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    min_t = int(t_arr.min())
    max_t = int(t_arr.max())
    if min_t < min_required:
        raise ValueError(f't_indices min {min_t} is below required lag floor {min_required}')
    if max_t > int(x.shape[0]):
        raise ValueError(f't_indices max {max_t} exceeds series length {int(x.shape[0])}')

    max_n = min(int(x.shape[1]), int(len(sp_gt)))
    if int(n_arr.min()) < 0 or int(n_arr.max()) >= max_n:
        raise ValueError(f'node_indices out of bounds [0, {max_n})')

    offsets = np.arange(-12, 0, dtype=np.int64)
    hist_t = t_arr[:, None] + offsets[None, :]
    hist = x[hist_t, n_arr[:, None]].astype(np.float32, copy=False)

    lag_t_list = []
    lag_cols = []
    for lag in lag_tuple:
        lag_t = t_arr + (HORIZON - 1) - lag if lag >= HORIZON else t_arr - lag
        lag_t_list.append(lag_t)
        lag_cols.append(x[lag_t, n_arr][:, None])
    lag_mat = np.concatenate(lag_cols, axis=1).astype(np.float32, copy=False)

    tf = time_features(t_arr)
    if disable_fourier:
        coords = np.zeros((num_samples, 2), dtype=np.float32)
    else:
        coords = sp_gt[n_arr, :2].astype(np.float32, copy=False)

    last_val = hist[:, -1].astype(np.float32, copy=True)

    if disable_spatial:
        nbr_hist = np.zeros((num_samples, 12), dtype=np.float32)
        nbr_lags = np.zeros((num_samples, 2), dtype=np.float32)
        spatial_diff = np.zeros((num_samples, 1), dtype=np.float32)
    else:
        if nbr_x is None:
            nbrs = compute_spatial_neighbors(sp_gt[:max_n], k=DEFAULT_SPATIAL_K)
            nbr_src = compute_neighbor_series(x[:, :max_n], nbrs)
        else:
            if int(nbr_x.shape[0]) < max_t or int(nbr_x.shape[1]) < max_n:
                raise ValueError(
                    f'nbr_x shape {nbr_x.shape} incompatible with series ({max_t}, {max_n})'
                )
            nbr_src = nbr_x
        nbr_hist = nbr_src[hist_t, n_arr[:, None]].astype(np.float32, copy=False)
        nbr_lags = np.stack(
            [
                nbr_src[lag_t_list[0], n_arr],
                nbr_src[lag_t_list[3], n_arr],
            ],
            axis=1,
        ).astype(np.float32, copy=False)
        spatial_diff = (last_val - nbr_hist[:, -1])[:, None].astype(np.float32, copy=False)

    short_delta = (last_val - hist[:, -4])[:, None].astype(np.float32, copy=False)
    hist_mean = np.mean(hist, axis=1, dtype=np.float64).astype(np.float32)
    hist_std = np.std(hist, axis=1, dtype=np.float64).astype(np.float32)
    mean_diff = (last_val - hist_mean)[:, None].astype(np.float32, copy=False)
    std_col = hist_std[:, None].astype(np.float32, copy=False)

    features = np.concatenate(
        [
            hist,
            lag_mat,
            tf,
            coords,
            nbr_hist,
            nbr_lags,
            spatial_diff,
            short_delta,
            mean_diff,
            std_col,
        ],
        axis=1,
    ).astype(np.float32, copy=False)
    return features, last_val


def _zero_tol(mean: float, std: float) -> float:
    return max(1e-5, 1e-6 * (abs(float(mean)) + abs(float(std))))


def masked_raw_metrics(
    pred_norm: np.ndarray,
    gt_norm: np.ndarray,
    mean: float,
    std: float,
) -> Tuple[float, float]:
    raw_y = np.asarray(gt_norm, dtype=np.float64) * float(std) + float(mean)
    raw_p = np.asarray(pred_norm, dtype=np.float64) * float(std) + float(mean)
    zero_tol = _zero_tol(mean, std)
    mask = np.isfinite(raw_y) & np.isfinite(raw_p) & (np.abs(raw_y) > zero_tol)
    if not np.any(mask):
        return 0.0, 0.0
    diff = raw_p[mask] - raw_y[mask]
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    return mae, rmse


@torch.no_grad()
def evaluate_flow_head(
    model: nn.Module,
    dataset: Dict[str, Any],
    t_start: int,
    t_end: int,
    device: torch.device,
    use_node_bias: bool = True,
    lags: Sequence[int] = DEFAULT_LAGS,
    chunk_t: int = 256,
    chunk_n: int = 512,
    disable_fourier: bool = False,
    disable_spatial: bool = False,
) -> Dict[str, float]:
    model.eval()
    x = dataset['x']
    sp_gt = dataset['sp_gt']
    nbr_x = dataset.get('nbr_x')
    mean = float(dataset['mean'])
    std = float(dataset['std'])
    num_nodes = int(dataset['num_nodes'])

    h12_abs = 0.0
    h12_sq = 0.0
    h12_cnt = 0
    all_abs = 0.0
    all_sq = 0.0
    all_cnt = 0

    for t0 in range(int(t_start), int(t_end), int(chunk_t)):
        t1 = min(t0 + int(chunk_t), int(t_end))
        tt = np.arange(t0, t1, dtype=np.int64)
        for n0 in range(0, num_nodes, int(chunk_n)):
            n1 = min(n0 + int(chunk_n), num_nodes)
            nn_arr = np.arange(n0, n1, dtype=np.int64)
            t_grid = np.repeat(tt, len(nn_arr))
            n_grid = np.tile(nn_arr, len(tt))
            feats, last_val = build_window_features(
                x,
                sp_gt,
                t_grid,
                n_grid,
                lags=lags,
                nbr_x=nbr_x,
                disable_fourier=disable_fourier,
                disable_spatial=disable_spatial,
            )
            xb = torch.from_numpy(feats).to(device)
            lb = torch.from_numpy(last_val).to(device)
            if use_node_bias:
                nb = torch.from_numpy(n_grid).to(device)
                pred = model(xb, nb, lb).detach().cpu().numpy()
            else:
                pred = model(xb, lb).detach().cpu().numpy()

            fut_idx = t_grid[:, None] + np.arange(HORIZON, dtype=np.int64)[None, :]
            gt_all = x[fut_idx, n_grid[:, None]]

            raw_p_all = pred.astype(np.float64) * std + mean
            raw_y_all = gt_all.astype(np.float64) * std + mean
            zero_tol = _zero_tol(mean, std)
            valid_all = np.isfinite(raw_y_all) & np.isfinite(raw_p_all) & (np.abs(raw_y_all) > zero_tol)
            if np.any(valid_all):
                diff_all = raw_p_all[valid_all] - raw_y_all[valid_all]
                all_abs += float(np.sum(np.abs(diff_all)))
                all_sq += float(np.sum(diff_all ** 2))
                all_cnt += int(diff_all.size)

            raw_p_12 = raw_p_all[:, -1]
            raw_y_12 = raw_y_all[:, -1]
            valid_12 = np.isfinite(raw_y_12) & np.isfinite(raw_p_12) & (np.abs(raw_y_12) > zero_tol)
            if np.any(valid_12):
                diff_12 = raw_p_12[valid_12] - raw_y_12[valid_12]
                h12_abs += float(np.sum(np.abs(diff_12)))
                h12_sq += float(np.sum(diff_12 ** 2))
                h12_cnt += int(diff_12.size)

    h12_mae = h12_abs / h12_cnt if h12_cnt > 0 else 0.0
    h12_rmse = float(np.sqrt(h12_sq / h12_cnt)) if h12_cnt > 0 else 0.0
    avg_mae = all_abs / all_cnt if all_cnt > 0 else 0.0
    avg_rmse = float(np.sqrt(all_sq / all_cnt)) if all_cnt > 0 else 0.0
    return {
        'mae_h12': float(h12_mae),
        'rmse_h12': float(h12_rmse),
        'mae_avg12': float(avg_mae),
        'rmse_avg12': float(avg_rmse),
        'count_h12': int(h12_cnt),
    }


def _sample_flow_batch(
    datasets: Sequence[Dict[str, Any]],
    bounds_list: Sequence[Tuple[int, int]],
    batch_size: int,
    rng: np.random.Generator,
    lags: Sequence[int],
    device: torch.device,
    disable_fourier: bool = False,
    disable_spatial: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    xs, ys, ns, lasts, masks = [], [], [], [], []
    n_ds = len(datasets)
    base_per = max(1, batch_size // n_ds)
    rem = max(0, batch_size - base_per * n_ds)

    for idx, (ds, (t_lo, t_hi)) in enumerate(zip(datasets, bounds_list)):
        per = base_per + (1 if idx < rem else 0)
        x = ds['x']
        sp_gt = ds['sp_gt']
        nbr_x = ds.get('nbr_x')
        num_nodes = int(ds['num_nodes'])
        t_sel = rng.integers(t_lo, t_hi, size=per, dtype=np.int64)
        n_sel = rng.integers(0, num_nodes, size=per, dtype=np.int64)
        feat, last_val = build_window_features(
            x,
            sp_gt,
            t_sel,
            n_sel,
            lags=lags,
            nbr_x=nbr_x,
            disable_fourier=disable_fourier,
            disable_spatial=disable_spatial,
        )
        fut = x[t_sel[:, None] + np.arange(HORIZON, dtype=np.int64)[None, :], n_sel[:, None]]
        raw_fut = fut.astype(np.float64) * float(ds['std']) + float(ds['mean'])
        zero_tol = _zero_tol(float(ds['mean']), float(ds['std']))
        valid = (np.isfinite(raw_fut) & (np.abs(raw_fut) > zero_tol)).astype(np.float32)

        xs.append(feat)
        ys.append(fut.astype(np.float32))
        ns.append(n_sel)
        lasts.append(last_val)
        masks.append(valid)

    return (
        torch.from_numpy(np.concatenate(xs, axis=0)).to(device),
        torch.from_numpy(np.concatenate(ys, axis=0)).to(device),
        torch.from_numpy(np.concatenate(ns, axis=0)).to(device),
        torch.from_numpy(np.concatenate(lasts, axis=0)).to(device),
        torch.from_numpy(np.concatenate(masks, axis=0)).to(device),
    )


def _compute_flow_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    horizon_weights: torch.Tensor,
) -> torch.Tensor:
    err = torch.nan_to_num(pred - target, nan=0.0)
    w = horizon_weights.view(1, -1) * valid_mask
    denom = w.sum()
    if float(denom.item()) > 0.0:
        abs_term = (err.abs() * w).sum() / denom
        sq_term = ((err ** 2) * w).sum() / denom
        return abs_term + 0.5 * sq_term
    base_w = horizon_weights.view(1, -1)
    return (err.abs() * base_w).mean() + 0.5 * ((err ** 2) * base_w).mean()


def train_single_seed(
    mode: str,
    datasets: Sequence[Dict[str, Any]],
    splits: Sequence[Dict[str, Tuple[int, int]]],
    seed: int,
    steps: int,
    eval_interval: int,
    batch_size: int,
    hidden: int,
    lr: float,
    weight_decay: float,
    lags: Sequence[int],
    device: torch.device,
    data_fraction: float = 1.0,
    disable_fourier: bool = False,
    disable_spatial: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    _set_seed(seed)
    rng = np.random.default_rng(seed)

    use_node_bias = mode == 'in_domain'
    if use_node_bias:
        model: nn.Module = FlowHead(
            d_in=FLOW_D_IN,
            num_nodes=int(datasets[0]['num_nodes']),
            hidden=hidden,
        ).to(device)
    else:
        model = FlowHeadNoBias(d_in=FLOW_D_IN, hidden=hidden).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, steps), eta_min=lr * 0.05
    )
    horizon_weights = torch.ones(HORIZON, device=device, dtype=torch.float32)
    horizon_weights[-1] = 3.0

    train_bounds = [_apply_data_fraction(sp['train'], data_fraction) for sp in splits]
    val_bounds = [sp['val'] for sp in splits]

    best_val_mae = float('inf')
    best_val_metrics: Dict[str, Any] = {}
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_step = 0

    def run_val() -> Tuple[float, Dict[str, Any]]:
        per_ds = {}
        maes = []
        rmses = []
        for ds, (v0, v1) in zip(datasets, val_bounds):
            m = evaluate_flow_head(
                model,
                ds,
                v0,
                v1,
                device=device,
                use_node_bias=use_node_bias,
                lags=lags,
                disable_fourier=disable_fourier,
                disable_spatial=disable_spatial,
            )
            per_ds[ds['name']] = m
            maes.append(m['mae_h12'])
            rmses.append(m['rmse_h12'])
        mean_mae = float(np.mean(maes)) if maes else float('inf')
        mean_rmse = float(np.mean(rmses)) if rmses else float('inf')
        return mean_mae, {'val_mae_h12': mean_mae, 'val_rmse_h12': mean_rmse, 'per_dataset': per_ds}

    for step in range(1, int(steps) + 1):
        model.train()
        xb, yb, nb, lb, vb = _sample_flow_batch(
            datasets,
            train_bounds,
            batch_size,
            rng,
            lags,
            device,
            disable_fourier=disable_fourier,
            disable_spatial=disable_spatial,
        )
        if use_node_bias:
            pred = model(xb, nb, lb)
        else:
            pred = model(xb, lb)
        loss = _compute_flow_loss(pred, yb, vb, horizon_weights)
        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            continue
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if (eval_interval > 0 and step % eval_interval == 0) or step == int(steps):
            val_mae, val_info = run_val()
            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_val_metrics = val_info
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_step = step
            print(
                f'[flow][{mode}][seed={seed}] step={step}/{steps} '
                f'train_loss={loss.detach().item():.4f} val_mae_h12={val_mae:.4f} '
                f'best_val_mae_h12={best_val_mae:.4f}',
                flush=True,
            )

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_val_mae, best_val_metrics = run_val()
        best_step = int(steps)

    model.load_state_dict(best_state, strict=True)
    final_val_mae, final_val_info = run_val()
    summary = {
        'seed': int(seed),
        'mode': mode,
        'd_in': int(FLOW_D_IN),
        'hidden': int(hidden),
        'data_fraction': float(data_fraction),
        'disable_fourier': bool(disable_fourier),
        'disable_spatial': bool(disable_spatial),
        'best_step': int(best_step),
        'best_val_mae_h12': float(best_val_mae),
        'val_mae_h12': float(final_val_mae),
        'val_metrics': final_val_info,
    }
    return best_state, summary


def _parse_dir_list(items: Optional[Sequence[str]]) -> List[str]:
    if not items:
        return []
    out: List[str] = []
    for item in items:
        for part in item.split(','):
            part = part.strip()
            if part:
                out.append(part)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=['in_domain', 'zero_shot'], required=True)
    parser.add_argument('--dataset-dir', type=str, default=None)
    parser.add_argument('--source-dirs', type=str, nargs='+', default=None)
    parser.add_argument('--target-name', type=str, default=None)
    parser.add_argument('--output-dir', type=str, required=True)
    parser.add_argument('--seeds', type=str, default='0,1,2,3,4,5,6')
    parser.add_argument('--steps', type=int, default=8000)
    parser.add_argument('--eval-interval', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--train-ratio', type=float, default=0.6)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--gap-steps', type=int, default=12)
    parser.add_argument('--min-lag', type=int, default=2016)
    parser.add_argument('--data-fraction', type=float, default=1.0)
    parser.add_argument('--disable-fourier', action='store_true')
    parser.add_argument('--disable-spatial', action='store_true')
    parser.add_argument('--mean', type=float, default=None)
    parser.add_argument('--std', type=float, default=None)
    parser.add_argument('--device', type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not np.isfinite(args.data_fraction) or args.data_fraction <= 0.0 or args.data_fraction > 1.0:
        raise ValueError(f'--data-fraction must be in (0, 1], got {args.data_fraction}')
    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    if not seeds:
        raise ValueError('at least one seed must be provided')

    if args.mode == 'in_domain':
        if not args.dataset_dir:
            raise ValueError('--dataset-dir is required for in_domain mode')
        ds = load_flow_dataset(args.dataset_dir, mean=args.mean, std=args.std)
        datasets = [ds]
    else:
        source_dirs = _parse_dir_list(args.source_dirs)
        if not source_dirs:
            raise ValueError('--source-dirs is required for zero_shot mode')
        datasets = [load_flow_dataset(d) for d in source_dirs]

    splits = [
        split_flow_bounds(
            ds['num_steps'],
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            gap_steps=args.gap_steps,
            min_lag=args.min_lag,
        )
        for ds in datasets
    ]
    effective_train_bounds = [_apply_data_fraction(sp['train'], args.data_fraction) for sp in splits]

    os.makedirs(args.output_dir, exist_ok=True)
    seed_summaries = []
    saved_paths = []

    run_tag = args.target_name if args.target_name else (datasets[0]['name'] if args.mode == 'in_domain' else 'loo')
    for seed in seeds:
        best_state, summary = train_single_seed(
            mode=args.mode,
            datasets=datasets,
            splits=splits,
            seed=seed,
            steps=args.steps,
            eval_interval=args.eval_interval,
            batch_size=args.batch_size,
            hidden=args.hidden,
            lr=args.lr,
            weight_decay=args.weight_decay,
            lags=DEFAULT_LAGS,
            device=device,
            data_fraction=args.data_fraction,
            disable_fourier=args.disable_fourier,
            disable_spatial=args.disable_spatial,
        )
        ckpt_name = f'flow_{args.mode}_{run_tag}_s{seed}.pt'
        ckpt_path = os.path.join(args.output_dir, ckpt_name)
        ckpt_payload: Dict[str, Any] = {
            'state_dict': best_state,
            'd_in': int(FLOW_D_IN),
            'hidden': int(args.hidden),
            'disable_fourier': bool(args.disable_fourier),
            'disable_spatial': bool(args.disable_spatial),
            'residual': True,
            'mode': args.mode,
        }
        if args.mode == 'in_domain':
            ckpt_payload['num_nodes'] = int(datasets[0]['num_nodes'])
        torch.save(ckpt_payload, ckpt_path)
        summary['checkpoint'] = os.path.abspath(ckpt_path)
        seed_summaries.append(summary)
        saved_paths.append(os.path.abspath(ckpt_path))

    report = {
        'mode': args.mode,
        'd_in': int(FLOW_D_IN),
        'hidden': int(args.hidden),
        'data_fraction': float(args.data_fraction),
        'disable_fourier': bool(args.disable_fourier),
        'disable_spatial': bool(args.disable_spatial),
        'datasets': [
            {
                'name': ds['name'],
                'num_steps': ds['num_steps'],
                'num_nodes': ds['num_nodes'],
                'mean': ds['mean'],
                'std': ds['std'],
                'splits': {k: list(v) for k, v in sp.items()},
                'effective_train_bounds': list(eff_tr),
            }
            for ds, sp, eff_tr in zip(datasets, splits, effective_train_bounds)
        ],
        'seeds': seeds,
        'checkpoints': saved_paths,
        'runs': seed_summaries,
    }
    metrics_path = os.path.join(args.output_dir, f'flow_head_{args.mode}_metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({'saved_metrics': os.path.abspath(metrics_path), 'checkpoints': saved_paths}, indent=2))


if __name__ == '__main__':
    main()
