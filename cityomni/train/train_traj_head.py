import argparse
import ast
import json
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAJ_FEATURE_DIM = 34


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _ResBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class CenterScorer(nn.Module):
    def __init__(
        self,
        d_in: int = TRAJ_FEATURE_DIM,
        hidden: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_in = int(d_in)
        self.hidden = int(hidden)
        self.dropout = float(dropout)
        self.in_proj = nn.Sequential(
            nn.Linear(self.d_in, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            _ResBlock(self.hidden, dropout=self.dropout),
            _ResBlock(self.hidden, dropout=self.dropout),
        )
        self.out_head = nn.Sequential(
            nn.LayerNorm(self.hidden),
            nn.Linear(self.hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.blocks(h)
        return self.out_head(h).squeeze(-1)


def split_row_bounds(
    num_rows: int,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> Dict[str, Tuple[int, int]]:
    total = int(num_rows)
    if total < 0:
        raise ValueError(f'num_rows must be non-negative, got {total}')
    if train_ratio <= 0.0 or val_ratio <= 0.0 or (train_ratio + val_ratio) >= 1.0:
        raise ValueError(f'invalid split ratios: train={train_ratio}, val={val_ratio}')
    tr_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))
    return {
        'train': (0, tr_end),
        'val': (tr_end, val_end),
        'test': (val_end, total),
    }


def _parse_coord_entry(entry: Any) -> Tuple[float, float]:
    if entry is None or (isinstance(entry, float) and np.isnan(entry)):
        return float('nan'), float('nan')
    if isinstance(entry, str):
        text = entry.strip()
        if not text:
            return float('nan'), float('nan')
        try:
            parsed = json.loads(text)
        except Exception:
            try:
                parsed = ast.literal_eval(text)
            except Exception:
                return float('nan'), float('nan')
    else:
        parsed = entry
    try:
        arr = np.asarray(parsed, dtype=np.float64)
    except Exception:
        return float('nan'), float('nan')
    if arr.size == 0:
        return float('nan'), float('nan')
    if arr.ndim == 1 and len(arr) >= 2:
        return float(arr[0]), float(arr[1])
    if arr.ndim >= 2 and arr.shape[-1] >= 2:
        pts = arr.reshape(-1, arr.shape[-1])
        if len(pts) == 0:
            return float('nan'), float('nan')
        return float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
    return float('nan'), float('nan')


def load_geo_coords(geo_path: str, min_size: int = 0) -> np.ndarray:
    if not os.path.isfile(geo_path):
        raise FileNotFoundError(f'geo file not found: {geo_path}')
    gdf = pd.read_csv(geo_path)
    cols = set(gdf.columns)
    lon_col = None
    lat_col = None
    for cand_lon, cand_lat in (
        ('m_lon', 'm_lat'),
        ('lon', 'lat'),
        ('lng', 'lat'),
        ('longitude', 'latitude'),
    ):
        if cand_lon in cols and cand_lat in cols:
            lon_col, lat_col = cand_lon, cand_lat
            break

    if lon_col is not None and lat_col is not None:
        raw_lon = gdf[lon_col].to_numpy(dtype=np.float64)
        raw_lat = gdf[lat_col].to_numpy(dtype=np.float64)
    elif 'coordinates' in cols:
        lons: List[float] = []
        lats: List[float] = []
        for entry in gdf['coordinates']:
            lo, la = _parse_coord_entry(entry)
            lons.append(lo)
            lats.append(la)
        raw_lon = np.asarray(lons, dtype=np.float64)
        raw_lat = np.asarray(lats, dtype=np.float64)
    else:
        raise ValueError(f'unable to locate lon/lat columns in geo file: {geo_path}')

    if 'geo_id' in cols:
        gids = gdf['geo_id'].to_numpy(dtype=np.int64)
        valid_id = gids >= 0
        if np.any(valid_id):
            valid_gids = gids[valid_id]
            valid_lons = raw_lon[valid_id]
            valid_lats = raw_lat[valid_id]
            gid_to_coord: Dict[int, Tuple[float, float]] = {}
            for gid_val, lon_val, lat_val in zip(valid_gids, valid_lons, valid_lats):
                gid_to_coord[int(gid_val)] = (float(lon_val), float(lat_val))
            sorted_gids = sorted(gid_to_coord.keys())
            size = max(int(min_size), len(sorted_gids))
            coords = np.full((size, 2), np.nan, dtype=np.float64)
            for idx, gid_val in enumerate(sorted_gids):
                coords[idx, 0], coords[idx, 1] = gid_to_coord[gid_val]
            return coords
        return np.full((int(min_size), 2), np.nan, dtype=np.float64)

    size = max(int(min_size), len(raw_lon))
    coords = np.full((size, 2), np.nan, dtype=np.float64)
    coords[:len(raw_lon), 0] = raw_lon
    coords[:len(raw_lat), 1] = raw_lat
    return coords


def _load_static_geo_feature(city_dir: str) -> Optional[np.ndarray]:
    gf_path = os.path.join(city_dir, 'geo_feature', 'geo_feature.npy')
    if not os.path.isfile(gf_path):
        return None
    raw_gf = np.asarray(np.load(gf_path), dtype=np.float32)
    if raw_gf.ndim != 2 or raw_gf.shape[0] == 0 or raw_gf.shape[1] == 0:
        return None
    raw_gf = np.nan_to_num(raw_gf, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(raw_gf, axis=1, keepdims=True)
    return np.where(norms > 1e-8, raw_gf / np.maximum(norms, 1e-8), 0.0).astype(np.float32)


def load_traj_city(city_dir: str, geo_path: Optional[str] = None) -> Dict[str, Any]:
    parquet_path = os.path.join(city_dir, 'data.parquet')
    if not os.path.isfile(parquet_path):
        raise FileNotFoundError(f'trajectory data.parquet not found: {parquet_path}')
    sp_path = os.path.join(city_dir, 'sp_gt.npy')
    sp_gt: Optional[np.ndarray] = None
    if os.path.isfile(sp_path):
        sp_gt = np.asarray(np.load(sp_path)[:, :2], dtype=np.float32)
    elif not geo_path:
        raise FileNotFoundError(f'trajectory sp_gt.npy not found: {sp_path}')

    df = pd.read_parquet(parquet_path)
    geo_feat = _load_static_geo_feature(city_dir)

    if geo_path:
        min_sz = len(sp_gt) if sp_gt is not None else 0
        raw_geo = load_geo_coords(geo_path, min_size=min_sz)
        valid = np.isfinite(raw_geo[:, 0]) & np.isfinite(raw_geo[:, 1])
        if np.any(valid):
            mu64 = raw_geo[valid].mean(axis=0)
            sd64 = raw_geo[valid].std(axis=0) + 1e-6
            gt_norm = np.zeros((len(raw_geo), 2), dtype=np.float32)
            gt_norm[valid] = ((raw_geo[valid] - mu64[None, :]) / sd64[None, :]).astype(np.float32)
            coords_clean = raw_geo.copy()
            coords_clean[~valid] = mu64[None, :]
            gt_used = coords_clean.astype(np.float32)
            mu = mu64.astype(np.float32)
            sd = sd64.astype(np.float32)
            coord_source = 'geo_csv'
        else:
            if sp_gt is None:
                raise ValueError(f'no finite coordinates found in geo file: {geo_path}')
            gt_used = sp_gt
            mu = sp_gt.mean(axis=0).astype(np.float32)
            sd = (sp_gt.std(axis=0) + 1e-6).astype(np.float32)
            gt_norm = ((sp_gt - mu[None, :]) / sd[None, :]).astype(np.float32)
            coord_source = 'sp_gt'
        if sp_gt is None:
            sp_gt = gt_used
    else:
        assert sp_gt is not None
        gt_used = sp_gt
        mu = sp_gt.mean(axis=0).astype(np.float32)
        sd = (sp_gt.std(axis=0) + 1e-6).astype(np.float32)
        gt_norm = ((sp_gt - mu[None, :]) / sd[None, :]).astype(np.float32)
        coord_source = 'sp_gt'

    return {
        'name': os.path.basename(os.path.normpath(city_dir)),
        'city_dir': os.path.abspath(city_dir),
        'df': df,
        'gt': gt_used,
        'sp_gt': sp_gt,
        'gt_norm': gt_norm,
        'geo_feat': geo_feat,
        'coord_source': coord_source,
        'norm': (mu, sd),
        'mu': mu,
        'sd': sd,
        'num_rows': int(len(df)),
        'num_nodes': int(len(gt_norm)),
    }


def compute_train_transitions(
    df_train: pd.DataFrame,
    max_rows: Optional[int] = None,
) -> Dict[str, Any]:
    limit = len(df_train) if max_rows is None else min(int(max_rows), len(df_train))
    trans_cnt: Dict[Tuple[int, int], int] = {}
    out_cnt: Dict[int, int] = {}
    node_cnt: Dict[int, int] = {}
    if limit <= 0:
        return {
            'trans_cnt': trans_cnt,
            'out_cnt': out_cnt,
            'node_cnt': node_cnt,
            'num_rows': 0,
        }

    g_col = df_train['graph_ids'].iloc[:limit]
    c_col = df_train['is_center'].iloc[:limit]
    for g_raw, c_raw in zip(g_col, c_col):
        g = np.asarray(g_raw, dtype=np.int64)
        seq_len = len(g)
        cpos = np.asarray(c_raw, dtype=np.int64)
        cpos = cpos[(cpos >= 0) & (cpos < seq_len)]
        prev_node = -1
        for pos in cpos:
            node = int(g[int(pos)])
            if node < 0:
                continue
            node_cnt[node] = node_cnt.get(node, 0) + 1
            if prev_node >= 0:
                key = (prev_node, node)
                trans_cnt[key] = trans_cnt.get(key, 0) + 1
                out_cnt[prev_node] = out_cnt.get(prev_node, 0) + 1
            prev_node = node

    return {
        'trans_cnt': trans_cnt,
        'out_cnt': out_cnt,
        'node_cnt': node_cnt,
        'num_rows': int(limit),
    }


def _subtract_trans_stats(
    total: Dict[str, Any],
    part: Dict[str, Any],
) -> Dict[str, Any]:
    trans_cnt = dict(total['trans_cnt'])
    for k, v in part['trans_cnt'].items():
        nv = trans_cnt.get(k, 0) - v
        if nv > 0:
            trans_cnt[k] = nv
        elif k in trans_cnt:
            del trans_cnt[k]

    out_cnt = dict(total['out_cnt'])
    for k, v in part['out_cnt'].items():
        nv = out_cnt.get(k, 0) - v
        if nv > 0:
            out_cnt[k] = nv
        elif k in out_cnt:
            del out_cnt[k]

    node_cnt = dict(total['node_cnt'])
    for k, v in part['node_cnt'].items():
        nv = node_cnt.get(k, 0) - v
        if nv > 0:
            node_cnt[k] = nv
        elif k in node_cnt:
            del node_cnt[k]

    return {
        'trans_cnt': trans_cnt,
        'out_cnt': out_cnt,
        'node_cnt': node_cnt,
        'num_rows': max(0, int(total.get('num_rows', 0)) - int(part.get('num_rows', 0))),
    }


def extract_step_features(
    cand_ids: Optional[Sequence[int]] = None,
    hist: Optional[Sequence[int]] = None,
    step_idx: int = 0,
    gt: Optional[np.ndarray] = None,
    norm: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    geo_feat: Optional[np.ndarray] = None,
    trans_stats: Optional[Dict[str, Any]] = None,
    disable_fourier: bool = False,
    disable_category: bool = False,
    disable_history: bool = False,
    **kwargs: Any,
) -> np.ndarray:
    cand_src = cand_ids if cand_ids is not None else kwargs.get('cand_nodes')
    hist_src = hist if hist is not None else kwargs.get('hist_nodes', [])
    gt_src = gt if gt is not None else kwargs.get('gt_norm')
    if cand_src is None or gt_src is None:
        raise ValueError('cand_ids/cand_nodes and gt/gt_norm are required')

    cand = np.asarray(cand_src, dtype=np.int64)
    hist_nodes = list(hist_src) if hist_src is not None else []
    gt_arr = np.asarray(gt_src, dtype=np.float32)[:, :2]
    if norm is not None:
        mu = np.asarray(norm[0], dtype=np.float32)
        sd = np.asarray(norm[1], dtype=np.float32)
        gt_norm = (gt_arr - mu[None, :]) / sd[None, :]
    else:
        gt_norm = gt_arr

    n_cand = len(cand)
    feats = np.zeros((n_cand, TRAJ_FEATURE_DIM), dtype=np.float32)
    if n_cand == 0:
        return feats

    cc = gt_norm[cand, :2]
    hist_len = len(hist_nodes)
    if hist_len >= 1:
        last_node = int(hist_nodes[-1])
        prev = gt_norm[last_node, :2]
    else:
        last_node = -1
        prev = np.zeros(2, dtype=np.float32)

    lastpos: Dict[int, int] = {}
    counts: Dict[int, int] = {}
    for pos, node in enumerate(hist_nodes):
        nid = int(node)
        lastpos[nid] = pos
        counts[nid] = counts.get(nid, 0) + 1

    feats[:, 0:2] = cc
    feats[:, 2:4] = prev[None, :]
    feats[:, 4:6] = prev[None, :] - cc
    feats[:, 6] = np.sqrt(np.maximum(np.sum((cc - prev[None, :]) ** 2, axis=-1), 0.0))

    denom_hist = float(max(hist_len, 1))
    for k, cid in enumerate(cand):
        c_int = int(cid)
        feats[k, 7] = float(lastpos.get(c_int, -1)) / denom_hist
        feats[k, 8] = float(min(counts.get(c_int, 0), 10)) / 10.0
        feats[k, 9] = 1.0 if c_int == last_node else 0.0

    feats[:, 10] = float(min(int(step_idx), 64)) / 64.0
    feats[:, 11] = float(n_cand) / 64.0

    if hist_len >= 2:
        p2 = gt_norm[int(hist_nodes[-2]), :2]
        diff_prev_p2 = prev - p2
        step_vec = cc - prev[None, :]
        n1 = float(np.sqrt(np.maximum(np.sum(diff_prev_p2 ** 2), 0.0)))
        n2 = np.sqrt(np.maximum(np.sum(step_vec ** 2, axis=-1), 0.0))
        feats[:, 12:14] = p2[None, :]
        feats[:, 14:16] = p2[None, :] - cc
        feats[:, 16:18] = diff_prev_p2[None, :]
        feats[:, 18] = n1
        feats[:, 19] = np.sqrt(np.maximum(np.sum((cc - p2[None, :]) ** 2, axis=-1), 0.0))
        feats[:, 20:22] = np.sign(diff_prev_p2)[None, :]
        denom_h = n1 * n2 + 1e-8
        dot_h = diff_prev_p2[0] * step_vec[:, 0] + diff_prev_p2[1] * step_vec[:, 1]
        cross_h = diff_prev_p2[0] * step_vec[:, 1] - diff_prev_p2[1] * step_vec[:, 0]
        feats[:, 26] = np.clip(dot_h / denom_h, -1.0, 1.0)
        feats[:, 27] = np.clip(cross_h / denom_h, -1.0, 1.0)
        extrap = 2.0 * prev - p2
        feats[:, 28] = np.sqrt(np.maximum(np.sum((cc - extrap[None, :]) ** 2, axis=-1), 0.0))

    if hist_len >= 3:
        p3 = gt_norm[int(hist_nodes[-3]), :2]
        feats[:, 22:24] = p3[None, :]
        feats[:, 24] = np.sqrt(np.maximum(np.sum((cc - p3[None, :]) ** 2, axis=-1), 0.0))
        feats[:, 25] = float(np.sqrt(np.maximum(np.sum((prev - p3) ** 2), 0.0)))

    if geo_feat is not None and not disable_category and hist_len >= 1:
        gf = np.asarray(geo_feat, dtype=np.float32)
        if gf.ndim == 2 and gf.shape[0] > 0 and gf.shape[1] > 0:
            gf_len = gf.shape[0]
            valid_c = (cand >= 0) & (cand < gf_len)
            if np.all(valid_c):
                g_cand = gf[cand]
            else:
                g_cand = np.zeros((n_cand, gf.shape[1]), dtype=np.float32)
                if np.any(valid_c):
                    g_cand[valid_c] = gf[cand[valid_c]]
            nc_norm = np.linalg.norm(g_cand, axis=1)
            if 0 <= last_node < gf_len:
                g_prev = gf[last_node]
                np_norm = float(np.linalg.norm(g_prev))
                if np_norm > 1e-8:
                    denom_p = nc_norm * np_norm
                    cos_p = np.where(
                        denom_p > 1e-8,
                        (g_cand @ g_prev) / np.maximum(denom_p, 1e-8),
                        0.0,
                    )
                    feats[:, 29] = np.clip(cos_p, -1.0, 1.0)
            valid_hist = [int(h) for h in hist_nodes if 0 <= int(h) < gf_len]
            if valid_hist:
                g_mean = gf[valid_hist].mean(axis=0)
                nm_norm = float(np.linalg.norm(g_mean))
                if nm_norm > 1e-8:
                    denom_m = nc_norm * nm_norm
                    cos_m = np.where(
                        denom_m > 1e-8,
                        (g_cand @ g_mean) / np.maximum(denom_m, 1e-8),
                        0.0,
                    )
                    feats[:, 30] = np.clip(cos_m, -1.0, 1.0)

    if trans_stats is not None and not disable_history:
        trans_cnt = trans_stats.get('trans_cnt', {})
        out_cnt = trans_stats.get('out_cnt', {})
        node_cnt = trans_stats.get('node_cnt', {})
        denom_out = float(max(int(out_cnt.get(last_node, 0)), 1)) if hist_len >= 1 else 1.0
        for k, cid in enumerate(cand):
            c_int = int(cid)
            if hist_len >= 1:
                tc = float(trans_cnt.get((last_node, c_int), 0))
                feats[k, 31] = float(np.log1p(tc)) / 5.0
                feats[k, 32] = tc / denom_out
            nc = float(node_cnt.get(c_int, 0))
            feats[k, 33] = float(np.log1p(nc)) / 6.0

    if disable_fourier:
        feats[:, 0:7] = 0.0
        feats[:, 12:29] = 0.0
    if disable_category:
        feats[:, 29:31] = 0.0
    if disable_history:
        feats[:, 7:10] = 0.0
        feats[:, 12:29] = 0.0
        feats[:, 31:34] = 0.0

    return feats


def extract_row_samples(
    row: Any,
    gt_norm: np.ndarray,
    max_steps: Optional[int] = None,
    norm: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    return_nodes: bool = False,
    geo_feat: Optional[np.ndarray] = None,
    trans_stats: Optional[Dict[str, Any]] = None,
    disable_fourier: bool = False,
    disable_category: bool = False,
    disable_history: bool = False,
) -> List[Tuple[Any, ...]]:
    gt_arr = np.asarray(gt_norm, dtype=np.float32)[:, :2]
    if norm is not None:
        mu = np.asarray(norm[0], dtype=np.float32)
        sd = np.asarray(norm[1], dtype=np.float32)
        gt_used = (gt_arr - mu[None, :]) / sd[None, :]
    else:
        gt_used = gt_arr

    g = np.asarray(row['graph_ids'], dtype=np.int64)
    seq_len = len(g)
    num_nodes = len(gt_used)
    valid = (g >= 0) & (g < num_nodes)

    cpos = np.asarray(row['is_center'], dtype=np.int64)
    cpos = cpos[(cpos >= 0) & (cpos < seq_len)]
    gs = np.asarray(row['group_size'], dtype=np.int64)
    ends = np.cumsum(gs)
    starts = np.concatenate([np.zeros(1, dtype=np.int64), ends[:-1]])

    samples: List[Tuple[Any, ...]] = []
    hist: List[int] = []

    for ci, pos in enumerate(cpos):
        raw_pos = int(pos)
        if not valid[raw_pos]:
            continue
        true_node = int(g[raw_pos])
        if ci == 0 or len(hist) == 0:
            hist.append(true_node)
            continue

        gi = int(np.searchsorted(ends, raw_pos, side='right'))
        if gi >= len(starts):
            hist.append(true_node)
            continue
        grp = np.arange(starts[gi], min(int(ends[gi]), seq_len), dtype=np.int64)
        grp = grp[valid[grp]]
        if len(grp) < 2:
            hist.append(true_node)
            continue
        matches = np.where(grp == raw_pos)[0]
        if len(matches) == 0:
            hist.append(true_node)
            continue

        cand_nodes = g[grp].astype(np.int64)
        target_idx = int(matches[0])
        feats = extract_step_features(
            cand_nodes,
            hist,
            ci,
            gt_used,
            geo_feat=geo_feat,
            trans_stats=trans_stats,
            disable_fourier=disable_fourier,
            disable_category=disable_category,
            disable_history=disable_history,
        )
        if return_nodes:
            samples.append((feats, target_idx, cand_nodes, true_node))
        else:
            samples.append((feats, target_idx))
        hist.append(true_node)

        if max_steps is not None and len(samples) >= int(max_steps):
            break

    return samples


def build_city_samples(
    df_slice: pd.DataFrame,
    gt_norm: np.ndarray,
    max_rows: Optional[int] = None,
    norm: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    geo_feat: Optional[np.ndarray] = None,
    trans_stats: Optional[Dict[str, Any]] = None,
    disable_fourier: bool = False,
    disable_category: bool = False,
    disable_history: bool = False,
) -> List[Tuple[np.ndarray, int, np.ndarray, int]]:
    limit = len(df_slice) if max_rows is None else min(int(max_rows), len(df_slice))
    out: List[Tuple[np.ndarray, int, np.ndarray, int]] = []
    for idx in range(limit):
        row_items = extract_row_samples(
            df_slice.iloc[idx],
            gt_norm,
            norm=norm,
            return_nodes=True,
            geo_feat=geo_feat,
            trans_stats=trans_stats,
            disable_fourier=disable_fourier,
            disable_category=disable_category,
            disable_history=disable_history,
        )
        out.extend(row_items)
    return out


def _build_oof_train_samples(
    tr_df: pd.DataFrame,
    gt_norm: np.ndarray,
    full_trans_stats: Dict[str, Any],
    geo_feat: Optional[np.ndarray],
    disable_fourier: bool,
    disable_category: bool,
    disable_history: bool,
    n_folds: int = 5,
) -> List[Tuple[np.ndarray, int, np.ndarray, int]]:
    n_rows = len(tr_df)
    if n_rows < max(10, n_folds * 2):
        return build_city_samples(
            tr_df,
            gt_norm,
            geo_feat=geo_feat,
            trans_stats=full_trans_stats,
            disable_fourier=disable_fourier,
            disable_category=disable_category,
            disable_history=disable_history,
        )

    out: List[Tuple[np.ndarray, int, np.ndarray, int]] = []
    edges = np.linspace(0, n_rows, n_folds + 1, dtype=np.int64)
    for fi in range(n_folds):
        f0 = int(edges[fi])
        f1 = int(edges[fi + 1])
        if f1 <= f0:
            continue
        fold_df = tr_df.iloc[f0:f1]
        fold_part = compute_train_transitions(fold_df)
        oof_stats = _subtract_trans_stats(full_trans_stats, fold_part)
        out.extend(
            build_city_samples(
                fold_df,
                gt_norm,
                geo_feat=geo_feat,
                trans_stats=oof_stats,
                disable_fourier=disable_fourier,
                disable_category=disable_category,
                disable_history=disable_history,
            )
        )
    return out


def _collate_samples(
    batch: Sequence[Tuple[np.ndarray, int, np.ndarray, int]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(batch)
    max_c = max(len(item[0]) for item in batch)
    d_in = int(batch[0][0].shape[1]) if bsz > 0 and len(batch[0][0]) > 0 else TRAJ_FEATURE_DIM
    x_arr = np.zeros((bsz, max_c, d_in), dtype=np.float32)
    y_arr = np.zeros(bsz, dtype=np.int64)
    valid_arr = np.zeros((bsz, max_c), dtype=np.bool_)

    for i, (feat, target_idx, _, _) in enumerate(batch):
        c_len = len(feat)
        x_arr[i, :c_len] = feat
        y_arr[i] = int(target_idx)
        valid_arr[i, :c_len] = True

    return (
        torch.from_numpy(x_arr).to(device),
        torch.from_numpy(y_arr).to(device),
        torch.from_numpy(valid_arr).to(device),
    )


@torch.no_grad()
def evaluate_center_scorer(
    model: nn.Module,
    samples: Sequence[Tuple[np.ndarray, int, np.ndarray, int]],
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, float]:
    model.eval()
    if len(samples) == 0:
        return {'loss': 0.0, 'acc1': 0.0, 'acc3': 0.0, 'count': 0}

    loss_sum = 0.0
    hit1_sum = 0.0
    hit3_sum = 0.0
    total = 0

    for start in range(0, len(samples), int(batch_size)):
        batch = samples[start:start + int(batch_size)]
        xb, yb, valid_mask = _collate_samples(batch, device)
        logits = model(xb).masked_fill(~valid_mask, -1e9)
        loss = F.cross_entropy(logits, yb, reduction='sum')
        loss_sum += float(loss.item())

        logits_np = logits.detach().cpu().numpy()
        valid_np = valid_mask.detach().cpu().numpy()
        for i, (_, target_idx, _, _) in enumerate(batch):
            c_len = int(valid_np[i].sum())
            scores = logits_np[i, :c_len]
            target_score = float(scores[target_idx])
            higher = int(np.sum(scores > target_score))
            equal = int(np.sum(scores == target_score)) - 1
            tied = max(equal, 0) + 1
            hit1_sum += float(min(max(1 - higher, 0), tied)) / float(tied)
            hit3_sum += float(min(max(3 - higher, 0), tied)) / float(tied)
            total += 1

    return {
        'loss': float(loss_sum / max(total, 1)),
        'acc1': float(hit1_sum / max(total, 1) * 100.0),
        'acc3': float(hit3_sum / max(total, 1) * 100.0),
        'count': int(total),
    }


def train_single_seed(
    train_samples: Sequence[Tuple[np.ndarray, int, np.ndarray, int]],
    val_samples: Sequence[Tuple[np.ndarray, int, np.ndarray, int]],
    seed: int,
    epochs: int,
    batch_size: int,
    hidden: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    dropout: float = 0.1,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    _set_seed(seed)
    rng = np.random.default_rng(seed)

    model = CenterScorer(d_in=TRAJ_FEATURE_DIM, hidden=hidden, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(epochs)), eta_min=lr * 0.05
    )

    n_train = len(train_samples)
    if n_train == 0:
        raise ValueError('train_samples is empty')

    best_val_loss = float('inf')
    best_val_metrics: Dict[str, float] = {}
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0

    for epoch in range(1, int(epochs) + 1):
        model.train()
        order = rng.permutation(n_train)
        epoch_loss = 0.0
        epoch_cnt = 0

        for start in range(0, n_train, int(batch_size)):
            idx_slice = order[start:start + int(batch_size)]
            batch = [train_samples[int(i)] for i in idx_slice]
            xb, yb, valid_mask = _collate_samples(batch, device)
            logits = model(xb).masked_fill(~valid_mask, -1e9)
            loss = F.cross_entropy(logits, yb)
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.detach().item()) * len(batch)
            epoch_cnt += len(batch)

        scheduler.step()
        val_metrics = evaluate_center_scorer(model, val_samples, device=device)
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            best_val_metrics = val_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

        print(
            f'[traj][seed={seed}] epoch={epoch}/{epochs} '
            f'train_loss={epoch_loss / max(epoch_cnt, 1):.4f} '
            f'val_loss={val_metrics["loss"]:.4f} '
            f'val_acc1={val_metrics["acc1"]:.2f} val_acc3={val_metrics["acc3"]:.2f}',
            flush=True,
        )

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_val_metrics = evaluate_center_scorer(model, val_samples, device=device)
        best_val_loss = best_val_metrics['loss']
        best_epoch = int(epochs)

    model.load_state_dict(best_state, strict=True)
    final_val = evaluate_center_scorer(model, val_samples, device=device)
    summary = {
        'seed': int(seed),
        'best_epoch': int(best_epoch),
        'best_val_loss': float(best_val_loss),
        'val_metrics': final_val,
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


def _resolve_source_geo_paths(
    source_dirs: Sequence[str],
    source_geo_paths: Optional[Sequence[str]],
    geo_path: Optional[str],
) -> List[Optional[str]]:
    raw_list: List[str] = []
    if source_geo_paths:
        raw_list = _parse_dir_list(source_geo_paths)
    elif geo_path:
        raw_list = _parse_dir_list([geo_path])
    if not raw_list:
        return [None for _ in source_dirs]
    if len(raw_list) != len(source_dirs):
        raise ValueError(
            f'number of source geo paths ({len(raw_list)}) must match --source-dirs ({len(source_dirs)})'
        )
    resolved: List[Optional[str]] = []
    for entry in raw_list:
        if entry.lower() in ('none', 'null', '-'):
            resolved.append(None)
        else:
            resolved.append(entry)
    return resolved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=['in_domain', 'zero_shot'], required=True)
    parser.add_argument('--city-dir', type=str, default=None)
    parser.add_argument('--geo-path', type=str, default=None)
    parser.add_argument('--source-dirs', type=str, nargs='+', default=None)
    parser.add_argument('--source-geo-paths', type=str, nargs='+', default=None)
    parser.add_argument('--target-name', type=str, default=None)
    parser.add_argument('--test-dir', type=str, default=None)
    parser.add_argument('--test-geo-path', type=str, default=None)
    parser.add_argument('--output-dir', type=str, required=True)
    parser.add_argument('--seeds', type=str, default='0,1,2')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--train-ratio', type=float, default=0.6)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--data-fraction', type=float, default=1.0)
    parser.add_argument('--max-train-rows', type=int, default=None)
    parser.add_argument('--max-val-rows', type=int, default=None)
    parser.add_argument('--disable-fourier', action='store_true')
    parser.add_argument('--disable-category', action='store_true')
    parser.add_argument('--disable-history', action='store_true')
    parser.add_argument('--disable-transitions', action='store_true')
    parser.add_argument('--device', type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (0.0 < float(args.data_fraction) <= 1.0):
        raise ValueError(f'--data-fraction must be in (0, 1], got {args.data_fraction}')
    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    if not seeds:
        raise ValueError('at least one seed must be provided')

    use_transitions = (
        args.mode == 'in_domain'
        and (not args.disable_transitions)
        and (not args.disable_history)
    )
    train_samples: List[Tuple[np.ndarray, int, np.ndarray, int]] = []
    val_samples: List[Tuple[np.ndarray, int, np.ndarray, int]] = []
    city_meta: List[Dict[str, Any]] = []
    in_domain_trans_stats: Optional[Dict[str, Any]] = None
    used_geo_coords = False

    if args.mode == 'in_domain':
        if not args.city_dir:
            raise ValueError('--city-dir is required for in_domain mode')
        city = load_traj_city(args.city_dir, geo_path=args.geo_path)
        used_geo_coords = city['coord_source'] == 'geo_csv'
        bounds = split_row_bounds(
            city['num_rows'], train_ratio=args.train_ratio, val_ratio=args.val_ratio
        )
        tr0, tr1 = bounds['train']
        va0, va1 = bounds['val']
        tr_df = city['df'].iloc[tr0:tr1]
        if float(args.data_fraction) < 1.0 and len(tr_df) > 0:
            keep_rows = max(1, int(len(tr_df) * float(args.data_fraction)))
            tr_df = tr_df.iloc[:keep_rows]
        if args.max_train_rows is not None:
            tr_df = tr_df.iloc[:int(args.max_train_rows)]
        va_df = city['df'].iloc[va0:va1]

        if use_transitions:
            in_domain_trans_stats = compute_train_transitions(tr_df)
            train_samples = _build_oof_train_samples(
                tr_df=tr_df,
                gt_norm=city['gt_norm'],
                full_trans_stats=in_domain_trans_stats,
                geo_feat=city['geo_feat'],
                disable_fourier=args.disable_fourier,
                disable_category=args.disable_category,
                disable_history=args.disable_history,
            )
        else:
            train_samples = build_city_samples(
                tr_df,
                city['gt_norm'],
                geo_feat=city['geo_feat'],
                trans_stats=None,
                disable_fourier=args.disable_fourier,
                disable_category=args.disable_category,
                disable_history=args.disable_history,
            )
        val_samples = build_city_samples(
            va_df,
            city['gt_norm'],
            max_rows=args.max_val_rows,
            geo_feat=city['geo_feat'],
            trans_stats=in_domain_trans_stats,
            disable_fourier=args.disable_fourier,
            disable_category=args.disable_category,
            disable_history=args.disable_history,
        )
        city_meta.append(
            {
                'name': city['name'],
                'num_rows': city['num_rows'],
                'num_train_rows_used': int(len(tr_df)),
                'num_nodes': city['num_nodes'],
                'coord_source': city['coord_source'],
                'has_geo_feat': bool(city['geo_feat'] is not None),
                'splits': {k: list(v) for k, v in bounds.items()},
            }
        )
    else:
        source_dirs = _parse_dir_list(args.source_dirs)
        if not source_dirs:
            raise ValueError('--source-dirs is required for zero_shot mode')
        source_geos = _resolve_source_geo_paths(
            source_dirs, args.source_geo_paths, args.geo_path
        )
        geo_flags: List[bool] = []
        for src_dir, src_geo in zip(source_dirs, source_geos):
            city = load_traj_city(src_dir, geo_path=src_geo)
            geo_flags.append(city['coord_source'] == 'geo_csv')
            bounds = split_row_bounds(
                city['num_rows'], train_ratio=args.train_ratio, val_ratio=args.val_ratio
            )
            tr0, tr1 = bounds['train']
            va0, va1 = bounds['val']
            tr_df = city['df'].iloc[tr0:tr1]
            if float(args.data_fraction) < 1.0 and len(tr_df) > 0:
                keep_rows = max(1, int(len(tr_df) * float(args.data_fraction)))
                tr_df = tr_df.iloc[:keep_rows]
            if args.max_train_rows is not None:
                tr_df = tr_df.iloc[:int(args.max_train_rows)]
            va_df = city['df'].iloc[va0:va1]

            train_samples.extend(
                build_city_samples(
                    tr_df,
                    city['gt_norm'],
                    geo_feat=city['geo_feat'],
                    trans_stats=None,
                    disable_fourier=args.disable_fourier,
                    disable_category=args.disable_category,
                    disable_history=args.disable_history,
                )
            )
            val_samples.extend(
                build_city_samples(
                    va_df,
                    city['gt_norm'],
                    max_rows=args.max_val_rows,
                    geo_feat=city['geo_feat'],
                    trans_stats=None,
                    disable_fourier=args.disable_fourier,
                    disable_category=args.disable_category,
                    disable_history=args.disable_history,
                )
            )
            city_meta.append(
                {
                    'name': city['name'],
                    'num_rows': city['num_rows'],
                    'num_train_rows_used': int(len(tr_df)),
                    'num_nodes': city['num_nodes'],
                    'coord_source': city['coord_source'],
                    'has_geo_feat': bool(city['geo_feat'] is not None),
                    'splits': {k: list(v) for k, v in bounds.items()},
                }
            )
        used_geo_coords = bool(geo_flags) and all(geo_flags)

    if len(val_samples) == 0:
        raise ValueError('validation samples cannot be empty')

    test_samples: Optional[List[Tuple[np.ndarray, int, np.ndarray, int]]] = None
    if args.test_dir:
        test_geo = args.test_geo_path if args.test_geo_path else (args.geo_path if args.mode == 'in_domain' else None)
        test_city = load_traj_city(args.test_dir, geo_path=test_geo)
        test_samples = build_city_samples(
            test_city['df'],
            test_city['gt_norm'],
            geo_feat=test_city['geo_feat'],
            trans_stats=(in_domain_trans_stats if args.mode == 'in_domain' else None),
            disable_fourier=args.disable_fourier,
            disable_category=args.disable_category,
            disable_history=args.disable_history,
        )

    os.makedirs(args.output_dir, exist_ok=True)
    seed_summaries = []
    saved_paths = []

    run_tag = args.target_name if args.target_name else (city_meta[0]['name'] if args.mode == 'in_domain' else 'loo')
    for seed in seeds:
        best_state, summary = train_single_seed(
            train_samples=train_samples,
            val_samples=val_samples,
            seed=seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            hidden=args.hidden,
            lr=args.lr,
            weight_decay=args.weight_decay,
            device=device,
            dropout=args.dropout,
        )
        ckpt_name = f'traj_{args.mode}_{run_tag}_s{seed}.pt'
        ckpt_path = os.path.join(args.output_dir, ckpt_name)
        ckpt_payload = {
            'state_dict': best_state,
            'd_in': int(TRAJ_FEATURE_DIM),
            'hidden': int(args.hidden),
            'dropout': float(args.dropout),
            'mode': str(args.mode),
            'use_transitions': bool(use_transitions),
            'use_geo_coords': bool(used_geo_coords),
            'disable_fourier': bool(args.disable_fourier),
            'disable_category': bool(args.disable_category),
            'disable_history': bool(args.disable_history),
            'data_fraction': float(args.data_fraction),
            'seed': int(seed),
        }
        torch.save(ckpt_payload, ckpt_path)
        summary['checkpoint'] = os.path.abspath(ckpt_path)

        if test_samples is not None and len(test_samples) > 0:
            eval_model = CenterScorer(
                d_in=TRAJ_FEATURE_DIM, hidden=args.hidden, dropout=args.dropout
            ).to(device)
            eval_model.load_state_dict(best_state, strict=True)
            summary['test_shard_metrics'] = evaluate_center_scorer(
                eval_model, test_samples, device=device
            )

        seed_summaries.append(summary)
        saved_paths.append(os.path.abspath(ckpt_path))

    report = {
        'mode': args.mode,
        'feature_dim': TRAJ_FEATURE_DIM,
        'hidden': int(args.hidden),
        'dropout': float(args.dropout),
        'use_transitions': bool(use_transitions),
        'use_geo_coords': bool(used_geo_coords),
        'disable_fourier': bool(args.disable_fourier),
        'disable_category': bool(args.disable_category),
        'disable_history': bool(args.disable_history),
        'data_fraction': float(args.data_fraction),
        'train_samples': int(len(train_samples)),
        'val_samples': int(len(val_samples)),
        'cities': city_meta,
        'seeds': seeds,
        'checkpoints': saved_paths,
        'runs': seed_summaries,
    }
    metrics_path = os.path.join(args.output_dir, f'traj_head_{args.mode}_metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({'saved_metrics': os.path.abspath(metrics_path), 'checkpoints': saved_paths}, indent=2))


if __name__ == '__main__':
    main()
