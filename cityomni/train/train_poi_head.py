import argparse
import json
import os
import random
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

from cityomni.eval.metrics import compute_hit_at_k

POI_FEATURE_DIM = 14
EARTH_RADIUS_KM = 6378.137


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class POIScorer(nn.Module):
    def __init__(self, d_in: int = POI_FEATURE_DIM, hidden: int = 128):
        super().__init__()
        self.d_in = int(d_in)
        self.hidden = int(hidden)
        self.in_proj = nn.Sequential(
            nn.Linear(self.d_in, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.GELU(),
        )
        self.res_block = nn.Sequential(
            nn.Linear(self.hidden, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, self.hidden),
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(self.hidden),
            nn.Linear(self.hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + self.res_block(h)
        return self.out_proj(h).squeeze(-1)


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


def slice_train_fraction(
    city_data: Dict[str, Any],
    data_fraction: float = 1.0,
) -> Dict[str, Any]:
    frac = float(data_fraction)
    if frac <= 0.0 or frac > 1.0:
        raise ValueError(f'data_fraction must be in (0, 1], got {frac}')
    train_seqs = city_data['train']
    if frac >= 1.0 or len(train_seqs) == 0:
        return city_data
    n_keep = max(1, min(len(train_seqs), int(len(train_seqs) * frac)))
    out = dict(city_data)
    out['train'] = train_seqs[:n_keep]
    splits = dict(city_data.get('splits', {}))
    if 'train' in splits:
        tr0 = int(splits['train'][0])
        splits['train'] = (tr0, tr0 + n_keep)
    out['splits'] = splits
    return out


def haversine_km_vec(lon1: Any, lat1: Any, lon2: Any, lat2: Any) -> np.ndarray:
    lon1_r = np.radians(np.asarray(lon1, dtype=np.float64))
    lat1_r = np.radians(np.asarray(lat1, dtype=np.float64))
    lon2_r = np.radians(np.asarray(lon2, dtype=np.float64))
    lat2_r = np.radians(np.asarray(lat2, dtype=np.float64))
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat * 0.5) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * (np.sin(dlon * 0.5) ** 2)
    a = np.clip(a, 0.0, 1.0)
    return (2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))).astype(np.float32)


def is_lonlat(coords: np.ndarray) -> bool:
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) == 0:
        return False
    if not np.all(np.isfinite(arr[:, :2])):
        return False
    lon = arr[:, 0]
    lat = arr[:, 1]
    in_geo_bounds = (
        float(np.min(lon)) >= -180.0
        and float(np.max(lon)) <= 180.0
        and float(np.min(lat)) >= -90.0
        and float(np.max(lat)) <= 90.0
    )
    if not in_geo_bounds:
        return False
    in_unit_box = (
        float(np.min(lon)) >= -1.0 - 1e-3
        and float(np.max(lon)) <= 1.0 + 1e-3
        and float(np.min(lat)) >= -1.0 - 1e-3
        and float(np.max(lat)) <= 1.0 + 1e-3
    )
    return not in_unit_box


def _reconstruct_tail_coords(
    sp_2d: np.ndarray,
    ref_features: np.ndarray,
) -> np.ndarray:
    n_sp = int(len(sp_2d))
    n_tot = int(len(ref_features))
    if n_tot <= n_sp or n_sp == 0:
        return sp_2d
    ref_space = np.nan_to_num(
        np.asarray(ref_features[:n_sp], dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    tail_space = np.nan_to_num(
        np.asarray(ref_features[n_sp:n_tot], dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    k_nn = min(3, n_sp)
    tree = cKDTree(ref_space)
    _, nn_idx = tree.query(tail_space, k=k_nn)
    nn_arr = np.asarray(nn_idx, dtype=np.int64)
    if k_nn == 1:
        tail_coords = sp_2d[nn_arr]
    else:
        tail_coords = sp_2d[nn_arr].mean(axis=1)
    return np.ascontiguousarray(
        np.concatenate([sp_2d, tail_coords.astype(np.float32)], axis=0),
        dtype=np.float32,
    )


def _load_raw_sequences(city_dir: str) -> List[np.ndarray]:
    raw_seqs: List[np.ndarray] = []
    visits_path = os.path.join(city_dir, 'visits_full.npy')
    if os.path.isfile(visits_path):
        loaded = np.load(visits_path, allow_pickle=True)
        for item in loaded:
            arr = np.asarray(item, dtype=np.int64).reshape(-1)
            arr = arr[arr >= 0]
            if len(arr) >= 2:
                raw_seqs.append(arr)
        return raw_seqs

    parquet_path = os.path.join(city_dir, 'data.parquet')
    if not os.path.isfile(parquet_path):
        raise FileNotFoundError(
            f'neither visits_full.npy nor data.parquet found in {city_dir}'
        )
    df = pd.read_parquet(parquet_path)
    has_center = 'is_center' in df.columns
    for idx in range(len(df)):
        row = df.iloc[idx]
        g = np.asarray(row['graph_ids'], dtype=np.int64).reshape(-1)
        if has_center and row['is_center'] is not None and len(row['is_center']) > 0:
            cpos = np.asarray(row['is_center'], dtype=np.int64).reshape(-1)
            cpos = cpos[(cpos >= 0) & (cpos < len(g))]
            seq = g[cpos]
        else:
            seq = g
        seq = seq[seq >= 0]
        if len(seq) >= 2:
            raw_seqs.append(seq)
    return raw_seqs


def load_poi_city(
    city_dir: str,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    data_fraction: float = 1.0,
) -> Dict[str, Any]:
    raw_seqs = _load_raw_sequences(city_dir)
    max_seq_id = max((int(seq.max()) for seq in raw_seqs), default=-1)

    sp_path = os.path.join(city_dir, 'sp_gt.npy')
    coord_path = os.path.join(city_dir, 'geo_feature', 'coordinate.npy')
    geo_feat_path = os.path.join(city_dir, 'geo_feature', 'geo_feature.npy')

    sp_2d: Optional[np.ndarray] = None
    if os.path.isfile(sp_path):
        sp_raw = np.asarray(np.load(sp_path), dtype=np.float32)
        if sp_raw.ndim != 2 or sp_raw.shape[1] < 2:
            raise ValueError(f'invalid coordinate array shape {sp_raw.shape} in {sp_path}')
        if sp_raw.shape[1] != 2:
            warnings.warn(
                f'expected 2D coordinates in {sp_path}, got shape {sp_raw.shape}; using first 2 columns',
                RuntimeWarning,
                stacklevel=2,
            )
        sp_2d = np.ascontiguousarray(sp_raw[:, :2], dtype=np.float32)

    coord_raw: Optional[np.ndarray] = None
    if os.path.isfile(coord_path):
        coord_raw = np.asarray(np.load(coord_path), dtype=np.float32)
        if coord_raw.ndim != 2 or coord_raw.shape[1] < 2:
            raise ValueError(f'invalid coordinate array shape {coord_raw.shape} in {coord_path}')

    geo_raw: Optional[np.ndarray] = None
    if os.path.isfile(geo_feat_path):
        loaded_geo = np.asarray(np.load(geo_feat_path), dtype=np.float32)
        if loaded_geo.ndim == 2 and loaded_geo.shape[1] >= 1:
            geo_raw = loaded_geo

    if sp_2d is None and coord_raw is None:
        raise FileNotFoundError(
            f'neither sp_gt.npy nor geo_feature/coordinate.npy found in {city_dir}'
        )

    if sp_2d is not None:
        n_sp = int(len(sp_2d))
        if n_sp > max_seq_id:
            coords = sp_2d
        elif coord_raw is not None and len(coord_raw) > n_sp:
            coords = _reconstruct_tail_coords(sp_2d, coord_raw)
        elif geo_raw is not None and len(geo_raw) > n_sp:
            coords = _reconstruct_tail_coords(sp_2d, geo_raw)
        else:
            coords = sp_2d
    else:
        if coord_raw.shape[1] != 2:
            warnings.warn(
                f'expected 2D coordinates in {coord_path}, got shape {coord_raw.shape}; using first 2 columns',
                RuntimeWarning,
                stacklevel=2,
            )
        coords = np.ascontiguousarray(coord_raw[:, :2], dtype=np.float32)

    meta_path = os.path.join(city_dir, 'meta.json')
    if os.path.isfile(meta_path):
        with open(meta_path, 'r', encoding='utf-8') as handle:
            meta = json.load(handle)
        num_inner = meta.get('num_inner_nodes')
        if num_inner is None:
            num_inner = meta.get('num_inner_pois')
        if num_inner is not None:
            num_inner_int = int(num_inner)
            if num_inner_int > 0 and num_inner_int > max_seq_id and num_inner_int < len(coords):
                coords = np.ascontiguousarray(coords[:num_inner_int], dtype=np.float32)

    if len(coords) <= max_seq_id and len(coords) > 0:
        pad_n = int(max_seq_id + 1 - len(coords))
        ref_for_centroid = sp_2d if sp_2d is not None and len(sp_2d) > 0 else coords
        centroid = np.mean(ref_for_centroid, axis=0, keepdims=True).astype(np.float32)
        pad_coords = np.repeat(centroid, pad_n, axis=0)
        coords = np.ascontiguousarray(
            np.concatenate([coords, pad_coords], axis=0),
            dtype=np.float32,
        )

    geo_flag = is_lonlat(coords)
    num_pois = int(len(coords))

    geo_feats: Optional[np.ndarray] = None
    if geo_raw is not None and num_pois > 0:
        clean_geo = np.nan_to_num(geo_raw, nan=0.0, posinf=0.0, neginf=0.0)
        if len(clean_geo) >= num_pois:
            aligned_geo = clean_geo[:num_pois]
        else:
            aligned_geo = np.zeros((num_pois, clean_geo.shape[1]), dtype=np.float32)
            aligned_geo[:len(clean_geo)] = clean_geo
        norms = np.linalg.norm(aligned_geo, axis=1, keepdims=True)
        safe_norms = np.where(norms > 1e-8, norms, 1.0)
        geo_feats = np.ascontiguousarray((aligned_geo / safe_norms).astype(np.float32))

    seqs: List[np.ndarray] = []
    for arr in raw_seqs:
        valid = arr[(arr >= 0) & (arr < num_pois)]
        if len(valid) >= 2:
            seqs.append(valid)

    bounds = split_row_bounds(len(seqs), train_ratio=train_ratio, val_ratio=val_ratio)
    tr0, tr1 = bounds['train']
    va0, va1 = bounds['val']
    te0, te1 = bounds['test']

    vocab = np.arange(num_pois, dtype=np.int64)
    city_data = {
        'name': os.path.basename(os.path.normpath(city_dir)),
        'city_dir': os.path.abspath(city_dir),
        'coords': coords,
        'geo_feats': geo_feats,
        'is_geo': geo_flag,
        'vocab': vocab,
        'train': seqs[tr0:tr1],
        'val': seqs[va0:va1],
        'test': seqs[te0:te1],
        'splits': bounds,
    }
    return slice_train_fraction(city_data, data_fraction=data_fraction)


def compute_train_stats(
    city_data: Dict[str, Any],
    use_popularity: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    coords = city_data['coords']
    geo_flag = bool(city_data['is_geo'])
    num_pois = int(len(coords))

    if use_popularity:
        counts = np.zeros(num_pois, dtype=np.int64)
        raw_trans: Dict[int, Dict[int, int]] = {}
        for seq in city_data['train']:
            arr = np.asarray(seq, dtype=np.int64).reshape(-1)
            valid = arr[(arr >= 0) & (arr < num_pois)]
            if len(valid) > 0:
                np.add.at(counts, valid, 1)
            if len(valid) >= 2:
                srcs = valid[:-1]
                dsts = valid[1:]
                for idx in range(len(srcs)):
                    src_id = int(srcs[idx])
                    dst_id = int(dsts[idx])
                    bucket = raw_trans.get(src_id)
                    if bucket is None:
                        bucket = {}
                        raw_trans[src_id] = bucket
                    bucket[dst_id] = bucket.get(dst_id, 0) + 1
        pop_arr = (np.log1p(counts.astype(np.float32)) / 10.0).astype(np.float32)
        trans_map: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {}
        for src_id, bucket in raw_trans.items():
            items = sorted(bucket.items())
            dst_arr = np.asarray([k for k, _ in items], dtype=np.int64)
            cnt_arr = np.asarray([v for _, v in items], dtype=np.float32)
            out_total = float(cnt_arr.sum())
            trans_map[src_id] = (dst_arr, cnt_arr, out_total)
    else:
        pop_arr = np.zeros(num_pois, dtype=np.float32)
        trans_map = {}

    rng = np.random.default_rng(seed)
    n_samp = min(2000, num_pois)
    if n_samp < 2:
        scale = 1.0
    else:
        idx = rng.choice(num_pois, size=n_samp, replace=False)
        samp = coords[idx]
        if geo_flag:
            dm = haversine_km_vec(
                samp[:, None, 0],
                samp[:, None, 1],
                samp[None, :, 0],
                samp[None, :, 1],
            )
        else:
            dm = np.sqrt(
                np.maximum(np.sum((samp[:, None, :] - samp[None, :, :]) ** 2, axis=-1), 0.0)
            )
        tri = dm[np.triu_indices(n_samp, k=1)]
        med = float(np.median(tri)) if len(tri) > 0 else 1.0
        scale = med + 1e-6 if med > 0.0 else 1.0

    return {
        'pop_arr': pop_arr,
        'trans_map': trans_map,
        'scale': float(scale),
    }


def _recent_unique_ids(hist: np.ndarray, limit: int = 16) -> List[int]:
    seen = set()
    recent: List[int] = []
    for pos in range(len(hist) - 1, -1, -1):
        pid = int(hist[pos])
        if pid not in seen:
            seen.add(pid)
            recent.append(pid)
            if len(recent) >= limit:
                break
    return recent


def build_candidate_features(
    history: Sequence[int],
    candidates: Sequence[int],
    coords: np.ndarray,
    is_geo: bool,
    stats: Dict[str, Any],
    geo_feats: Optional[np.ndarray] = None,
    disable_fourier: bool = False,
    disable_category: bool = False,
) -> np.ndarray:
    hist = np.asarray(history, dtype=np.int64).reshape(-1)
    cands = np.asarray(candidates, dtype=np.int64).reshape(-1)
    h_len = len(hist)
    n_cands = len(cands)
    feats = np.zeros((n_cands, POI_FEATURE_DIM), dtype=np.float32)
    if h_len == 0 or n_cands == 0:
        return feats

    num_pois = int(len(coords))
    is_full = (
        n_cands == num_pois
        and int(cands[0]) == 0
        and int(cands[-1]) == num_pois - 1
        and (n_cands <= 1 or bool(np.all(cands[1:] == cands[:-1] + 1)))
    )

    h_float = float(h_len)
    pos = np.arange(h_len, dtype=np.float32)
    dec_weights = np.exp(-0.25 * (float(h_len - 1) - pos)).astype(np.float32)

    if is_full:
        np.maximum.at(feats[:, 0], hist, ((pos + 1.0) / h_float).astype(np.float32))
        cnt_buf = np.zeros(num_pois, dtype=np.float32)
        np.add.at(cnt_buf, hist, 1.0)
        uniq_h = np.unique(hist)
        u_cnt = cnt_buf[uniq_h]
        feats[uniq_h, 1] = (np.log1p(u_cnt) / 3.0).astype(np.float32)
        feats[uniq_h, 2] = (u_cnt / h_float).astype(np.float32)
        np.add.at(feats[:, 3], hist, dec_weights)
    elif n_cands <= num_pois // 4:
        last_pos_map: Dict[int, int] = {}
        count_map: Dict[int, int] = {}
        decay_map: Dict[int, float] = {}
        for idx in range(h_len):
            pid = int(hist[idx])
            last_pos_map[pid] = idx
            count_map[pid] = count_map.get(pid, 0) + 1
            decay_map[pid] = decay_map.get(pid, 0.0) + float(dec_weights[idx])
        for idx in range(n_cands):
            cid = int(cands[idx])
            cnt_v = count_map.get(cid, 0)
            if cnt_v > 0:
                feats[idx, 0] = float(last_pos_map[cid] + 1) / h_float
                feats[idx, 1] = float(np.log1p(float(cnt_v)) / 3.0)
                feats[idx, 2] = float(cnt_v) / h_float
                feats[idx, 3] = float(decay_map[cid])
    else:
        rec_buf = np.zeros(num_pois, dtype=np.float32)
        cnt_buf = np.zeros(num_pois, dtype=np.float32)
        dec_buf = np.zeros(num_pois, dtype=np.float32)
        np.maximum.at(rec_buf, hist, ((pos + 1.0) / h_float).astype(np.float32))
        np.add.at(cnt_buf, hist, 1.0)
        np.add.at(dec_buf, hist, dec_weights)
        c_cnt = cnt_buf[cands]
        feats[:, 0] = rec_buf[cands]
        feats[:, 1] = (np.log1p(c_cnt) / 3.0).astype(np.float32)
        feats[:, 2] = (c_cnt / h_float).astype(np.float32)
        feats[:, 3] = dec_buf[cands]

    last_poi = int(hist[-1])
    if is_full:
        feats[last_poi, 4] = 1.0
        if h_len >= 2:
            feats[int(hist[-2]), 5] = 1.0
    else:
        feats[:, 4] = (cands == last_poi).astype(np.float32)
        if h_len >= 2:
            feats[:, 5] = (cands == int(hist[-2])).astype(np.float32)

    if not disable_fourier:
        scale_val = float(stats['scale'])
        inv_scale = 1.0 / (scale_val if scale_val > 0.0 else 1.0)
        cand_coords = coords[:, :2] if is_full else coords[cands, :2]
        last_pt = coords[last_poi, :2]
        mean_pt = coords[hist, :2].mean(axis=0, dtype=np.float64)
        recent_ids = _recent_unique_ids(hist, limit=16)
        recent_coords = coords[np.asarray(recent_ids, dtype=np.int64), :2]

        if is_geo:
            lon_c = np.radians(cand_coords[:, 0].astype(np.float64))
            lat_c = np.radians(cand_coords[:, 1].astype(np.float64))
            cos_c = np.cos(lat_c)

            lon_l = np.radians(float(last_pt[0]))
            lat_l = np.radians(float(last_pt[1]))
            a_last = np.clip(
                np.sin((lat_l - lat_c) * 0.5) ** 2
                + cos_c * np.cos(lat_l) * (np.sin((lon_l - lon_c) * 0.5) ** 2),
                0.0,
                1.0,
            )
            d_last = (2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a_last))).astype(np.float32)

            lon_m = np.radians(float(mean_pt[0]))
            lat_m = np.radians(float(mean_pt[1]))
            a_mean = np.clip(
                np.sin((lat_m - lat_c) * 0.5) ** 2
                + cos_c * np.cos(lat_m) * (np.sin((lon_m - lon_c) * 0.5) ** 2),
                0.0,
                1.0,
            )
            d_mean = (2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a_mean))).astype(np.float32)

            best_a = a_last.copy()
            for j in range(1, len(recent_coords)):
                lon_j = np.radians(float(recent_coords[j, 0]))
                lat_j = np.radians(float(recent_coords[j, 1]))
                cur_a = np.clip(
                    np.sin((lat_j - lat_c) * 0.5) ** 2
                    + cos_c * np.cos(lat_j) * (np.sin((lon_j - lon_c) * 0.5) ** 2),
                    0.0,
                    1.0,
                )
                np.minimum(best_a, cur_a, out=best_a)
            d_min = (2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(best_a))).astype(np.float32)
        else:
            x_c = cand_coords[:, 0]
            y_c = cand_coords[:, 1]
            d2_last = (x_c - float(last_pt[0])) ** 2 + (y_c - float(last_pt[1])) ** 2
            d_last = np.sqrt(np.maximum(d2_last, 0.0)).astype(np.float32)
            d2_mean = (x_c - float(mean_pt[0])) ** 2 + (y_c - float(mean_pt[1])) ** 2
            d_mean = np.sqrt(np.maximum(d2_mean, 0.0)).astype(np.float32)
            best_d2 = d2_last.copy()
            for j in range(1, len(recent_coords)):
                cur_d2 = (
                    (x_c - float(recent_coords[j, 0])) ** 2
                    + (y_c - float(recent_coords[j, 1])) ** 2
                )
                np.minimum(best_d2, cur_d2, out=best_d2)
            d_min = np.sqrt(np.maximum(best_d2, 0.0)).astype(np.float32)

        feats[:, 6] = np.log1p(d_last * inv_scale).astype(np.float32)
        feats[:, 7] = np.log1p(d_mean * inv_scale).astype(np.float32)
        feats[:, 8] = np.log1p(d_min * inv_scale).astype(np.float32)

    if geo_feats is not None and not disable_category:
        v_last = geo_feats[last_poi]
        n_last = float(np.linalg.norm(v_last))
        q_last = (v_last / n_last) if n_last > 1e-8 else np.zeros_like(v_last)
        v_hist = geo_feats[hist].mean(axis=0, dtype=np.float64).astype(np.float32)
        n_hist = float(np.linalg.norm(v_hist))
        q_hist = (v_hist / n_hist) if n_hist > 1e-8 else np.zeros_like(v_hist)
        q_mat = np.stack([q_last, q_hist], axis=1).astype(np.float32)
        gf_sub = geo_feats if is_full else geo_feats[cands]
        feats[:, 9:11] = (gf_sub @ q_mat).astype(np.float32)

    pop_arr = stats['pop_arr']
    trans_map = stats['trans_map']
    feats[:, 11] = pop_arr if is_full else pop_arr[cands]

    entry = trans_map.get(last_poi)
    if entry is not None:
        dst_arr, cnt_arr, out_total = entry
        if len(dst_arr) > 0:
            denom = float(max(float(out_total), 1.0))
            if is_full:
                feats[dst_arr, 12] = (np.log1p(cnt_arr) / 5.0).astype(np.float32)
                feats[dst_arr, 13] = (cnt_arr / denom).astype(np.float32)
            else:
                pos_idx = np.searchsorted(dst_arr, cands)
                in_range = pos_idx < len(dst_arr)
                safe_pos = np.where(in_range, pos_idx, 0)
                matched = in_range & (dst_arr[safe_pos] == cands)
                if np.any(matched):
                    mc = cnt_arr[safe_pos[matched]]
                    feats[matched, 12] = (np.log1p(mc) / 5.0).astype(np.float32)
                    feats[matched, 13] = (mc / denom).astype(np.float32)

    return feats


def sample_negatives_excluding(
    vocab: np.ndarray,
    target: int,
    n_neg: int,
    rng: np.random.Generator,
    exclude: Optional[Sequence[int]] = None,
) -> np.ndarray:
    vocab_size = int(len(vocab))
    if n_neg <= 0 or vocab_size <= 1:
        return np.empty((0,), dtype=np.int64)
    seen = {int(target)}
    if exclude is not None:
        for item in exclude:
            seen.add(int(item))
    effective_neg = min(int(n_neg), max(vocab_size - len(seen), 0))
    if effective_neg <= 0:
        return np.empty((0,), dtype=np.int64)
    if vocab_size <= (effective_neg + len(seen)) * 4:
        excl_arr = np.fromiter(seen, dtype=np.int64, count=len(seen))
        pool = vocab[~np.isin(vocab, excl_arr)]
        take = min(int(n_neg), int(len(pool)))
        if take <= 0:
            return np.empty((0,), dtype=np.int64)
        return rng.choice(pool, size=take, replace=False).astype(np.int64)
    chosen: List[int] = []
    while len(chosen) < effective_neg:
        need = effective_neg - len(chosen)
        draw_size = min(need + len(seen) + 16, vocab_size)
        draw_idx = rng.choice(vocab_size, size=draw_size, replace=False)
        for val in vocab[draw_idx]:
            v_int = int(val)
            if v_int not in seen:
                seen.add(v_int)
                chosen.append(v_int)
                if len(chosen) == effective_neg:
                    break
    return np.asarray(chosen, dtype=np.int64)


@torch.no_grad()
def evaluate_poi_scorer(
    model: nn.Module,
    city_entries: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]],
    device: torch.device,
    max_val_seqs: int = 500,
    disable_fourier: bool = False,
    disable_category: bool = False,
) -> Dict[str, float]:
    model.eval()
    loss_sum = 0.0
    hit1_sum = 0.0
    hit5_sum = 0.0
    total = 0

    for city, stats in city_entries:
        coords = city['coords']
        geo_feats = city.get('geo_feats')
        geo_flag = bool(city['is_geo'])
        vocab = city['vocab']
        val_seqs = city['val']
        if len(val_seqs) == 0:
            continue
        limit = min(len(val_seqs), int(max_val_seqs)) if max_val_seqs > 0 else len(val_seqs)
        for idx in range(limit):
            seq = val_seqs[idx]
            if len(seq) < 2:
                continue
            hist = seq[:-1]
            target = int(seq[-1])
            feats = build_candidate_features(
                hist,
                vocab,
                coords,
                geo_flag,
                stats,
                geo_feats=geo_feats,
                disable_fourier=disable_fourier,
                disable_category=disable_category,
            )
            logits = model(torch.from_numpy(feats).to(device))
            target_tensor = torch.tensor(target, dtype=torch.long, device=device)
            loss = F.cross_entropy(logits.unsqueeze(0), target_tensor.unsqueeze(0))
            loss_sum += float(loss.item())

            scores = logits.detach().cpu().numpy()
            hits = compute_hit_at_k(scores, target, ks=(1, 5))
            hit1_sum += hits[1]
            hit5_sum += hits[5]
            total += 1

    return {
        'loss': float(loss_sum / max(total, 1)),
        'hit1': float(hit1_sum / max(total, 1) * 100.0),
        'hit5': float(hit5_sum / max(total, 1) * 100.0),
        'count': int(total),
    }


def _build_epoch_pairs(
    city_entries: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]],
    n_neg: int,
    rng: np.random.Generator,
    disable_fourier: bool = False,
    disable_category: bool = False,
) -> List[np.ndarray]:
    items: List[np.ndarray] = []
    for city, stats in city_entries:
        coords = city['coords']
        geo_feats = city.get('geo_feats')
        geo_flag = bool(city['is_geo'])
        vocab = city['vocab']
        vocab_size = int(len(vocab))
        pop_arr = stats['pop_arr']
        trans_map = stats['trans_map']
        has_stats = len(trans_map) > 0
        top_pop_ids = np.empty((0,), dtype=np.int64)
        top_trans_cache: Dict[int, np.ndarray] = {}
        if has_stats:
            k_pop = min(64, len(pop_arr))
            if k_pop > 0:
                cand_pop = np.argsort(-pop_arr)[:k_pop]
                top_pop_ids = cand_pop[pop_arr[cand_pop] > 0.0].astype(np.int64)
            for src_id, (dst_arr, cnt_arr, _) in trans_map.items():
                if len(dst_arr) > 0:
                    order_t = np.argsort(-cnt_arr)[:48]
                    top_trans_cache[src_id] = dst_arr[order_t]
        for seq in city['train']:
            if len(seq) < 2:
                continue
            hist = seq[:-1]
            target = int(seq[-1])
            effective_neg = min(int(n_neg), max(vocab_size - 1, 0))
            if effective_neg <= 0:
                continue
            max_hist_neg = min(32, effective_neg if effective_neg >= 64 else max(effective_neg // 2, 1))
            hard_negs: List[int] = []
            seen_h = {target}
            for pos in range(len(hist) - 1, -1, -1):
                pid = int(hist[pos])
                if pid not in seen_h:
                    seen_h.add(pid)
                    hard_negs.append(pid)
                    if len(hard_negs) >= max_hist_neg:
                        break
            if has_stats:
                last_poi = int(hist[-1])
                top_dsts = top_trans_cache.get(last_poi)
                if top_dsts is not None:
                    max_trans_neg = min(32, max(effective_neg - len(hard_negs) - 32, 0))
                    added_t = 0
                    for dst_val in top_dsts:
                        if added_t >= max_trans_neg:
                            break
                        di = int(dst_val)
                        if di not in seen_h:
                            seen_h.add(di)
                            hard_negs.append(di)
                            added_t += 1
                if len(top_pop_ids) > 0:
                    max_pop_neg = min(16, max(effective_neg - len(hard_negs) - 32, 0))
                    if max_pop_neg > 0:
                        draw_p = rng.choice(
                            top_pop_ids,
                            size=min(max_pop_neg + 8, len(top_pop_ids)),
                            replace=False,
                        )
                        added_p = 0
                        for pop_val in draw_p:
                            if added_p >= max_pop_neg:
                                break
                            pi = int(pop_val)
                            if pi not in seen_h:
                                seen_h.add(pi)
                                hard_negs.append(pi)
                                added_p += 1
            n_rand = max(effective_neg - len(hard_negs), 0)
            rand_negs = sample_negatives_excluding(
                vocab, target, n_rand, rng, exclude=hard_negs
            )
            if len(hard_negs) == 0 and len(rand_negs) == 0:
                continue
            cands = np.concatenate(
                [
                    np.array([target], dtype=np.int64),
                    np.asarray(hard_negs, dtype=np.int64),
                    rand_negs,
                ]
            )
            feats = build_candidate_features(
                hist,
                cands,
                coords,
                geo_flag,
                stats,
                geo_feats=geo_feats,
                disable_fourier=disable_fourier,
                disable_category=disable_category,
            )
            if has_stats:
                if feats[0, 11] > 0.0:
                    raw_pop = float(np.expm1(float(feats[0, 11]) * 10.0))
                    feats[0, 11] = float(np.log1p(max(raw_pop - 1.0, 0.0)) / 10.0)
                last_poi = int(hist[-1])
                entry = trans_map.get(last_poi)
                if entry is not None:
                    dst_arr, cnt_arr, out_total = entry
                    pos_t = int(np.searchsorted(dst_arr, target))
                    if pos_t < len(dst_arr) and int(dst_arr[pos_t]) == target:
                        raw_tc = float(cnt_arr[pos_t])
                        adj_tc = max(raw_tc - 1.0, 0.0)
                        adj_total = max(float(out_total) - 1.0, 1.0)
                        feats[0, 12] = float(np.log1p(adj_tc) / 5.0)
                        feats[0, 13] = float(adj_tc / adj_total)
                        if len(cands) > 1 and float(out_total) > 1.0:
                            scale_ratio = float(max(float(out_total), 1.0)) / adj_total
                            feats[1:, 13] = (feats[1:, 13] * scale_ratio).astype(np.float32)
            items.append(feats)
    return items


def train_single_seed(
    city_entries: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]],
    seed: int,
    epochs: int,
    n_neg: int,
    batch_size: int,
    hidden: int,
    lr: float,
    weight_decay: float,
    max_val_seqs: int,
    device: torch.device,
    disable_fourier: bool = False,
    disable_category: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    _set_seed(seed)
    rng = np.random.default_rng(seed)

    model = POIScorer(d_in=POI_FEATURE_DIM, hidden=hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(epochs)), eta_min=lr * 0.05
    )

    best_val_loss = float('inf')
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0

    for epoch in range(1, int(epochs) + 1):
        epoch_items = _build_epoch_pairs(
            city_entries,
            n_neg=n_neg,
            rng=rng,
            disable_fourier=disable_fourier,
            disable_category=disable_category,
        )
        if len(epoch_items) == 0:
            raise ValueError('no training POI sequences available')

        model.train()
        order = rng.permutation(len(epoch_items))
        loss_sum = 0.0
        cnt = 0

        for start in range(0, len(order), int(batch_size)):
            idx_slice = order[start:start + int(batch_size)]
            batch_feats = [epoch_items[int(i)] for i in idx_slice]
            c_sizes = {f.shape[0] for f in batch_feats}
            if len(c_sizes) == 1:
                xb = torch.from_numpy(np.stack(batch_feats, axis=0)).to(device)
                logits = model(xb)
            else:
                max_c = max(c_sizes)
                x_pad = np.zeros((len(batch_feats), max_c, POI_FEATURE_DIM), dtype=np.float32)
                m_pad = np.zeros((len(batch_feats), max_c), dtype=np.bool_)
                for i, arr in enumerate(batch_feats):
                    x_pad[i, :arr.shape[0]] = arr
                    m_pad[i, :arr.shape[0]] = True
                logits = model(torch.from_numpy(x_pad).to(device))
                logits = logits.masked_fill(~torch.from_numpy(m_pad).to(device), -1e9)

            targets = torch.zeros(len(batch_feats), dtype=torch.long, device=device)
            loss = F.cross_entropy(logits, targets)
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach().item()) * len(batch_feats)
            cnt += len(batch_feats)

        scheduler.step()
        val_metrics = evaluate_poi_scorer(
            model,
            city_entries,
            device=device,
            max_val_seqs=max_val_seqs,
            disable_fourier=disable_fourier,
            disable_category=disable_category,
        )
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

        print(
            f'[poi][seed={seed}] epoch={epoch}/{epochs} '
            f'train_loss={loss_sum / max(cnt, 1):.4f} '
            f'val_loss={val_metrics["loss"]:.4f} '
            f'val_hit1={val_metrics["hit1"]:.2f} val_hit5={val_metrics["hit5"]:.2f}',
            flush=True,
        )

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = int(epochs)

    model.load_state_dict(best_state, strict=True)
    final_val = evaluate_poi_scorer(
        model,
        city_entries,
        device=device,
        max_val_seqs=max_val_seqs,
        disable_fourier=disable_fourier,
        disable_category=disable_category,
    )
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=['in_domain', 'zero_shot'], required=True)
    parser.add_argument('--city-dir', type=str, default=None)
    parser.add_argument('--source-dirs', type=str, nargs='+', default=None)
    parser.add_argument('--target-name', type=str, default=None)
    parser.add_argument('--output-dir', type=str, required=True)
    parser.add_argument('--seeds', type=str, default='0,1,2')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--n-neg', type=int, default=199)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--train-ratio', type=float, default=0.6)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--data-fraction', type=float, default=1.0)
    parser.add_argument('--disable-fourier', action='store_true')
    parser.add_argument('--disable-category', action='store_true')
    parser.add_argument('--max-val-seqs', type=int, default=500)
    parser.add_argument('--stats-seed', type=int, default=42)
    parser.add_argument('--device', type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.data_fraction <= 0.0 or args.data_fraction > 1.0:
        raise ValueError(f'--data-fraction must be in (0, 1], got {args.data_fraction}')
    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    if not seeds:
        raise ValueError('at least one seed must be provided')

    use_popularity = args.mode == 'in_domain'
    city_entries: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

    if args.mode == 'in_domain':
        if not args.city_dir:
            raise ValueError('--city-dir is required for in_domain mode')
        city = load_poi_city(
            args.city_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            data_fraction=args.data_fraction,
        )
        stats = compute_train_stats(
            city, use_popularity=use_popularity, seed=args.stats_seed
        )
        city_entries.append((city, stats))
    else:
        source_dirs = _parse_dir_list(args.source_dirs)
        if not source_dirs:
            raise ValueError('--source-dirs is required for zero_shot mode')
        for src_dir in source_dirs:
            city = load_poi_city(
                src_dir,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                data_fraction=args.data_fraction,
            )
            stats = compute_train_stats(
                city, use_popularity=use_popularity, seed=args.stats_seed
            )
            city_entries.append((city, stats))

    os.makedirs(args.output_dir, exist_ok=True)
    seed_summaries = []
    saved_paths = []

    run_tag = (
        args.target_name
        if args.target_name
        else (city_entries[0][0]['name'] if args.mode == 'in_domain' else 'loo')
    )
    feature_config = {
        'feature_dim': int(POI_FEATURE_DIM),
        'use_popularity': bool(use_popularity),
        'disable_fourier': bool(args.disable_fourier),
        'disable_category': bool(args.disable_category),
        'data_fraction': float(args.data_fraction),
    }

    for seed in seeds:
        best_state, summary = train_single_seed(
            city_entries=city_entries,
            seed=seed,
            epochs=args.epochs,
            n_neg=args.n_neg,
            batch_size=args.batch_size,
            hidden=args.hidden,
            lr=args.lr,
            weight_decay=args.weight_decay,
            max_val_seqs=args.max_val_seqs,
            device=device,
            disable_fourier=args.disable_fourier,
            disable_category=args.disable_category,
        )
        ckpt_name = f'poi_{args.mode}_{run_tag}_s{seed}.pt'
        ckpt_path = os.path.join(args.output_dir, ckpt_name)
        ckpt_payload = {
            'state_dict': best_state,
            'd_in': int(POI_FEATURE_DIM),
            'hidden': int(args.hidden),
            'arch': 'res_mlp',
            'mode': args.mode,
            'seed': int(seed),
            'feature_config': feature_config,
        }
        torch.save(ckpt_payload, ckpt_path)
        summary['checkpoint'] = os.path.abspath(ckpt_path)
        seed_summaries.append(summary)
        saved_paths.append(os.path.abspath(ckpt_path))

    report = {
        'mode': args.mode,
        'use_popularity': use_popularity,
        'feature_dim': POI_FEATURE_DIM,
        'hidden': int(args.hidden),
        'n_neg': int(args.n_neg),
        'data_fraction': float(args.data_fraction),
        'disable_fourier': bool(args.disable_fourier),
        'disable_category': bool(args.disable_category),
        'cities': [
            {
                'name': city['name'],
                'num_pois': int(len(city['coords'])),
                'is_geo': bool(city['is_geo']),
                'has_geo_feats': city.get('geo_feats') is not None,
                'scale': float(stats['scale']),
                'train_seqs': int(len(city['train'])),
                'val_seqs': int(len(city['val'])),
                'test_seqs': int(len(city['test'])),
            }
            for city, stats in city_entries
        ],
        'seeds': seeds,
        'checkpoints': saved_paths,
        'runs': seed_summaries,
    }
    metrics_path = os.path.join(args.output_dir, f'poi_head_{args.mode}_metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({'saved_metrics': os.path.abspath(metrics_path), 'checkpoints': saved_paths}, indent=2))


if __name__ == '__main__':
    main()
