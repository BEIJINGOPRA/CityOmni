import argparse
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

from cityomni.eval.metrics import (
    compute_dtw_km,
    compute_hausdorff_km,
    compute_hit_at_k,
    compute_loc_freq_jsd,
    haversine_m,
)
from cityomni.train.train_traj_head import (
    TRAJ_FEATURE_DIM,
    CenterScorer,
    compute_train_transitions,
    extract_row_samples,
    extract_step_features,
    load_geo_coords,
    load_traj_city,
    split_row_bounds,
)


class _LegacyCenterScorer(nn.Module):
    def __init__(self, d_in: int = 26, hidden: int = 128):
        super().__init__()
        self.d_in = int(d_in)
        self.hidden = int(hidden)
        self.net = nn.Sequential(
            nn.Linear(self.d_in, self.hidden),
            nn.GELU(),
            nn.LayerNorm(self.hidden),
            nn.Linear(self.hidden, self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _extract_state_dict(obj: Any) -> Dict[str, torch.Tensor]:
    if isinstance(obj, dict):
        if 'state_dict' in obj and isinstance(obj['state_dict'], dict):
            return obj['state_dict']
        if 'model_state_dict' in obj and isinstance(obj['model_state_dict'], dict):
            return obj['model_state_dict']
    return obj


def _select_bundle_entries(
    section: Dict[str, Any],
    mode: str,
    city_name: str,
    seeds: Optional[Sequence[int]] = None,
) -> List[Tuple[str, Any]]:
    mode_tags = ('in_domain', 'in') if mode == 'in_domain' else ('zero_shot', 'zs')
    name_variants = list(dict.fromkeys([
        city_name,
        city_name.replace('-', '_'),
        city_name.replace('_', '-'),
    ]))
    if seeds:
        selected: List[Tuple[str, Any]] = []
        for seed in seeds:
            matched = None
            for tag in mode_tags:
                for nm in name_variants:
                    cand = f'traj_{tag}_{nm}_s{seed}'
                    if cand in section:
                        matched = cand
                        break
                if matched is not None:
                    break
            if matched is None:
                for tag in mode_tags:
                    cand = f'traj_{tag}_loo_s{seed}'
                    if cand in section:
                        matched = cand
                        break
            if matched is None:
                for tag in mode_tags:
                    cand = f'traj_head_{tag}_s{seed}'
                    if cand in section:
                        matched = cand
                        break
            if matched is not None:
                selected.append((matched, section[matched]))
        if selected:
            return selected

    seeded_matches: List[Tuple[int, str, Any]] = []
    exact_matches: List[Tuple[str, Any]] = []
    for tag in mode_tags:
        for nm in name_variants:
            prefix = f'traj_{tag}_{nm}'
            pat = re.compile(rf'^{re.escape(prefix)}_s(\d+)$')
            for key, val in section.items():
                m = pat.match(key)
                if m:
                    seeded_matches.append((int(m.group(1)), key, val))
                elif key == prefix:
                    exact_matches.append((key, val))
        if seeded_matches or exact_matches:
            break

    if not seeded_matches and not exact_matches:
        for tag in mode_tags:
            prefix = f'traj_{tag}_loo'
            pat = re.compile(rf'^{re.escape(prefix)}_s(\d+)$')
            for key, val in section.items():
                m = pat.match(key)
                if m:
                    seeded_matches.append((int(m.group(1)), key, val))
                elif key == prefix:
                    exact_matches.append((key, val))
            if seeded_matches or exact_matches:
                break

    if not seeded_matches and not exact_matches:
        for tag in mode_tags:
            prefix = f'traj_head_{tag}'
            pat = re.compile(rf'^{re.escape(prefix)}_s(\d+)$')
            for key, val in section.items():
                m = pat.match(key)
                if m:
                    seeded_matches.append((int(m.group(1)), key, val))
                elif key == prefix:
                    exact_matches.append((key, val))
            if seeded_matches or exact_matches:
                break

    if seeded_matches:
        seeded_matches.sort(key=lambda item: item[0])
        return [(k, v) for _, k, v in seeded_matches]
    if exact_matches:
        return exact_matches
    raise KeyError(
        f'no matching trajectory checkpoints in bundle for mode={mode}, city={city_name}; '
        f'available={sorted(section.keys())}'
    )


def _instantiate_scorer(
    obj: Any,
    sd: Dict[str, torch.Tensor],
    mode: str,
    device: str,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    meta_src = obj if isinstance(obj, dict) and ('state_dict' in obj or 'model_state_dict' in obj) else {}
    if 'in_proj.0.weight' in sd:
        d_in = int(meta_src.get('d_in', sd['in_proj.0.weight'].shape[1]))
        hidden = int(meta_src.get('hidden', sd['in_proj.0.weight'].shape[0]))
        dropout = float(meta_src.get('dropout', 0.1))
        model: torch.nn.Module = CenterScorer(d_in=d_in, hidden=hidden, dropout=dropout).to(device)
    elif 'net.0.weight' in sd:
        d_in = int(meta_src.get('d_in', sd['net.0.weight'].shape[1]))
        hidden = int(meta_src.get('hidden', sd['net.0.weight'].shape[0]))
        model = _LegacyCenterScorer(d_in=d_in, hidden=hidden).to(device)
    else:
        d_in = int(meta_src.get('d_in', TRAJ_FEATURE_DIM))
        hidden = int(meta_src.get('hidden', 256))
        dropout = float(meta_src.get('dropout', 0.1))
        model = CenterScorer(d_in=d_in, hidden=hidden, dropout=dropout).to(device)

    model.load_state_dict(sd, strict=True)
    model.eval()

    default_trans = (mode == 'in_domain') and (d_in >= TRAJ_FEATURE_DIM)
    use_geo_raw = meta_src.get('use_geo_coords', None)
    meta = {
        'd_in': int(d_in),
        'hidden': int(hidden),
        'use_transitions': bool(meta_src.get('use_transitions', default_trans)),
        'use_geo_coords': (None if use_geo_raw is None else bool(use_geo_raw)),
        'disable_fourier': bool(meta_src.get('disable_fourier', False)),
        'disable_category': bool(meta_src.get('disable_category', False)),
        'disable_history': bool(meta_src.get('disable_history', False)),
        'data_fraction': float(meta_src.get('data_fraction', 1.0)),
    }
    return model, meta


def _load_traj_models(
    mode: str,
    device: str,
    checkpoints: Optional[Sequence[str]] = None,
    bundle_path: Optional[str] = None,
    city_name: Optional[str] = None,
    seeds: Optional[Sequence[int]] = None,
) -> Tuple[List[torch.nn.Module], List[str], Dict[str, Any]]:
    raw_entries: List[Tuple[str, Any]] = []
    if checkpoints:
        for path in checkpoints:
            raw_entries.append((path, torch.load(path, map_location='cpu', weights_only=False)))
    elif bundle_path:
        if not city_name:
            raise ValueError('--city-name is required when using --bundle')
        bundle = torch.load(bundle_path, map_location='cpu', weights_only=False)
        section = bundle.get('trajectory', {})
        raw_entries = _select_bundle_entries(section, mode, city_name, seeds=seeds)
    else:
        raise ValueError('either --checkpoints or --bundle must be provided')

    models: List[torch.nn.Module] = []
    sources: List[str] = []
    metas: List[Dict[str, Any]] = []
    for src, obj in raw_entries:
        sd = _extract_state_dict(obj)
        model, meta = _instantiate_scorer(obj, sd, mode, device)
        models.append(model)
        sources.append(src)
        metas.append(meta)

    merged_meta = dict(metas[0]) if metas else {
        'd_in': int(TRAJ_FEATURE_DIM),
        'hidden': 256,
        'use_transitions': mode == 'in_domain',
        'use_geo_coords': None,
        'disable_fourier': False,
        'disable_category': False,
        'disable_history': False,
        'data_fraction': 1.0,
    }
    return models, sources, merged_meta


def _is_geographic_lonlat(coords: np.ndarray) -> bool:
    if coords.ndim != 2 or coords.shape[1] < 2 or len(coords) == 0:
        return False
    lon = coords[:, 0]
    lat = coords[:, 1]
    finite = np.isfinite(lon) & np.isfinite(lat)
    if not np.any(finite):
        return False
    lon_v = lon[finite]
    lat_v = lat[finite]
    in_bounds = bool(np.all((lon_v >= -180.0) & (lon_v <= 180.0) & (lat_v >= -90.0) & (lat_v <= 90.0)))
    in_unit_box = bool(
        (np.min(lon_v) >= -1.0 - 1e-3)
        and (np.max(lon_v) <= 1.0 + 1e-3)
        and (np.min(lat_v) >= -1.0 - 1e-3)
        and (np.max(lat_v) <= 1.0 + 1e-3)
    )
    return in_bounds and (not in_unit_box)


def _load_metric_coords(
    city_dir: str,
    sp_gt: np.ndarray,
    geo_path: Optional[str],
) -> Tuple[np.ndarray, np.ndarray, bool, str]:
    n_gt = len(sp_gt)
    if geo_path:
        coords_geo = load_geo_coords(geo_path, min_size=n_gt)
        return coords_geo[:, 0], coords_geo[:, 1], True, 'geo_csv'

    coords = sp_gt[:, :2].astype(np.float64)
    if _is_geographic_lonlat(coords):
        return coords[:, 0], coords[:, 1], True, 'sp_gt'

    coord_npy = os.path.join(city_dir, 'geo_feature', 'coordinate.npy')
    if os.path.isfile(coord_npy):
        co = np.load(coord_npy)
        if co.ndim == 2 and co.shape[1] == 2 and _is_geographic_lonlat(co):
            lon = co[:, 0].astype(np.float64)
            lat = co[:, 1].astype(np.float64)
            return lon, lat, True, 'coordinate_npy'

    return coords[:, 0], coords[:, 1], False, 'sp_gt'


def _build_road_knn_index(
    lon: np.ndarray,
    lat: np.ndarray,
    num_gt: int,
    is_geo: bool,
) -> Tuple[cKDTree, np.ndarray, np.ndarray]:
    n_nodes = min(len(lon), len(lat), num_gt)
    valid_mask = np.isfinite(lon[:n_nodes]) & np.isfinite(lat[:n_nodes])
    valid_nodes = np.flatnonzero(valid_mask).astype(np.int64)
    if len(valid_nodes) == 0:
        raise ValueError('no valid road-network nodes with finite coordinates')
    if is_geo:
        mean_lat_rad = float(np.radians(np.mean(lat[valid_nodes])))
        scale_x = float(np.cos(mean_lat_rad))
    else:
        scale_x = 1.0
    index_coords = np.zeros((n_nodes, 2), dtype=np.float64)
    index_coords[valid_nodes, 0] = lon[valid_nodes] * scale_x
    index_coords[valid_nodes, 1] = lat[valid_nodes]
    tree = cKDTree(index_coords[valid_nodes])
    return tree, valid_nodes, index_coords


@torch.no_grad()
def _score_candidates(models: Sequence[torch.nn.Module], feats: np.ndarray, device: str) -> np.ndarray:
    arr = np.asarray(feats, dtype=np.float32)
    preds: List[torch.Tensor] = []
    for m in models:
        d_in = int(getattr(m, 'd_in', arr.shape[1]))
        x_in = arr[:, :d_in] if d_in < arr.shape[1] else arr
        xb = torch.from_numpy(x_in).to(device)
        preds.append(m(xb).reshape(-1))
    logits = torch.stack(preds, dim=0).mean(dim=0)
    return logits.cpu().numpy()


def _argmax_random_tie(scores: np.ndarray, rng: np.random.Generator) -> int:
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0
    finite = np.isfinite(arr)
    if not np.any(finite):
        return int(rng.integers(0, arr.size))
    max_val = float(np.max(arr[finite]))
    tied = np.flatnonzero(finite & (arr == max_val))
    if len(tied) == 1:
        return int(tied[0])
    return int(tied[int(rng.integers(0, len(tied)))])


def _pairwise_euclid(coords_a: np.ndarray, coords_b: np.ndarray) -> np.ndarray:
    a = np.asarray(coords_a, dtype=np.float64)
    b = np.asarray(coords_b, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if b.ndim == 1:
        b = b.reshape(1, -1)
    diff = a[:, None, :2] - b[None, :, :2]
    return np.sqrt(np.maximum(np.sum(diff ** 2, axis=-1), 0.0))


def _compute_hausdorff_euclid(pred_coords: np.ndarray, gt_coords: np.ndarray) -> float:
    a = np.asarray(pred_coords, dtype=np.float64)
    b = np.asarray(gt_coords, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return 0.0
    dist_mat = _pairwise_euclid(a, b)
    d_ab = float(np.max(np.min(dist_mat, axis=1)))
    d_ba = float(np.max(np.min(dist_mat, axis=0)))
    return max(d_ab, d_ba)


def _compute_dtw_euclid(pred_coords: np.ndarray, gt_coords: np.ndarray) -> float:
    a = np.asarray(pred_coords, dtype=np.float64)
    b = np.asarray(gt_coords, dtype=np.float64)
    n = len(a)
    m = len(b)
    if n == 0 or m == 0:
        return 0.0
    dist_mat = _pairwise_euclid(a, b)
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        row_prev = dp[i - 1]
        row_curr = dp[i]
        d_row = dist_mat[i - 1]
        for j in range(1, m + 1):
            best = row_prev[j]
            if row_curr[j - 1] < best:
                best = row_curr[j - 1]
            if row_prev[j - 1] < best:
                best = row_prev[j - 1]
            row_curr[j] = d_row[j - 1] + best
    return float(dp[n, m])


def _build_trans_adj(
    trans_stats: Optional[Dict[str, Any]],
    max_neighbors: int = 32,
) -> Tuple[Optional[Dict[int, Tuple[int, ...]]], Optional[Dict[int, Tuple[int, ...]]], Optional[Dict[str, Any]]]:
    if trans_stats is None:
        return None, None, None
    trans_cnt = trans_stats.get('trans_cnt', {})
    node_cnt = trans_stats.get('node_cnt', {})
    fwd_raw: Dict[int, List[Tuple[int, int]]] = {}
    bwd_raw: Dict[int, List[Tuple[int, int]]] = {}
    rev_trans_cnt: Dict[Tuple[int, int], int] = {}
    rev_out_cnt: Dict[int, int] = {}
    for (u, v), cnt in trans_cnt.items():
        u_i = int(u)
        v_i = int(v)
        c_i = int(cnt)
        fwd_raw.setdefault(u_i, []).append((c_i, v_i))
        bwd_raw.setdefault(v_i, []).append((c_i, u_i))
        rev_key = (v_i, u_i)
        rev_trans_cnt[rev_key] = rev_trans_cnt.get(rev_key, 0) + c_i
        rev_out_cnt[v_i] = rev_out_cnt.get(v_i, 0) + c_i
    cap = max(int(max_neighbors), 1)
    fwd_adj: Dict[int, Tuple[int, ...]] = {}
    for u_i, items in fwd_raw.items():
        items.sort(key=lambda x: (-x[0], x[1]))
        fwd_adj[u_i] = tuple(v_i for _, v_i in items[:cap])
    bwd_adj: Dict[int, Tuple[int, ...]] = {}
    for v_i, items in bwd_raw.items():
        items.sort(key=lambda x: (-x[0], x[1]))
        bwd_adj[v_i] = tuple(u_i for _, u_i in items[:cap])
    rev_stats: Dict[str, Any] = {
        'trans_cnt': rev_trans_cnt,
        'out_cnt': rev_out_cnt,
        'node_cnt': dict(node_cnt),
        'num_rows': int(trans_stats.get('num_rows', 0)),
    }
    return fwd_adj, bwd_adj, rev_stats


def _merge_valid_candidates(
    base_cands: np.ndarray,
    extra_groups: Sequence[Sequence[int]],
    valid_mask: np.ndarray,
    n_nodes: int,
) -> np.ndarray:
    merged: List[int] = []
    seen = set()
    for val in base_cands:
        cid = int(val)
        if 0 <= cid < n_nodes and bool(valid_mask[cid]) and cid not in seen:
            seen.add(cid)
            merged.append(cid)
    for grp in extra_groups:
        for val in grp:
            cid = int(val)
            if 0 <= cid < n_nodes and bool(valid_mask[cid]) and cid not in seen:
                seen.add(cid)
                merged.append(cid)
    return np.asarray(merged, dtype=np.int64)


def _extract_valid_centers(row: pd.Series, max_node: int, valid_node_mask: np.ndarray) -> List[int]:
    gids = np.asarray(row['graph_ids'], dtype=np.int64)
    cpos = np.asarray(row['is_center'], dtype=np.int64)
    cpos = cpos[(cpos >= 0) & (cpos < len(gids))]
    centers: List[int] = []
    for pos in cpos:
        node = int(gids[int(pos)])
        if 0 <= node < max_node and bool(valid_node_mask[node]):
            centers.append(node)
    return centers


@torch.no_grad()
def evaluate_prediction(
    models: Sequence[torch.nn.Module],
    test_df: pd.DataFrame,
    gt_norm: np.ndarray,
    max_rows: int,
    device: str,
    geo_feat: Optional[np.ndarray] = None,
    trans_stats: Optional[Dict[str, Any]] = None,
    disable_fourier: bool = False,
    disable_category: bool = False,
    disable_history: bool = False,
) -> Dict[str, Any]:
    eval_df = test_df.iloc[:max_rows] if max_rows > 0 else test_df
    hit1_sum = 0.0
    hit3_sum = 0.0
    num_samples = 0
    num_rows = 0

    for ri in range(len(eval_df)):
        row = eval_df.iloc[ri]
        samples = extract_row_samples(
            row,
            gt_norm,
            geo_feat=geo_feat,
            trans_stats=trans_stats,
            disable_fourier=disable_fourier,
            disable_category=disable_category,
            disable_history=disable_history,
        )
        if not samples:
            continue
        num_rows += 1
        for sample in samples:
            feats = sample[0]
            target_idx = int(sample[1])
            logits = _score_candidates(models, feats, device)
            hits = compute_hit_at_k(logits, target_idx, ks=(1, 3))
            hit1_sum += hits[1]
            hit3_sum += hits[3]
            num_samples += 1

    acc1 = (100.0 * hit1_sum / num_samples) if num_samples > 0 else 0.0
    acc3 = (100.0 * hit3_sum / num_samples) if num_samples > 0 else 0.0
    return {
        'acc1': float(acc1),
        'acc3': float(acc3),
        'num_samples': int(num_samples),
        'num_rows': int(num_rows),
    }


@torch.no_grad()
def evaluate_recovery(
    models: Sequence[torch.nn.Module],
    test_df: pd.DataFrame,
    gt_norm: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    is_geo: bool,
    coord_source: str,
    tree: cKDTree,
    valid_nodes: np.ndarray,
    index_coords: np.ndarray,
    max_rows: int,
    mask_ratio: float,
    knn_k: int,
    seed: int,
    device: str,
    geo_feat: Optional[np.ndarray] = None,
    trans_stats: Optional[Dict[str, Any]] = None,
    disable_fourier: bool = False,
    disable_category: bool = False,
    disable_history: bool = False,
) -> Dict[str, Any]:
    eval_df = test_df.iloc[:max_rows] if max_rows > 0 else test_df
    n_nodes = len(index_coords)
    valid_mask = np.zeros(n_nodes, dtype=bool)
    valid_mask[valid_nodes] = True
    eff_k = min(int(knn_k), len(valid_nodes))
    rng = np.random.default_rng(seed)
    tie_rng = np.random.default_rng(int(seed) + 1000003)
    fwd_adj, bwd_adj, rev_trans_stats = _build_trans_adj(trans_stats, max_neighbors=eff_k)

    errors_m: List[float] = []
    num_rows = 0

    for ri in range(len(eval_df)):
        centers = _extract_valid_centers(eval_df.iloc[ri], n_nodes, valid_mask)
        if len(centers) < 3:
            continue
        intermediate = np.arange(1, len(centers) - 1, dtype=np.int64)
        n_mask = max(1, int(round(mask_ratio * len(intermediate))))
        n_mask = min(n_mask, len(intermediate))
        masked_set = set(int(x) for x in rng.choice(intermediate, size=n_mask, replace=False))

        recovered_hist: List[int] = []
        total_steps = len(centers)
        num_rows += 1

        for t in range(total_steps):
            if t not in masked_set:
                recovered_hist.append(centers[t])
                continue
            prev_anchor = recovered_hist[-1]
            next_idx = t + 1
            while next_idx < total_steps and next_idx in masked_set:
                next_idx += 1
            next_anchor = centers[next_idx]
            gap = max(next_idx - (t - 1), 2)
            alpha = 1.0 / float(gap)
            interp_pt = (1.0 - alpha) * index_coords[prev_anchor] + alpha * index_coords[next_anchor]
            _, nn_pos = tree.query(interp_pt, k=eff_k)
            knn_cands = valid_nodes[np.atleast_1d(nn_pos).astype(np.int64)]
            extra_groups: List[Sequence[int]] = []
            if fwd_adj is not None:
                extra_groups.append(fwd_adj.get(prev_anchor, ()))
            if bwd_adj is not None and next_idx == t + 1:
                extra_groups.append(bwd_adj.get(next_anchor, ()))
            cand_ids = _merge_valid_candidates(knn_cands, extra_groups, valid_mask, n_nodes)

            feats_fwd = extract_step_features(
                cand_ids,
                recovered_hist,
                t,
                gt_norm,
                geo_feat=geo_feat,
                trans_stats=trans_stats,
                disable_fourier=disable_fourier,
                disable_category=disable_category,
                disable_history=disable_history,
            )
            logits_fwd = _score_candidates(models, feats_fwd, device)

            right_vis = [centers[j] for j in range(t + 1, total_steps) if j not in masked_set]
            rev_right = list(reversed(right_vis[:3]))
            bwd_step = total_steps - 1 - t
            feats_bwd = extract_step_features(
                cand_ids,
                rev_right,
                bwd_step,
                gt_norm,
                geo_feat=geo_feat,
                trans_stats=rev_trans_stats,
                disable_fourier=disable_fourier,
                disable_category=disable_category,
                disable_history=disable_history,
            )
            logits_bwd = _score_candidates(models, feats_bwd, device)
            logits = 0.5 * (logits_fwd + logits_bwd)

            pred_node = int(cand_ids[_argmax_random_tie(logits, tie_rng)])
            true_node = int(centers[t])
            if is_geo:
                err = float(haversine_m(lon[pred_node], lat[pred_node], lon[true_node], lat[true_node]))
            else:
                err = float(np.hypot(lon[pred_node] - lon[true_node], lat[pred_node] - lat[true_node]))
            errors_m.append(err)
            recovered_hist.append(pred_node)

    err_arr = np.asarray(errors_m, dtype=np.float64)
    mae_val = float(np.mean(err_arr)) if len(err_arr) > 0 else 0.0
    rmse_val = float(np.sqrt(np.mean(err_arr ** 2))) if len(err_arr) > 0 else 0.0
    return {
        'recovery_mae_m': mae_val,
        'recovery_rmse_m': rmse_val,
        'num_masked_points': int(len(err_arr)),
        'num_rows': int(num_rows),
        'mask_ratio': float(mask_ratio),
        'knn_k': int(eff_k),
        'is_geographic': bool(is_geo),
        'coord_unit': 'm' if is_geo else 'normalized',
        'coord_source': coord_source,
    }


@torch.no_grad()
def evaluate_generation(
    models: Sequence[torch.nn.Module],
    test_df: pd.DataFrame,
    gt_norm: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    is_geo: bool,
    coord_source: str,
    tree: cKDTree,
    valid_nodes: np.ndarray,
    index_coords: np.ndarray,
    max_rows: int,
    prefix_len: int,
    knn_k: int,
    device: str,
    seed: int = 42,
    geo_feat: Optional[np.ndarray] = None,
    trans_stats: Optional[Dict[str, Any]] = None,
    disable_fourier: bool = False,
    disable_category: bool = False,
    disable_history: bool = False,
    generation_mode: str = 'od_conditioned',
    od_weight: float = 1.5,
) -> Dict[str, Any]:
    eval_df = test_df.iloc[:max_rows] if max_rows > 0 else test_df
    n_nodes = len(index_coords)
    valid_mask = np.zeros(n_nodes, dtype=bool)
    valid_mask[valid_nodes] = True
    eff_k = min(int(knn_k), len(valid_nodes))
    step_k = min(max(eff_k // 2, 8), len(valid_nodes))
    min_traj_len = max(int(prefix_len) + 1, 5)
    tie_rng = np.random.default_rng(int(seed) + 2000003)
    fwd_adj, _, _ = _build_trans_adj(trans_stats, max_neighbors=eff_k)

    pred_seqs: List[List[int]] = []
    gt_seqs: List[List[int]] = []
    haus_vals: List[float] = []
    dtw_vals: List[float] = []

    for ri in range(len(eval_df)):
        centers = _extract_valid_centers(eval_df.iloc[ri], n_nodes, valid_mask)
        if len(centers) < min_traj_len:
            continue
        total_steps = len(centers)
        pred_hist: List[int] = list(centers[:prefix_len])
        if generation_mode == 'od_conditioned':
            destination = int(centers[-1])
            for t in range(prefix_len, total_steps - 1):
                anchor = pred_hist[-1]
                rem = max(total_steps - 1 - t, 1)
                step_target = index_coords[anchor] + (index_coords[destination] - index_coords[anchor]) / float(rem + 1)
                _, nn_anchor = tree.query(index_coords[anchor], k=eff_k)
                _, nn_step = tree.query(step_target, k=step_k)
                extra_groups: List[Sequence[int]] = [
                    valid_nodes[np.atleast_1d(nn_step).astype(np.int64)],
                ]
                if fwd_adj is not None:
                    extra_groups.append(fwd_adj.get(anchor, ()))
                cand_ids = _merge_valid_candidates(
                    valid_nodes[np.atleast_1d(nn_anchor).astype(np.int64)],
                    extra_groups,
                    valid_mask,
                    n_nodes,
                )
                feats = extract_step_features(
                    cand_ids,
                    pred_hist,
                    t,
                    gt_norm,
                    geo_feat=geo_feat,
                    trans_stats=trans_stats,
                    disable_fourier=disable_fourier,
                    disable_category=disable_category,
                    disable_history=disable_history,
                )
                logits = _score_candidates(models, feats, device)
                target_norm = gt_norm[anchor] + (gt_norm[destination] - gt_norm[anchor]) / float(rem + 1)
                dist_to_step = np.linalg.norm(gt_norm[cand_ids] - target_norm[None, :], axis=1)
                logits = logits - float(od_weight) * dist_to_step
                pred_node = int(cand_ids[_argmax_random_tie(logits, tie_rng)])
                pred_hist.append(pred_node)
            pred_hist.append(destination)
        else:
            for t in range(prefix_len, total_steps):
                anchor = pred_hist[-1]
                _, nn_pos = tree.query(index_coords[anchor], k=eff_k)
                cand_ids = valid_nodes[np.atleast_1d(nn_pos).astype(np.int64)]
                feats = extract_step_features(
                    cand_ids,
                    pred_hist,
                    t,
                    gt_norm,
                    geo_feat=geo_feat,
                    trans_stats=trans_stats,
                    disable_fourier=disable_fourier,
                    disable_category=disable_category,
                    disable_history=disable_history,
                )
                logits = _score_candidates(models, feats, device)
                pred_node = int(cand_ids[_argmax_random_tie(logits, tie_rng)])
                pred_hist.append(pred_node)

        pred_seqs.append(pred_hist)
        gt_seqs.append(list(centers))
        pred_coords = np.column_stack([lon[pred_hist], lat[pred_hist]])
        gt_coords = np.column_stack([lon[centers], lat[centers]])
        if is_geo:
            haus_vals.append(compute_hausdorff_km(pred_coords, gt_coords))
            dtw_vals.append(compute_dtw_km(pred_coords, gt_coords))
        else:
            haus_vals.append(_compute_hausdorff_euclid(pred_coords, gt_coords))
            dtw_vals.append(_compute_dtw_euclid(pred_coords, gt_coords))

    locfreq = compute_loc_freq_jsd(pred_seqs, gt_seqs) if pred_seqs else 0.0
    mean_haus = float(np.mean(haus_vals)) if haus_vals else 0.0
    mean_dtw = float(np.mean(dtw_vals)) if dtw_vals else 0.0
    return {
        'locfreq_jsd': float(locfreq),
        'hausdorff_km': mean_haus,
        'dtw_km': mean_dtw,
        'num_trajectories': int(len(pred_seqs)),
        'prefix_len': int(prefix_len),
        'knn_k': int(eff_k),
        'generation_mode': str(generation_mode),
        'is_geographic': bool(is_geo),
        'coord_unit': 'km' if is_geo else 'normalized',
        'coord_source': coord_source,
    }


def evaluate_trajectory(
    city_dir: str,
    task: str = 'all',
    mode: str = 'in_domain',
    test_dir: Optional[str] = None,
    geo_path: Optional[str] = None,
    checkpoints: Optional[Sequence[str]] = None,
    bundle_path: Optional[str] = None,
    city_name: Optional[str] = None,
    seeds: Optional[Sequence[int]] = None,
    max_rows: int = 1500,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    mask_ratio: float = 0.5,
    knn_k: int = 32,
    prefix_len: int = 2,
    seed: int = 42,
    device: Optional[str] = None,
    disable_fourier: bool = False,
    disable_category: bool = False,
    disable_history: bool = False,
    generation_mode: str = 'od_conditioned',
    od_weight: float = 1.5,
) -> Dict[str, Any]:
    dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    cname = city_name or os.path.basename(os.path.normpath(city_dir))

    models, sources, ckpt_meta = _load_traj_models(
        mode=mode,
        device=dev,
        checkpoints=checkpoints,
        bundle_path=bundle_path,
        city_name=cname,
        seeds=seeds,
    )

    eff_disable_fourier = bool(disable_fourier or ckpt_meta['disable_fourier'])
    eff_disable_category = bool(disable_category or ckpt_meta['disable_category'])
    eff_disable_history = bool(disable_history or ckpt_meta['disable_history'])
    eff_use_transitions = (
        False
        if mode == 'zero_shot'
        else (bool(ckpt_meta['use_transitions']) and (not eff_disable_history))
    )
    use_geo_meta = ckpt_meta['use_geo_coords']
    use_geo_for_feats = bool(geo_path) and (
        (ckpt_meta['d_in'] >= TRAJ_FEATURE_DIM) if use_geo_meta is None else bool(use_geo_meta)
    )
    ckpt_data_fraction = float(ckpt_meta.get('data_fraction', 1.0))

    city = load_traj_city(city_dir, geo_path=(geo_path if use_geo_for_feats else None))
    cname = city_name or city['name']
    df = city['df']
    sp_gt = city['sp_gt']
    gt_norm = city['gt_norm']
    geo_feat = city['geo_feat']

    bounds = split_row_bounds(city['num_rows'], train_ratio=train_ratio, val_ratio=val_ratio)
    tr0, tr1 = int(bounds['train'][0]), int(bounds['train'][1])
    if eff_use_transitions:
        train_df = df.iloc[tr0:tr1]
        if 0.0 < ckpt_data_fraction < 1.0 and len(train_df) > 0:
            keep_rows = max(1, int(len(train_df) * ckpt_data_fraction))
            train_df = train_df.iloc[:keep_rows]
        trans_stats: Optional[Dict[str, Any]] = compute_train_transitions(train_df)
    else:
        trans_stats = None

    if test_dir:
        test_df = pd.read_parquet(os.path.join(test_dir, 'data.parquet'))
        split_source = 'test_dir'
    else:
        te0, te1 = int(bounds['test'][0]), int(bounds['test'][1])
        test_df = df.iloc[te0:te1]
        split_source = f'test_split[{te0}:{te1}]'

    result: Dict[str, Any] = {
        'city': cname,
        'mode': mode,
        'task': task,
        'split_source': split_source,
        'num_models': len(models),
        'sources': sources,
        'max_rows': int(max_rows),
        'feature_config': {
            'd_in': int(ckpt_meta['d_in']),
            'hidden': int(ckpt_meta['hidden']),
            'use_transitions': bool(eff_use_transitions),
            'use_geo_coords': bool(use_geo_for_feats),
            'disable_fourier': bool(eff_disable_fourier),
            'disable_category': bool(eff_disable_category),
            'disable_history': bool(eff_disable_history),
            'data_fraction': float(ckpt_data_fraction),
            'coord_source_features': city['coord_source'],
            'has_geo_feat': bool(geo_feat is not None),
        },
    }

    if task in ('prediction', 'all'):
        result['prediction'] = evaluate_prediction(
            models,
            test_df,
            gt_norm,
            max_rows=max_rows,
            device=dev,
            geo_feat=geo_feat,
            trans_stats=trans_stats,
            disable_fourier=eff_disable_fourier,
            disable_category=eff_disable_category,
            disable_history=eff_disable_history,
        )

    if task in ('recovery', 'generation', 'all'):
        lon, lat, is_geo, coord_source = _load_metric_coords(city_dir, sp_gt, geo_path)
        tree, valid_nodes, index_coords = _build_road_knn_index(lon, lat, len(gt_norm), is_geo)
        if task in ('recovery', 'all'):
            result['recovery'] = evaluate_recovery(
                models=models,
                test_df=test_df,
                gt_norm=gt_norm,
                lon=lon,
                lat=lat,
                is_geo=is_geo,
                coord_source=coord_source,
                tree=tree,
                valid_nodes=valid_nodes,
                index_coords=index_coords,
                max_rows=max_rows,
                mask_ratio=mask_ratio,
                knn_k=knn_k,
                seed=seed,
                device=dev,
                geo_feat=geo_feat,
                trans_stats=trans_stats,
                disable_fourier=eff_disable_fourier,
                disable_category=eff_disable_category,
                disable_history=eff_disable_history,
            )
        if task in ('generation', 'all'):
            result['generation'] = evaluate_generation(
                models=models,
                test_df=test_df,
                gt_norm=gt_norm,
                lon=lon,
                lat=lat,
                is_geo=is_geo,
                coord_source=coord_source,
                tree=tree,
                valid_nodes=valid_nodes,
                index_coords=index_coords,
                max_rows=max_rows,
                prefix_len=prefix_len,
                knn_k=knn_k,
                device=dev,
                seed=seed,
                geo_feat=geo_feat,
                trans_stats=trans_stats,
                disable_fourier=eff_disable_fourier,
                disable_category=eff_disable_category,
                disable_history=eff_disable_history,
                generation_mode=generation_mode,
                od_weight=od_weight,
            )

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, choices=['prediction', 'recovery', 'generation', 'all'], default='all')
    parser.add_argument('--mode', type=str, choices=['in_domain', 'zero_shot'], default='in_domain')
    parser.add_argument('--city-dir', type=str, required=True)
    parser.add_argument('--test-dir', type=str, default=None)
    parser.add_argument('--geo-path', type=str, default=None)
    parser.add_argument('--checkpoints', type=str, nargs='+', default=None)
    parser.add_argument('--bundle', type=str, default=None)
    parser.add_argument('--city-name', type=str, default=None)
    parser.add_argument('--seeds', type=int, nargs='+', default=None)
    parser.add_argument('--max-rows', type=int, default=1500)
    parser.add_argument('--train-ratio', type=float, default=0.6)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--mask-ratio', type=float, default=0.5)
    parser.add_argument('--knn-k', type=int, default=32)
    parser.add_argument('--prefix-len', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--disable-fourier', action='store_true')
    parser.add_argument('--disable-category', action='store_true')
    parser.add_argument('--disable-history', action='store_true')
    parser.add_argument('--generation-mode', type=str, choices=['od_conditioned', 'prefix_only'], default='od_conditioned')
    parser.add_argument('--od-weight', type=float, default=1.5)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--output-json', type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_trajectory(
        city_dir=args.city_dir,
        task=args.task,
        mode=args.mode,
        test_dir=args.test_dir,
        geo_path=args.geo_path,
        checkpoints=args.checkpoints,
        bundle_path=args.bundle,
        city_name=args.city_name,
        seeds=args.seeds,
        max_rows=args.max_rows,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        mask_ratio=args.mask_ratio,
        knn_k=args.knn_k,
        prefix_len=args.prefix_len,
        seed=args.seed,
        device=args.device,
        disable_fourier=args.disable_fourier,
        disable_category=args.disable_category,
        disable_history=args.disable_history,
        generation_mode=args.generation_mode,
        od_weight=args.od_weight,
    )
    text = json.dumps(result, indent=2)
    print(text)
    if args.output_json:
        out_dir = os.path.dirname(os.path.abspath(args.output_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output_json, 'w', encoding='utf-8') as handle:
            handle.write(text + '\n')


if __name__ == '__main__':
    main()
