import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pyarrow.parquet as pq
from datasets import Dataset as HfDataset
from datasets import IterableDataset as HfIterableDataset
from datasets import load_dataset as hf_load_dataset
from scipy.sparse import coo_matrix
from swift.llm import DatasetMeta, RowPreprocessor, register_dataset

DATASET_TYPE = Union[HfDataset, HfIterableDataset]

ASSISTANT_TOKENS = {
    'flow': '<|ST_Gen|>',
    'traj': '<|Traj_Gen|>',
    'poi': '<|POI_Gen|>',
}

VALID_SPLITS = ('train', 'val', 'test', 'all')


def compute_split_bounds(
    total_rows: int,
    split: str = 'train',
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    gap_steps: int = 0,
    pre_split: bool = False,
) -> Tuple[int, int]:
    if split not in VALID_SPLITS:
        raise ValueError(f'unknown split: {split}')
    if total_rows <= 0:
        return 0, 0
    if train_ratio < 0.0 or val_ratio < 0.0 or (train_ratio + val_ratio) > 1.0 + 1e-9:
        raise ValueError(
            f'invalid split ratios: train_ratio={train_ratio}, val_ratio={val_ratio}'
        )
    if gap_steps < 0:
        raise ValueError(f'gap_steps must be non-negative, got {gap_steps}')
    if pre_split or split == 'all':
        return 0, int(total_rows)

    train_raw_end = int(total_rows * train_ratio)
    val_raw_end = int(total_rows * (train_ratio + val_ratio))

    if split == 'train':
        return 0, max(0, train_raw_end - gap_steps)
    if split == 'val':
        start_idx = train_raw_end
        end_idx = max(start_idx, val_raw_end - gap_steps)
        return start_idx, end_idx
    return val_raw_end, int(total_rows)


def _normalize_timestamp_index(val: Any) -> int:
    if isinstance(val, (list, tuple, np.ndarray)):
        val = val[0] if len(val) > 0 else 0
    t = int(val)
    if t < 0:
        t += 65536
    return t


def _extract_timestamp_array(values: Any) -> np.ndarray:
    if isinstance(values, np.ndarray) and values.dtype != object:
        arr = values.astype(np.int64, copy=False).reshape(-1)
        return np.where(arr < 0, arr + 65536, arr)
    if len(values) == 0:
        return np.zeros((0,), dtype=np.int64)
    first = values[0]
    if isinstance(first, (list, tuple, np.ndarray)):
        return np.asarray(
            [_normalize_timestamp_index(v) for v in values],
            dtype=np.int64,
        )
    arr = np.asarray(values, dtype=np.int64)
    return np.where(arr < 0, arr + 65536, arr)


def _read_parquet_timestamps(parquet_path: str) -> Optional[np.ndarray]:
    if not os.path.isfile(parquet_path):
        return None
    pf = pq.ParquetFile(parquet_path)
    if 'timestamp_index' not in pf.schema_arrow.names:
        return None
    table = pq.read_table(parquet_path, columns=['timestamp_index'])
    return _extract_timestamp_array(
        table['timestamp_index'].to_numpy(zero_copy_only=False)
    )


def resolve_split_parquet_path(
    city_dir: str,
    split: str = 'all',
    pre_split: bool = False,
) -> str:
    if pre_split and split != 'all':
        split_path = os.path.join(city_dir, f'{split}.parquet')
        if os.path.isfile(split_path):
            return split_path
    return os.path.join(city_dir, 'data.parquet')


def compute_flow_timestamp_bounds(
    timestamps: np.ndarray,
    split: str = 'train',
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    gap_steps: int = 0,
    pre_split: bool = False,
) -> Tuple[Optional[int], Optional[int]]:
    if split not in VALID_SPLITS:
        raise ValueError(f'unknown split: {split}')
    if train_ratio < 0.0 or val_ratio < 0.0 or (train_ratio + val_ratio) > 1.0 + 1e-9:
        raise ValueError(
            f'invalid split ratios: train_ratio={train_ratio}, val_ratio={val_ratio}'
        )
    if gap_steps < 0:
        raise ValueError(f'gap_steps must be non-negative, got {gap_steps}')
    if pre_split or split == 'all':
        return None, None
    uniq_t = np.unique(np.asarray(timestamps, dtype=np.int64))
    if uniq_t.size == 0:
        return 0, 0
    n_t = int(uniq_t.size)
    tr_idx = int(n_t * train_ratio)
    val_idx = int(n_t * (train_ratio + val_ratio))
    max_t_plus_1 = int(uniq_t[-1]) + 1
    tr_t_cut = int(uniq_t[tr_idx]) if tr_idx < n_t else max_t_plus_1
    val_t_cut = int(uniq_t[val_idx]) if val_idx < n_t else max_t_plus_1
    if split == 'train':
        return None, tr_t_cut - int(gap_steps)
    if split == 'val':
        return tr_t_cut, val_t_cut - int(gap_steps)
    return val_t_cut, None


def _make_timestamp_filter(t_lo: Optional[int], t_hi: Optional[int]):
    def _keep(row: Dict[str, Any]) -> bool:
        t = _normalize_timestamp_index(row['timestamp_index'])
        if t_lo is not None and t < t_lo:
            return False
        if t_hi is not None and t >= t_hi:
            return False
        return True

    return _keep


def _timestamp_selection_indices(
    timestamps: np.ndarray,
    t_lo: Optional[int],
    t_hi: Optional[int],
) -> List[int]:
    mask = np.ones(len(timestamps), dtype=bool)
    if t_lo is not None:
        mask &= timestamps >= t_lo
    if t_hi is not None:
        mask &= timestamps < t_hi
    return np.flatnonzero(mask).tolist()


def discover_modality_dirs(
    root_dir: str,
    data_type: Optional[str] = None,
    split: str = 'all',
    pre_split: bool = False,
) -> List[str]:
    if not root_dir or not os.path.isdir(root_dir):
        return []
    base_dir = root_dir
    if data_type is not None:
        candidate = os.path.join(root_dir, data_type)
        if os.path.isdir(candidate):
            base_dir = candidate

    def _has_parquet(directory: str) -> bool:
        if os.path.isfile(resolve_split_parquet_path(directory, split=split, pre_split=pre_split)):
            return True
        return os.path.isfile(os.path.join(directory, 'data.parquet'))

    if _has_parquet(base_dir):
        return [os.path.abspath(base_dir)]

    dirs = []
    for entry in sorted(os.listdir(base_dir)):
        city_dir = os.path.join(base_dir, entry)
        if os.path.isdir(city_dir) and _has_parquet(city_dir):
            dirs.append(os.path.abspath(city_dir))
    return dirs


def load_parquet_split(
    parquet_path: str,
    split: str = 'train',
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    gap_steps: int = 0,
    pre_split: bool = False,
    streaming: bool = False,
    data_type: Optional[str] = None,
) -> DATASET_TYPE:
    if os.path.isdir(parquet_path):
        resolved_path = resolve_split_parquet_path(
            parquet_path, split=split, pre_split=pre_split
        )
    elif pre_split and split != 'all' and os.path.basename(parquet_path) == 'data.parquet':
        split_candidate = os.path.join(os.path.dirname(parquet_path), f'{split}.parquet')
        resolved_path = split_candidate if os.path.isfile(split_candidate) else parquet_path
    else:
        resolved_path = parquet_path

    dataset = hf_load_dataset(
        'parquet',
        data_files=resolved_path,
        split='train',
        streaming=streaming,
    )
    if pre_split or split == 'all':
        return dataset

    if data_type == 'flow' or data_type is None:
        ts_arr = _read_parquet_timestamps(resolved_path)
        if ts_arr is not None:
            t_lo, t_hi = compute_flow_timestamp_bounds(
                timestamps=ts_arr,
                split=split,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                gap_steps=gap_steps,
                pre_split=pre_split,
            )
            if streaming:
                return dataset.filter(_make_timestamp_filter(t_lo, t_hi))
            return dataset.select(_timestamp_selection_indices(ts_arr, t_lo, t_hi))

    total_rows = pq.ParquetFile(resolved_path).metadata.num_rows
    start_idx, end_idx = compute_split_bounds(
        total_rows=total_rows,
        split=split,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        gap_steps=gap_steps,
        pre_split=pre_split,
    )
    if streaming:
        if start_idx > 0:
            dataset = dataset.skip(start_idx)
        dataset = dataset.take(max(0, end_idx - start_idx))
        return dataset
    return dataset.select(range(start_idx, end_idx))


class STDataPreprocessor(RowPreprocessor):
    def __init__(
        self,
        dir_path: str,
        data_type: str = 'flow',
        eval_mode: bool = False,
        eval_middle: bool = False,
        eval_centers: bool = False,
        mask_centers: bool = False,
        max_nodes: int = 512,
        split: str = 'all',
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        gap_steps: int = 0,
        pre_split: bool = False,
        max_path_distance: int = 8,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if not os.path.isdir(dir_path):
            raise ValueError(f'invalid dataset file path: {dir_path}')
        if data_type not in ASSISTANT_TOKENS:
            raise ValueError(f'unknown data_type: {data_type}')
        if split not in VALID_SPLITS:
            raise ValueError(f'unknown split: {split}')
        self.dir_path = dir_path
        self.data_type = data_type
        self.eval_mode = eval_mode
        self.eval_middle = eval_middle
        self.eval_centers = eval_centers
        self.mask_centers = mask_centers
        self.max_nodes = max_nodes
        self.split = split
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.gap_steps = gap_steps
        self.pre_split = pre_split
        self.max_path_distance = max_path_distance
        self.coords = None
        self.geo_features = None
        self.structure_features = None
        self.sp_gt = None
        self.flow = None
        self.spd_csr = None
        self._dataset_prepared = False

    def __call__(self, dataset: DATASET_TYPE, *args, **kwargs) -> DATASET_TYPE:
        self._dataset_prepared = False
        dataset = self.prepare_dataset(dataset)
        self._dataset_prepared = True
        try:
            return super().__call__(dataset, *args, **kwargs)
        finally:
            self._dataset_prepared = False

    def prepare_dataset(self, dataset: DATASET_TYPE) -> DATASET_TYPE:
        if getattr(self, '_dataset_prepared', False):
            return dataset
        if self.pre_split or self.split == 'all':
            return dataset

        if isinstance(dataset, HfDataset):
            if self.data_type == 'flow' and 'timestamp_index' in dataset.column_names:
                ts_arr = _extract_timestamp_array(dataset['timestamp_index'])
                t_lo, t_hi = compute_flow_timestamp_bounds(
                    timestamps=ts_arr,
                    split=self.split,
                    train_ratio=self.train_ratio,
                    val_ratio=self.val_ratio,
                    gap_steps=self.gap_steps,
                    pre_split=self.pre_split,
                )
                return dataset.select(_timestamp_selection_indices(ts_arr, t_lo, t_hi))
            start_idx, end_idx = compute_split_bounds(
                total_rows=len(dataset),
                split=self.split,
                train_ratio=self.train_ratio,
                val_ratio=self.val_ratio,
                gap_steps=self.gap_steps,
                pre_split=self.pre_split,
            )
            return dataset.select(range(start_idx, end_idx))

        parquet_path = resolve_split_parquet_path(
            self.dir_path, split=self.split, pre_split=self.pre_split
        )
        if self.data_type == 'flow':
            ts_arr = _read_parquet_timestamps(parquet_path)
            if ts_arr is not None:
                t_lo, t_hi = compute_flow_timestamp_bounds(
                    timestamps=ts_arr,
                    split=self.split,
                    train_ratio=self.train_ratio,
                    val_ratio=self.val_ratio,
                    gap_steps=self.gap_steps,
                    pre_split=self.pre_split,
                )
                return dataset.filter(_make_timestamp_filter(t_lo, t_hi))

        if os.path.isfile(parquet_path):
            total_rows = pq.ParquetFile(parquet_path).metadata.num_rows
            start_idx, end_idx = compute_split_bounds(
                total_rows=total_rows,
                split=self.split,
                train_ratio=self.train_ratio,
                val_ratio=self.val_ratio,
                gap_steps=self.gap_steps,
                pre_split=self.pre_split,
            )
            if start_idx > 0:
                dataset = dataset.skip(start_idx)
            dataset = dataset.take(max(0, end_idx - start_idx))
        return dataset

    def _lazy_init_feature_files(self):
        if self.coords is not None:
            return
        self.coords = np.load(
            os.path.join(self.dir_path, 'geo_feature', 'coordinate.npy')
        )
        self.geo_features = np.load(
            os.path.join(self.dir_path, 'geo_feature', 'geo_feature.npy')
        )
        self.structure_features = np.load(
            os.path.join(self.dir_path, 'structure', 'equiv_pe.npy')
        )
        raw_sp_gt = np.asarray(
            np.load(os.path.join(self.dir_path, 'sp_gt.npy')),
            dtype=np.float32,
        )
        if raw_sp_gt.size > 0 and (
            float(raw_sp_gt.min()) < 0.0 or float(raw_sp_gt.max()) > 1.0
        ):
            sp_min = raw_sp_gt.min(axis=0, keepdims=True)
            sp_max = raw_sp_gt.max(axis=0, keepdims=True)
            sp_span = np.where((sp_max - sp_min) > 1e-8, sp_max - sp_min, 1.0)
            raw_sp_gt = (raw_sp_gt - sp_min) / sp_span
        self.sp_gt = np.ascontiguousarray(raw_sp_gt, dtype=np.float32)

        flow_path = os.path.join(self.dir_path, 'data.npz')
        if self.data_type == 'flow' and os.path.exists(flow_path):
            raw_flow = np.load(flow_path)['data']
            if raw_flow.ndim == 3 and raw_flow.shape[-1] == 1:
                raw_flow = raw_flow[..., 0]
            else:
                raw_flow = np.squeeze(raw_flow)
            self.flow = raw_flow
        else:
            self.flow = None

        self.spd_csr = None
        if self.data_type == 'flow':
            spd_path = os.path.join(self.dir_path, 'structure', 'spd_bias.npz')
            if os.path.exists(spd_path):
                z = np.load(spd_path)
                shape = tuple(int(x) for x in z['shape'])
                self.spd_csr = coo_matrix(
                    (z['data'], (z['row'], z['col'])),
                    shape=shape,
                ).tocsr()

    def _build_center_full(self, row: Dict[str, Any], old_total: int):
        center_full = np.zeros((old_total, old_total), dtype=np.float32)
        offset = 0
        for sz in row['group_size']:
            sz = int(sz)
            center_full[offset:offset + sz, offset:offset + sz] = 1.0
            offset += sz
        cpos = np.asarray(row['is_center'], dtype=np.int64)
        cpos = cpos[(cpos >= 0) & (cpos < old_total)]
        center_full[cpos, :] = 1.0
        center_full[:, cpos] = 1.0
        return center_full, cpos

    def _euclid_spd(
        self,
        gids: np.ndarray,
        visible_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        xy = np.asarray(self.sp_gt[gids], dtype=np.float32)
        d = np.sqrt(np.maximum(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1), 0.0))
        max_bin = float(self.max_path_distance - 1)
        if visible_mask is not None and np.any(visible_mask):
            d_vis = d[visible_mask][:, visible_mask]
            dmax = float(d_vis.max()) if d_vis.size > 0 else float(d.max())
        else:
            dmax = float(d.max())
        if dmax <= 0.0 or max_bin <= 0.0:
            return np.zeros_like(d, dtype=np.float32)
        bins = np.rint(d / (dmax / max_bin))
        return np.clip(bins, 0.0, max_bin).astype(np.float32)

    def _select_candidates(
        self,
        members: np.ndarray,
        pos: int,
        group_id: int,
        query_idx: int,
        max_c: int,
    ) -> np.ndarray:
        if len(members) == 0:
            return np.array([pos], dtype=np.int32)
        if len(members) <= max_c:
            if pos in members:
                return members.astype(np.int32)
            if len(members) < max_c:
                return np.append(members, pos).astype(np.int32)
            out = members.astype(np.int32).copy()
            out[-1] = pos
            return out

        others = members[members != pos]
        if self.eval_mode:
            seed = (int(pos) + 1) * 1000003 + (int(group_id) + 1) * 9176 + int(query_idx)
            rng = np.random.default_rng(seed)
            chosen_others = rng.choice(others, size=max_c - 1, replace=False)
            selected = np.empty(max_c, dtype=np.int32)
            selected[:max_c - 1] = chosen_others
            selected[max_c - 1] = pos
            rng.shuffle(selected)
            return selected

        chosen_others = np.random.choice(others, size=max_c - 1, replace=False)
        selected = np.empty(max_c, dtype=np.int32)
        selected[:max_c - 1] = chosen_others
        selected[max_c - 1] = pos
        np.random.shuffle(selected)
        return selected

    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        self._lazy_init_feature_files()

        graph_ids_raw = np.asarray(row['graph_ids'], dtype=np.int64)
        old_total = len(graph_ids_raw)
        n_nodes = min(
            len(self.sp_gt),
            len(self.coords),
            len(self.geo_features),
            len(self.structure_features),
        )
        if self.flow is not None:
            n_nodes = min(n_nodes, int(self.flow.shape[1]))
        if self.spd_csr is not None:
            n_nodes = min(n_nodes, int(self.spd_csr.shape[0]), int(self.spd_csr.shape[1]))

        valid_mask = (graph_ids_raw >= 0) & (graph_ids_raw < n_nodes)
        graph_ids_list = graph_ids_raw[valid_mask]
        if len(graph_ids_list) < 4:
            return None
        if self.max_nodes > 0 and len(graph_ids_list) > self.max_nodes:
            return None

        if 'center_matrix' in row:
            center_full = np.asarray(row['center_matrix'], dtype=np.float32).reshape(
                old_total, old_total
            )
            cpos = np.asarray(row['is_center'], dtype=np.int64)
            cpos = cpos[(cpos >= 0) & (cpos < old_total)]
        else:
            center_full, cpos = self._build_center_full(row, old_total)
        center_mask_raw = np.zeros(old_total, dtype=bool)
        center_mask_raw[cpos] = True
        center_mask = center_mask_raw[valid_mask]
        atten_mask = np.ascontiguousarray(
            center_full[valid_mask][:, valid_mask], dtype=np.float32
        )

        use_centers = self.data_type == 'traj' and (
            (self.eval_mode and self.eval_centers)
            or ((not self.eval_mode) and self.mask_centers)
        )
        pure_data_list = np.where(center_mask if use_centers else ~center_mask)[0]
        n = len(pure_data_list)
        if n < 4:
            return None
        low, high = 0.3, 0.5
        if self.eval_mode:
            frac = 0.5 if use_centers else 0.4
            k = max(1, min(int(frac * n), n - 2, 512))
            start = max(1, (n - k) // 2) if self.eval_middle else n - k
            type_flag = 0
        else:
            k = int(np.random.uniform(low, high) * (n - 2)) + 1
            k = max(1, min(k, n - 2, 512))
            start = np.random.randint(1, n - k)
            type_flag = int(np.random.choice([0, 1], p=[0.6, 0.4]))
        end = start + k - 1

        if self.data_type != 'flow':
            type_flag = 0

        input_mask_types = [
            ['<|flow_mask_start|><|time_mask_start|><|sp_mask|><|time_mask_end|><|flow_mask_end|>'],
            ['<|flow_mask_start|>', '<|flow_mask_end|>'],
        ]
        loss_mask_types = [[1, 0, 1], [0, 0, 1]]
        if self.data_type == 'flow':
            input_mask = input_mask_types[type_flag]
            loss_mask = loss_mask_types[type_flag]
        else:
            input_mask = input_mask_types[0]
            loss_mask = [1, 0, 0]
        mask_spatial = float(loss_mask[0]) > 0.5

        input_prefix = pure_data_list[:start]
        input_middle = pure_data_list[start:end + 1]
        input_suffix = pure_data_list[end + 1:]

        prefix_gids = graph_ids_list[input_prefix]
        middle_gids = graph_ids_list[input_middle]
        suffix_gids = graph_ids_list[input_suffix]

        if self.flow is not None:
            batch_timestamp = row['timestamps']
            batch_timestamp_index = _normalize_timestamp_index(row['timestamp_index'])
            t0, t1 = batch_timestamp_index - 12, batch_timestamp_index
            if t0 < 0 or t1 + 12 > len(self.flow):
                return None
            prefix_flow = self.flow[t0:t1, :][:, prefix_gids]
            suffix_flow = self.flow[t0:t1, :][:, suffix_gids]
            future_flow = self.flow[t1:t1 + 12, :][:, middle_gids]
            input_timestamp = str(batch_timestamp)
        else:
            prefix_flow = np.zeros((12, len(prefix_gids)), dtype=np.float32)
            suffix_flow = np.zeros((12, len(suffix_gids)), dtype=np.float32)
            future_flow = np.zeros((12, len(middle_gids)), dtype=np.float32)
            ts = row.get('timestamps', '')
            if isinstance(ts, (list, tuple, np.ndarray)):
                input_timestamp = str(ts[0]) if len(ts) > 0 else ''
            else:
                input_timestamp = str(ts) if ts is not None else ''

        visible_mask = np.ones(len(graph_ids_list), dtype=bool)
        if mask_spatial:
            visible_mask[input_middle] = False

        neutral_spd = float(self.max_path_distance - 1)
        if 'spd_bias' in row:
            spd_full = np.asarray(row['spd_bias'], dtype=np.float32).reshape(
                old_total, old_total
            )
            spd_bias = np.ascontiguousarray(
                spd_full[valid_mask][:, valid_mask], dtype=np.float32
            )
        elif self.data_type == 'flow' and self.spd_csr is not None:
            spd_bias = (
                self.spd_csr[graph_ids_list][:, graph_ids_list]
                .toarray()
                .astype(np.float32)
            )
            off_diag = ~np.eye(len(graph_ids_list), dtype=bool)
            spd_bias[off_diag & (spd_bias == 0.0)] = neutral_spd
            spd_bias = np.ascontiguousarray(spd_bias, dtype=np.float32)
        else:
            spd_bias = np.ascontiguousarray(
                self._euclid_spd(graph_ids_list, visible_mask=visible_mask),
                dtype=np.float32,
            )

        if mask_spatial:
            spd_bias[input_middle, :] = neutral_spd
            spd_bias[:, input_middle] = neutral_spd
            atten_mask[input_middle, :] = 0.0
            atten_mask[:, input_middle] = 0.0

        coords_arr = np.ascontiguousarray(self.coords[graph_ids_list], dtype=np.float32)
        geo_arr = np.ascontiguousarray(
            self.geo_features[graph_ids_list], dtype=np.float32
        )
        struct_arr = np.ascontiguousarray(
            self.structure_features[graph_ids_list], dtype=np.float32
        )
        geo_features = {
            'coords_feature': coords_arr.tobytes(),
            'coords_shape': [int(x) for x in coords_arr.shape],
            'geo_feature': geo_arr.tobytes(),
            'geo_shape': [int(x) for x in geo_arr.shape],
            'structure_feature': struct_arr.tobytes(),
            'structure_shape': [int(x) for x in struct_arr.shape],
        }
        del coords_arr, geo_arr, struct_arr

        attention_masks = {
            'spd_bias': spd_bias.tobytes(),
            'spd_bias_shape': [int(x) for x in spd_bias.shape],
            'atten_mask': atten_mask.tobytes(),
            'atten_mask_shape': [int(x) for x in atten_mask.shape],
        }
        del spd_bias, atten_mask

        llm_input_content = {
            'input_prefix': np.ascontiguousarray(input_prefix, dtype=np.int32).tobytes(),
            'input_prefix_shape': [int(x) for x in input_prefix.shape],
            'input_middle': np.ascontiguousarray(input_middle, dtype=np.int32).tobytes(),
            'input_middle_shape': [int(x) for x in input_middle.shape],
            'input_suffix': np.ascontiguousarray(input_suffix, dtype=np.int32).tobytes(),
            'input_suffix_shape': [int(x) for x in input_suffix.shape],
        }

        sp_gt = np.ascontiguousarray(self.sp_gt[middle_gids], dtype=np.float32)
        llm_output_content = {
            'output_sp_gt': sp_gt.tobytes(),
            'output_sp_gt_shape': [int(x) for x in sp_gt.shape],
        }
        del sp_gt

        gs = np.asarray(row['group_size'], dtype=np.int64)
        gid_raw = np.repeat(np.arange(len(gs), dtype=np.int64), gs)
        if len(gid_raw) < old_total:
            gid_raw = np.pad(
                gid_raw,
                (0, old_total - len(gid_raw)),
                constant_values=-1,
            )
        gid = gid_raw[:old_total][valid_mask]
        max_c = 128
        cand = np.full((len(input_middle), max_c), -1, dtype=np.int32)
        for qi, pos in enumerate(input_middle):
            pos_int = int(pos)
            g = int(gid[pos_int])
            members = np.flatnonzero(gid == g) if g >= 0 else np.array([pos_int], dtype=np.int64)
            selected = self._select_candidates(members, pos_int, g, qi, max_c)
            cand[qi, :len(selected)] = selected
        llm_output_content['output_cand_index'] = cand.tobytes()
        llm_output_content['output_cand_index_shape'] = [int(x) for x in cand.shape]

        llm_data_mask = {
            'input_middle_mask': input_mask,
            'loss_mask': loss_mask,
        }

        prefix_flow = np.ascontiguousarray(prefix_flow, dtype=np.float32)
        suffix_flow = np.ascontiguousarray(suffix_flow, dtype=np.float32)
        temporal_features = {
            'input_timestamp': input_timestamp,
            'input_prefix_flow': prefix_flow.tobytes(),
            'input_prefix_flow_shape': [int(x) for x in prefix_flow.shape],
            'input_suffix_flow': suffix_flow.tobytes(),
            'input_suffix_flow_shape': [int(x) for x in suffix_flow.shape],
        }
        future_flow = np.ascontiguousarray(future_flow, dtype=np.float32)
        llm_output_content['output_flow_gt'] = future_flow.tobytes()
        llm_output_content['output_flow_gt_shape'] = [int(x) for x in future_flow.shape]
        del prefix_flow, suffix_flow, future_flow

        return {
            'messages': [
                {'role': 'user', 'content': ''},
                {'role': 'assistant', 'content': ASSISTANT_TOKENS[self.data_type]},
            ],
            'geo_features': geo_features,
            'attention_masks': attention_masks,
            'llm_input_content': llm_input_content,
            'llm_data_mask': llm_data_mask,
            'temporal_features': temporal_features,
            'data_type': self.data_type,
            'llm_output_content': llm_output_content,
        }


def register_st_dataset(
    root_dir: str,
    data_type: str = 'flow',
    split: str = 'train',
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    gap_steps: int = 12,
    pre_split: bool = False,
    eval_mode: bool = False,
    eval_middle: bool = False,
    eval_centers: bool = False,
    mask_centers: bool = False,
    max_nodes: int = 512,
) -> List[str]:
    if data_type not in ASSISTANT_TOKENS:
        raise ValueError(f'unknown data_type: {data_type}')
    if split not in VALID_SPLITS:
        raise ValueError(f'unknown split: {split}')

    dataset_names = []
    city_dirs = discover_modality_dirs(
        root_dir,
        data_type=data_type,
        split=split,
        pre_split=pre_split,
    )
    for city_dir in city_dirs:
        city_name = os.path.basename(os.path.normpath(city_dir))
        parquet_path = resolve_split_parquet_path(
            city_dir, split=split, pre_split=pre_split
        )
        current_dataset_name = f'{data_type}_data_{city_name}_{split}'
        preprocessor = STDataPreprocessor(
            dir_path=city_dir,
            data_type=data_type,
            eval_mode=eval_mode,
            eval_middle=eval_middle,
            eval_centers=eval_centers,
            mask_centers=mask_centers,
            max_nodes=max_nodes,
            split=split,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            gap_steps=gap_steps,
            pre_split=pre_split,
        )
        register_dataset(
            DatasetMeta(
                dataset_name=current_dataset_name,
                dataset_path=parquet_path,
                preprocess_func=preprocessor,
            ),
            exist_ok=True,
        )
        dataset_names.append(current_dataset_name)
    return dataset_names
