import argparse
import json
import os
import pickle
import random

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from ..common.flow_parquet import load_spd_bias_csr, write_flow_dataframe_to_parquet


class StandardScaler:
    def __init__(self, mean, std):
        self.mean = float(mean)
        self.std = float(std) if abs(float(std)) >= 1e-8 else 1.0

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return data * self.std + self.mean


def _find_first_file(directory, suffix):
    if not os.path.isdir(directory):
        return None
    for name in sorted(os.listdir(directory)):
        if name.endswith(suffix):
            return os.path.join(directory, name)
    return None


def _load_partition_groups(groups_dir):
    pkl_candidates = [
        os.path.join(groups_dir, "groups", "partition2node.pkl"),
        os.path.join(groups_dir, "partition2node.pkl"),
    ]
    for path in pkl_candidates:
        if os.path.exists(path):
            with open(path, "rb") as f:
                partition2node = pickle.load(f)
            return [
                [int(node) for node in partition2node[key]]
                for key in sorted(partition2node.keys())
            ]

    npy_candidates = [
        os.path.join(groups_dir, "groups", "groups.npy"),
        os.path.join(groups_dir, "groups.npy"),
    ]
    for path in npy_candidates:
        if os.path.exists(path):
            raw_groups = np.load(path, allow_pickle=True)
            return [[int(node) for node in group] for group in raw_groups]

    raise FileNotFoundError(f"No partition2node.pkl or groups.npy found in {groups_dir}")


def _extract_flow_values(df, value_col=None):
    if value_col is not None:
        return df[value_col].astype(np.float64)
    if "traffic_speed" in df.columns:
        return df["traffic_speed"].astype(np.float64)
    if "flow" in df.columns:
        return df["flow"].astype(np.float64)
    if "inflow" in df.columns and "outflow" in df.columns:
        return df["inflow"].astype(np.float64) + df["outflow"].astype(np.float64)
    raise KeyError("Could not find traffic_speed, flow, or inflow/outflow columns")


def _load_graph_flow_series(input_dir, value_col=None):
    dyna_file = _find_first_file(input_dir, ".dyna")
    if dyna_file is not None:
        df = pd.read_csv(dyna_file, sep=",")
        df = df.copy()
        df["_flow_value"] = _extract_flow_values(df, value_col=value_col)
        pivoted = df.pivot(index="time", columns="entity_id", values="_flow_value")
        pivoted = pivoted.sort_index(axis=0).sort_index(axis=1)
        timestamps = [str(ts) for ts in pivoted.index.tolist()]
        raw_flow = pivoted.to_numpy(dtype=np.float32)
        return raw_flow, timestamps

    npz_path = os.path.join(input_dir, "data.npz")
    if os.path.exists(npz_path):
        loaded = np.load(npz_path, allow_pickle=True)
        raw_flow = np.squeeze(loaded["data"]).astype(np.float32)
        if raw_flow.ndim != 2:
            raise ValueError(f"Expected 2D flow array after squeeze, got {raw_flow.shape}")
        if "time" in loaded:
            timestamps = [str(ts) for ts in np.asarray(loaded["time"]).reshape(-1).tolist()]
        else:
            timestamps = [str(i) for i in range(raw_flow.shape[0])]
        return raw_flow, timestamps

    raise FileNotFoundError(f"No .dyna or data.npz file found in {input_dir}")


def _sanitize_flow_array(raw_flow):
    arr = np.asarray(raw_flow, dtype=np.float32)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    if not np.isnan(arr).any():
        return arr
    filled = pd.DataFrame(arr).ffill(axis=0).bfill(axis=0).fillna(0.0)
    return filled.to_numpy(dtype=np.float32)


def _fit_train_scaler(raw_flow, n_train):
    train_raw = np.asarray(raw_flow[:n_train], dtype=np.float64)
    train_raw = np.where(np.isfinite(train_raw), train_raw, np.nan)
    if train_raw.size == 0 or np.all(np.isnan(train_raw)):
        return StandardScaler(mean=0.0, std=1.0)
    return StandardScaler(
        mean=float(np.nanmean(train_raw)),
        std=float(np.nanstd(train_raw)),
    )


def _prepare_groups_and_outer_flow(norm_flow, groups_list):
    num_nodes = int(norm_flow.shape[1])
    valid_groups = []
    for group in groups_list:
        members = [int(node) for node in group if 0 <= int(node) < num_nodes]
        if members:
            valid_groups.append(members)
    if not valid_groups:
        raise ValueError("No valid partition groups within flow node range")

    outer_cols = [
        np.mean(norm_flow[:, members], axis=1, dtype=np.float32)
        for members in valid_groups
    ]
    full_norm_flow = np.concatenate(
        [norm_flow, np.stack(outer_cols, axis=1).astype(np.float32)],
        axis=1,
    )
    new_group_data = [
        list(members) + [num_nodes + idx] for idx, members in enumerate(valid_groups)
    ]
    groups_data_is_center = [[0] * len(members) + [1] for members in valid_groups]
    return full_norm_flow, valid_groups, new_group_data, groups_data_is_center


def _align_spd_csr(spd_csr, total_nodes):
    if spd_csr is None:
        return None
    if spd_csr.shape[0] >= total_nodes and spd_csr.shape[1] >= total_nodes:
        return spd_csr
    coo = spd_csr.tocoo()
    size = max(int(total_nodes), int(spd_csr.shape[0]), int(spd_csr.shape[1]))
    return coo_matrix((coo.data, (coo.row, coo.col)), shape=(size, size)).tocsr()


def _pack_group_permutations(
    new_group_data,
    max_nodes_per_sample,
    num_permutations,
    seed,
):
    cap = max(1, int(max_nodes_per_sample))
    group_indices = list(range(len(new_group_data)))
    all_groups = []
    for perm_idx in range(max(1, int(num_permutations))):
        rng = random.Random(int(seed) + perm_idx)
        shuffled = group_indices.copy()
        rng.shuffle(shuffled)
        batches = []
        current = []
        current_nodes = 0
        for part_idx in shuffled:
            part_size = len(new_group_data[part_idx])
            if current and current_nodes + part_size > cap:
                batches.append(current)
                current = [part_idx]
                current_nodes = part_size
            else:
                current.append(part_idx)
                current_nodes += part_size
        if current:
            batches.append(current)
        all_groups.append(batches)
    return all_groups


def compute_split_anchor_ranges(
    num_timesteps,
    train_ratio=0.6,
    val_ratio=0.2,
    hist_len=12,
    pred_len=12,
    warmup_steps=0,
):
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be in (0, 1)")
    if not (0.0 <= val_ratio < 1.0) or (train_ratio + val_ratio >= 1.0):
        raise ValueError("val_ratio must satisfy 0 <= val_ratio and train_ratio + val_ratio < 1")

    n_train = int(num_timesteps * train_ratio)
    val_end = int(num_timesteps * (train_ratio + val_ratio))
    n_val = val_end - n_train

    full_start = max(int(hist_len), int(warmup_steps))
    full_stop = max(full_start, num_timesteps - int(pred_len) + 1)

    train_start = full_start
    train_stop = max(train_start, n_train - int(pred_len) + 1)

    val_start = max(int(hist_len), n_train)
    val_stop = max(val_start, val_end - int(pred_len) + 1)

    test_start = max(int(hist_len), val_end)
    test_stop = max(test_start, num_timesteps - int(pred_len) + 1)

    return {
        "n_train": n_train,
        "n_val": n_val,
        "n_test": num_timesteps - val_end,
        "full": range(full_start, full_stop),
        "train": range(train_start, train_stop),
        "val": range(val_start, val_stop),
        "test": range(test_start, test_stop),
    }


def _build_split_dataframe(
    anchor_indices,
    timestamps,
    new_group_data,
    groups_data_is_center,
    all_groups,
    num_nodes,
):
    final_ids = []
    final_timestamps = []
    final_is_center = []
    final_time_index = []
    final_group_size = []

    for t_idx in anchor_indices:
        current_group = all_groups[t_idx % len(all_groups)]
        ts_val = [str(timestamps[t_idx])]
        for row_item in current_group:
            row_ids = []
            row_center_mask = []
            row_group_size = []
            for part_idx in row_item:
                group_nodes = new_group_data[part_idx]
                group_mask = groups_data_is_center[part_idx]
                row_ids.extend(group_nodes)
                row_center_mask.extend(group_mask)
                row_group_size.append(len(group_nodes))

            center_positions = [
                pos for pos, flag in enumerate(row_center_mask) if flag == 1
            ]
            if sum(row_group_size) != len(row_ids):
                raise RuntimeError("group_size sum does not match graph_ids length")
            if any(row_ids[pos] < num_nodes for pos in center_positions):
                raise RuntimeError("Center position does not point to an outer node")

            final_ids.append(row_ids)
            final_timestamps.append(ts_val)
            final_is_center.append(center_positions)
            final_time_index.append(int(t_idx))
            final_group_size.append(row_group_size)

    return pd.DataFrame(
        {
            "graph_ids": final_ids,
            "timestamps": final_timestamps,
            "is_center": final_is_center,
            "timestamp_index": final_time_index,
            "group_size": final_group_size,
        }
    )


def _find_spd_bias_csr(search_dirs):
    for base_dir in search_dirs:
        if not base_dir:
            continue
        candidate = os.path.join(base_dir, "structure", "spd_bias.npz")
        if os.path.exists(candidate):
            return load_spd_bias_csr(candidate)
    return None


def build_graph_flow_dataset(
    input_dir,
    output_dir,
    train_ratio=0.6,
    val_ratio=0.2,
    hist_len=12,
    pred_len=12,
    groups_dir=None,
    max_nodes_per_sample=256,
    num_permutations=100,
    seed=42,
    value_col=None,
    chunk_size=2000,
):
    os.makedirs(output_dir, exist_ok=True)
    resolved_groups_dir = groups_dir if groups_dir is not None else input_dir

    raw_flow, timestamps = _load_graph_flow_series(input_dir, value_col=value_col)
    groups_list = _load_partition_groups(resolved_groups_dir)

    num_timesteps, num_nodes = raw_flow.shape
    split_info = compute_split_anchor_ranges(
        num_timesteps=num_timesteps,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        hist_len=hist_len,
        pred_len=pred_len,
    )
    n_train = split_info["n_train"]
    if n_train <= 0:
        raise ValueError("Train split is empty; increase num_timesteps or train_ratio")

    scaler = _fit_train_scaler(raw_flow, n_train)
    clean_flow = _sanitize_flow_array(raw_flow)
    norm_flow = scaler.transform(clean_flow).astype(np.float32)

    (
        full_norm_flow,
        valid_groups,
        new_group_data,
        groups_data_is_center,
    ) = _prepare_groups_and_outer_flow(norm_flow, groups_list)
    total_nodes = int(full_norm_flow.shape[1])

    np.savez_compressed(
        os.path.join(output_dir, "data.npz"),
        data=full_norm_flow[..., None],
        mean=np.float32(scaler.mean),
        std=np.float32(scaler.std),
        time=np.asarray(timestamps),
        time_index=np.arange(num_timesteps, dtype=np.int32),
    )

    all_groups = _pack_group_permutations(
        new_group_data=new_group_data,
        max_nodes_per_sample=max_nodes_per_sample,
        num_permutations=num_permutations,
        seed=seed,
    )

    spd_csr = _align_spd_csr(
        _find_spd_bias_csr([output_dir, input_dir, resolved_groups_dir]),
        total_nodes=total_nodes,
    )
    full_df = _build_split_dataframe(
        anchor_indices=split_info["full"],
        timestamps=timestamps,
        new_group_data=new_group_data,
        groups_data_is_center=groups_data_is_center,
        all_groups=all_groups,
        num_nodes=num_nodes,
    )
    write_flow_dataframe_to_parquet(
        full_df,
        parquet_path=os.path.join(output_dir, "data.parquet"),
        spd_bias_csr=spd_csr,
        chunk_size=chunk_size,
    )

    split_meta = {}
    for split_name in ("train", "val", "test"):
        anchor_range = split_info[split_name]
        split_df = _build_split_dataframe(
            anchor_indices=anchor_range,
            timestamps=timestamps,
            new_group_data=new_group_data,
            groups_data_is_center=groups_data_is_center,
            all_groups=all_groups,
            num_nodes=num_nodes,
        )
        parquet_name = f"{split_name}.parquet"
        parquet_path = os.path.join(output_dir, parquet_name)
        write_flow_dataframe_to_parquet(
            split_df,
            parquet_path=parquet_path,
            spd_bias_csr=spd_csr,
            chunk_size=chunk_size,
        )
        split_meta[split_name] = {
            "start_index": anchor_range.start,
            "stop_index": anchor_range.stop,
            "num_timesteps": len(anchor_range),
            "num_samples": int(len(split_df)),
            "parquet_path": parquet_name,
        }

    meta = {
        "mean": scaler.mean,
        "std": scaler.std,
        "num_nodes": int(num_nodes),
        "num_inner_nodes": int(num_nodes),
        "num_partitions": int(len(valid_groups)),
        "num_total_nodes": int(total_nodes),
        "num_timesteps": int(num_timesteps),
        "num_samples": int(len(full_df)),
        "parquet_path": "data.parquet",
        "hist_len": int(hist_len),
        "pred_len": int(pred_len),
        "train_ratio": float(train_ratio),
        "val_ratio": float(val_ratio),
        "n_train": int(split_info["n_train"]),
        "n_val": int(split_info["n_val"]),
        "n_test": int(split_info["n_test"]),
        "splits": split_meta,
    }
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--groups-dir", type=str, default=None)
    parser.add_argument("--train-ratio", type=float, default=0.6)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--hist-len", type=int, default=12)
    parser.add_argument("--pred-len", type=int, default=12)
    parser.add_argument("--max-nodes-per-sample", type=int, default=256)
    parser.add_argument("--num-permutations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--value-col", type=str, default=None)
    parser.add_argument("--chunk-size", type=int, default=2000)
    args = parser.parse_args()

    build_graph_flow_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        hist_len=args.hist_len,
        pred_len=args.pred_len,
        groups_dir=args.groups_dir,
        max_nodes_per_sample=args.max_nodes_per_sample,
        num_permutations=args.num_permutations,
        seed=args.seed,
        value_col=args.value_col,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()
