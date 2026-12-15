import argparse
import json
import os

import numpy as np
import pandas as pd

from ..common.flow_parquet import write_flow_dataframe_to_parquet
from .build_graph_flow import (
    _align_spd_csr,
    _build_split_dataframe,
    _extract_flow_values,
    _find_first_file,
    _find_spd_bias_csr,
    _fit_train_scaler,
    _load_partition_groups,
    _pack_group_permutations,
    _prepare_groups_and_outer_flow,
    _sanitize_flow_array,
    compute_split_anchor_ranges,
)


def _load_grid_flow_series(input_dir, value_col=None):
    grid_file = _find_first_file(input_dir, ".grid")
    if grid_file is not None:
        df = pd.read_csv(grid_file, sep=",")
        df = df.copy()
        num_cols = int(df["column_id"].max()) + 1
        df["_cell_id"] = (
            df["row_id"].astype(np.int64) * num_cols
            + df["column_id"].astype(np.int64)
        )
        df["_flow_value"] = _extract_flow_values(df, value_col=value_col)
        pivoted = df.pivot(index="time", columns="_cell_id", values="_flow_value")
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

    raise FileNotFoundError(f"No .grid or data.npz file found in {input_dir}")


def build_grid_flow_dataset(
    input_dir,
    output_dir,
    train_ratio=0.6,
    val_ratio=0.2,
    hist_len=12,
    pred_len=12,
    warmup_steps=0,
    groups_dir=None,
    max_nodes_per_sample=512,
    num_permutations=100,
    seed=42,
    value_col=None,
    chunk_size=2000,
):
    os.makedirs(output_dir, exist_ok=True)
    resolved_groups_dir = groups_dir if groups_dir is not None else input_dir

    raw_flow, timestamps = _load_grid_flow_series(input_dir, value_col=value_col)
    groups_list = _load_partition_groups(resolved_groups_dir)

    num_timesteps, num_nodes = raw_flow.shape
    split_info = compute_split_anchor_ranges(
        num_timesteps=num_timesteps,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        hist_len=hist_len,
        pred_len=pred_len,
        warmup_steps=warmup_steps,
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
        "warmup_steps": int(warmup_steps),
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
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--max-nodes-per-sample", type=int, default=512)
    parser.add_argument("--num-permutations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--value-col", type=str, default=None)
    parser.add_argument("--chunk-size", type=int, default=2000)
    args = parser.parse_args()

    build_grid_flow_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        hist_len=args.hist_len,
        pred_len=args.pred_len,
        warmup_steps=args.warmup_steps,
        groups_dir=args.groups_dir,
        max_nodes_per_sample=args.max_nodes_per_sample,
        num_permutations=args.num_permutations,
        seed=args.seed,
        value_col=args.value_col,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()
