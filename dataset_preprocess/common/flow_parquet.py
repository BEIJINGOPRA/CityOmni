import argparse
import ast
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.linalg import block_diag
from scipy.sparse import coo_matrix, csr_matrix

from .graph_code import spd_sparse_to_dense


def safe_literal_eval(val):
    if not isinstance(val, str):
        return val
    try:
        return ast.literal_eval(val)
    except (ValueError, SyntaxError):
        return val


def load_spd_bias_csr(spd_bias_path):
    if spd_bias_path is None or not os.path.exists(spd_bias_path):
        return None
    if spd_bias_path.endswith(".npy"):
        return csr_matrix(np.load(spd_bias_path))
    z = np.load(spd_bias_path)
    shape = tuple(int(x) for x in z["shape"])
    return coo_matrix((z["data"], (z["row"], z["col"])), shape=shape).tocsr()


def _resolve_spd_bias_path(csv_path, spd_bias_path):
    if spd_bias_path is not None:
        return spd_bias_path
    base_dir = os.path.dirname(os.path.abspath(csv_path))
    candidates = [
        os.path.join(base_dir, "structure", "spd_bias.npz"),
        os.path.join(os.path.dirname(base_dir), "structure", "spd_bias.npz"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _normalize_center_positions(is_center, graph_ids, group_size):
    center_list = [int(x) for x in is_center]
    num_nodes = len(graph_ids)
    num_groups = len(group_size)
    if (
        len(center_list) == num_nodes
        and num_nodes > 0
        and set(center_list).issubset({0, 1})
        and sum(center_list) == num_groups
        and (num_groups < num_nodes or center_list == [1] * num_nodes)
    ):
        return [idx for idx, flag in enumerate(center_list) if flag == 1]
    return center_list


def _normalize_timestamp_index(val):
    if isinstance(val, (list, tuple, np.ndarray)):
        return int(val[0])
    return int(val)


def _normalize_timestamps(val):
    if isinstance(val, (list, tuple, np.ndarray)):
        return [str(x) for x in val]
    return [str(val)]


def build_center_attention_matrix(group_size, center_positions):
    if not group_size:
        return np.zeros((0, 0), dtype=np.int8)
    blocks = [np.ones((int(size), int(size)), dtype=np.int8) for size in group_size]
    matrix = block_diag(*blocks).astype(np.int8)
    if len(center_positions) > 0:
        center_index = np.asarray(center_positions, dtype=np.int64)
        matrix[np.ix_(center_index, center_index)] = 1
    return matrix


def _build_parquet_table(df_chunk, spd_csr, max_dist=8):
    chunk = df_chunk.copy()
    if "ids" in chunk.columns and "graph_ids" not in chunk.columns:
        chunk = chunk.rename(columns={"ids": "graph_ids"})
    if "graph_size" in chunk.columns and "group_size" not in chunk.columns:
        chunk = chunk.rename(columns={"graph_size": "group_size"})

    for col in ("timestamps", "is_center", "timestamp_index", "group_size", "graph_ids"):
        if col in chunk.columns:
            chunk[col] = chunk[col].apply(safe_literal_eval)

    normalized_timestamps = []
    normalized_time_idx = []
    normalized_graph_ids = []
    normalized_group_size = []
    normalized_is_center = []
    center_matrices = []
    spd_bias_rows = [] if spd_csr is not None else None

    for _, row_data in chunk.iterrows():
        graph_ids = [int(x) for x in row_data["graph_ids"]]
        group_size = [int(x) for x in row_data["group_size"]]
        center_positions = _normalize_center_positions(
            row_data["is_center"], graph_ids, group_size
        )

        normalized_graph_ids.append(graph_ids)
        normalized_group_size.append(group_size)
        normalized_is_center.append(center_positions)
        normalized_timestamps.append(_normalize_timestamps(row_data["timestamps"]))
        normalized_time_idx.append(_normalize_timestamp_index(row_data["timestamp_index"]))

        matrix = build_center_attention_matrix(group_size, center_positions)
        center_matrices.append(matrix.reshape(-1).astype(np.int16).tolist())

        if spd_csr is not None:
            sub = spd_csr[graph_ids, :][:, graph_ids]
            bias_matrix = spd_sparse_to_dense(
                sub, max_dist=max_dist, node_ids=graph_ids
            ).reshape(-1)
            spd_bias_rows.append(bias_matrix.astype(np.int32).tolist())

    out_dict = {
        "graph_ids": normalized_graph_ids,
        "timestamps": normalized_timestamps,
        "is_center": normalized_is_center,
        "timestamp_index": normalized_time_idx,
        "group_size": normalized_group_size,
        "center_matrix": center_matrices,
    }
    if spd_bias_rows is not None:
        out_dict["spd_bias"] = spd_bias_rows

    out_df = pd.DataFrame(out_dict)
    table = pa.Table.from_pandas(out_df, preserve_index=False)

    schema_mapping = {
        "timestamps": pa.list_(pa.string()),
        "is_center": pa.list_(pa.int32()),
        "timestamp_index": pa.int32(),
        "group_size": pa.list_(pa.int32()),
        "graph_ids": pa.list_(pa.int32()),
        "spd_bias": pa.list_(pa.int32()),
        "center_matrix": pa.list_(pa.int16()),
    }
    for name, target_type in schema_mapping.items():
        col_idx = table.schema.get_field_index(name)
        if col_idx != -1:
            casted = pc.cast(table[name], target_type, safe=True)
            table = table.set_column(col_idx, name, casted)
    return table


def write_flow_dataframe_to_parquet(
    df, parquet_path, spd_bias_csr=None, chunk_size=2000, max_dist=8
):
    os.makedirs(os.path.dirname(os.path.abspath(parquet_path)), exist_ok=True)
    if os.path.exists(parquet_path):
        os.remove(parquet_path)

    total_rows = len(df)
    if total_rows == 0:
        empty_fields = [
            pa.field("graph_ids", pa.list_(pa.int32())),
            pa.field("timestamps", pa.list_(pa.string())),
            pa.field("is_center", pa.list_(pa.int32())),
            pa.field("timestamp_index", pa.int32()),
            pa.field("group_size", pa.list_(pa.int32())),
            pa.field("center_matrix", pa.list_(pa.int16())),
        ]
        if spd_bias_csr is not None:
            empty_fields.append(pa.field("spd_bias", pa.list_(pa.int32())))
        schema = pa.schema(empty_fields)
        empty_table = pa.Table.from_arrays(
            [pa.array([], type=field.type) for field in empty_fields],
            schema=schema,
        )
        pq.write_table(empty_table, parquet_path)
        return parquet_path

    writer = None
    try:
        for start in range(0, total_rows, chunk_size):
            df_chunk = df.iloc[start : start + chunk_size]
            table = _build_parquet_table(df_chunk, spd_bias_csr, max_dist=max_dist)
            if writer is None:
                writer = pq.ParquetWriter(parquet_path, table.schema)
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    return parquet_path


def convert_flow_csv_to_parquet(
    csv_path, parquet_path, chunk_size=2000, spd_bias_path=None, max_dist=8
):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    resolved_spd = _resolve_spd_bias_path(csv_path, spd_bias_path)
    spd_csr = load_spd_bias_csr(resolved_spd)

    os.makedirs(os.path.dirname(os.path.abspath(parquet_path)), exist_ok=True)
    if os.path.exists(parquet_path):
        os.remove(parquet_path)

    writer = None
    try:
        for df_chunk in pd.read_csv(csv_path, chunksize=chunk_size):
            table = _build_parquet_table(df_chunk, spd_csr, max_dist=max_dist)
            if writer is None:
                writer = pq.ParquetWriter(parquet_path, table.schema)
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()

    if writer is None:
        write_flow_dataframe_to_parquet(
            pd.DataFrame(),
            parquet_path,
            spd_bias_csr=spd_csr,
            chunk_size=chunk_size,
            max_dist=max_dist,
        )

    return parquet_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-path", type=str, required=True)
    parser.add_argument("--parquet-path", type=str, required=True)
    parser.add_argument("--spd-bias-path", type=str, default=None)
    parser.add_argument("--chunk-size", type=int, default=2000)
    parser.add_argument("--max-dist", type=int, default=8)
    args = parser.parse_args()

    convert_flow_csv_to_parquet(
        csv_path=args.csv_path,
        parquet_path=args.parquet_path,
        chunk_size=args.chunk_size,
        spd_bias_path=args.spd_bias_path,
        max_dist=args.max_dist,
    )


if __name__ == "__main__":
    main()
