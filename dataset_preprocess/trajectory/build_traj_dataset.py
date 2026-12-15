import argparse
import ast
import logging
import os
import pickle
import random
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp
from scipy.linalg import block_diag
from shapely.geometry import LineString

from dataset_preprocess.common.graph_code import (
    generate_graph_codes,
    spd_sparse_to_dense,
)
from dataset_preprocess.common.node_features import (
    encode_point_coords,
    encode_polyline_coords,
)
from dataset_preprocess.common.rtree_graph import (
    build_outer_graph,
    partition_graph_nodes,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_road_network(geo_path: str, rel_path: str) -> Tuple[nx.Graph, List[int], Dict[int, int]]:
    graph = nx.Graph()
    geo_df = pd.read_csv(geo_path)
    for _, row in geo_df.iterrows():
        geo_id = int(row["geo_id"])
        coordinates = ast.literal_eval(row["coordinates"])
        graph.add_node(geo_id, geometry=LineString(coordinates), raw_coords=coordinates)

    rel_df = pd.read_csv(rel_path)
    for _, row in rel_df.iterrows():
        origin_id = int(row["origin_id"])
        destination_id = int(row["destination_id"])
        if origin_id in graph and destination_id in graph:
            graph.add_edge(origin_id, destination_id)

    sorted_nodes = sorted(graph.nodes())
    node_to_idx = {node: idx for idx, node in enumerate(sorted_nodes)}
    return graph, sorted_nodes, node_to_idx


def _find_geo_and_rel(directory: str) -> Tuple[Optional[str], Optional[str]]:
    geo_path = None
    rel_path = None
    for fname in sorted(os.listdir(directory)):
        if fname.endswith(".geo") and geo_path is None:
            geo_path = os.path.join(directory, fname)
        elif fname.endswith(".rel") and rel_path is None:
            rel_path = os.path.join(directory, fname)
    return geo_path, rel_path


def _find_trajectory_csv(city_dir: str, explicit_csv: Optional[str] = None) -> str:
    if explicit_csv is not None:
        if not os.path.exists(explicit_csv):
            raise FileNotFoundError(f"Trajectory CSV not found: {explicit_csv}")
        return explicit_csv
    primary = os.path.join(city_dir, "trajectory.csv")
    if os.path.exists(primary):
        return primary
    for fname in sorted(os.listdir(city_dir)):
        if fname.endswith(".csv") and fname not in ("final_traj.csv",):
            return os.path.join(city_dir, fname)
    raise FileNotFoundError(f"No trajectory.csv found in {city_dir}")


def normalize_coords(coords: np.ndarray) -> np.ndarray:
    arr = np.asarray(coords, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    min_lon = float(np.min(arr[:, 0]))
    max_lon = float(np.max(arr[:, 0]))
    min_lat = float(np.min(arr[:, 1]))
    max_lat = float(np.max(arr[:, 1]))
    lon_span = max_lon - min_lon
    lat_span = max_lat - min_lat
    norm_lon = (arr[:, 0] - min_lon) / lon_span if lon_span > 1e-12 else np.full(len(arr), 0.5)
    norm_lat = (arr[:, 1] - min_lat) / lat_span if lat_span > 1e-12 else np.full(len(arr), 0.5)
    return np.column_stack([np.clip(norm_lon, 0.0, 1.0), np.clip(norm_lat, 0.0, 1.0)]).astype(np.float32)


def normalize_polylines(polylines: Sequence[Sequence[Sequence[float]]]) -> List[np.ndarray]:
    all_pts = [pt for pl in polylines for pt in pl]
    if not all_pts:
        return []
    pts_arr = np.asarray(all_pts, dtype=np.float64)
    min_lon = float(np.min(pts_arr[:, 0]))
    max_lon = float(np.max(pts_arr[:, 0]))
    min_lat = float(np.min(pts_arr[:, 1]))
    max_lat = float(np.max(pts_arr[:, 1]))
    lon_span = max_lon - min_lon if (max_lon - min_lon) > 1e-12 else 1.0
    lat_span = max_lat - min_lat if (max_lat - min_lat) > 1e-12 else 1.0
    normalized: List[np.ndarray] = []
    for pl in polylines:
        arr = np.asarray(pl, dtype=np.float64)
        norm_x = np.clip((arr[:, 0] - min_lon) / lon_span, 0.0, 1.0)
        norm_y = np.clip((arr[:, 1] - min_lat) / lat_span, 0.0, 1.0)
        normalized.append(np.column_stack([norm_x, norm_y]).astype(np.float32))
    return normalized


def build_timestamp_mask(timestamps: Sequence[object]) -> List[int]:
    mask: List[int] = []
    for ts in timestamps:
        if ts is None or (isinstance(ts, float) and np.isnan(ts)) or str(ts).strip().lower() in ("", "none", "nan"):
            mask.append(0)
        else:
            mask.append(1)
    return mask


def partition_road_segments_bfs(
    graph: nx.Graph,
    node_indices: Sequence[int],
    idx_to_node: Sequence[int],
    node_to_idx: Dict[int, int],
    group_size: int,
    seed: int = 42,
) -> Tuple[Dict[int, List[int]], Dict[int, int]]:
    rng = random.Random(seed)
    nodes = list(node_indices)
    rng.shuffle(nodes)
    avail = set(nodes)
    p2n: Dict[int, List[int]] = {}
    n2p: Dict[int, int] = {}
    pid = 0
    while avail:
        start = avail.pop()
        group: List[int] = []
        queue: deque = deque([start])
        while queue and len(group) < group_size:
            curr = queue.popleft()
            group.append(curr)
            n2p[curr] = pid
            raw_node = idx_to_node[curr]
            for nb_raw in graph.neighbors(raw_node):
                nb_idx = node_to_idx.get(nb_raw)
                if nb_idx is not None and nb_idx in avail:
                    avail.remove(nb_idx)
                    queue.append(nb_idx)
        for leftover in queue:
            avail.add(leftover)
        p2n[pid] = group
        pid += 1
    return p2n, n2p


def build_grouped_trajectory(
    traj_ids: Sequence[int],
    node2partition: Dict[int, int],
    partition2node: Dict[int, List[int]],
) -> Tuple[List[int], List[int], List[int]]:
    graph_ids: List[int] = []
    is_center: List[int] = []
    group_size: List[int] = []
    prev_group_id: Optional[int] = None
    current_block_pos: Dict[int, int] = {}

    for node_id in traj_ids:
        nid = int(node_id)
        group_id = node2partition[nid]
        if group_id != prev_group_id:
            block_start = len(graph_ids)
            block_nodes = partition2node[group_id]
            graph_ids.extend(block_nodes)
            group_size.append(len(block_nodes))
            current_block_pos = {
                int(n): block_start + offset for offset, n in enumerate(block_nodes)
            }
            prev_group_id = group_id
        is_center.append(current_block_pos[nid])

    return graph_ids, is_center, group_size


def _build_center_attention_matrix(
    group_size: Sequence[int],
    center_positions: Sequence[int],
) -> np.ndarray:
    if not group_size:
        return np.zeros((0, 0), dtype=np.int16)
    blocks = [np.ones((int(sz), int(sz)), dtype=np.int16) for sz in group_size]
    matrix = block_diag(*blocks).astype(np.int16)
    if center_positions:
        idx = np.asarray(center_positions, dtype=np.int64)
        matrix[np.ix_(idx, idx)] = 1
    return matrix


def _load_optional_npz_array(search_dirs: Sequence[str], filename: str) -> Optional[np.ndarray]:
    for directory in search_dirs:
        if not directory:
            continue
        candidate = os.path.join(directory, filename)
        if os.path.exists(candidate):
            if candidate.endswith(".npy"):
                return np.asarray(np.load(candidate), dtype=np.float32)
            loaded = np.load(candidate)
            if "arr_0" in loaded:
                return np.asarray(loaded["arr_0"], dtype=np.float32)
            first_key = next(iter(loaded.files))
            return np.asarray(loaded[first_key], dtype=np.float32)
    return None


def _first_valid_timestamp(timestamps: Sequence[object]) -> str:
    for ts in timestamps:
        text = str(ts).strip()
        if text and text not in ("None", "none"):
            return text
    return ""


def compute_chronological_splits(
    num_items: int,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    if train_ratio <= 0.0 or val_ratio < 0.0 or train_ratio + val_ratio >= 1.0:
        raise ValueError(f"Invalid split ratios: train_ratio={train_ratio}, val_ratio={val_ratio}")
    train_end = int(num_items * train_ratio)
    val_end = int(num_items * (train_ratio + val_ratio))
    return (0, train_end), (train_end, val_end), (val_end, num_items)


def write_trajectory_parquet(
    rows: List[Dict],
    spd_csr: sp.csr_matrix,
    parquet_path: str,
    max_dist: int = 10,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(parquet_path)), exist_ok=True)
    fields = [
        pa.field("graph_ids", pa.list_(pa.int32())),
        pa.field("timestamps", pa.list_(pa.string())),
        pa.field("is_center", pa.list_(pa.int32())),
        pa.field("group_size", pa.list_(pa.int32())),
        pa.field("spd_bias", pa.list_(pa.int32())),
        pa.field("center_matrix", pa.list_(pa.int16())),
    ]
    schema = pa.schema(fields)

    if not rows:
        empty_table = pa.Table.from_arrays(
            [pa.array([], type=field.type) for field in fields],
            schema=schema,
        )
        pq.write_table(empty_table, parquet_path)
        return

    graph_ids_col = []
    timestamps_col = []
    is_center_col = []
    group_size_col = []
    spd_bias_col = []
    center_matrix_col = []

    for row in rows:
        gids = row["graph_ids"]
        gsize = row["group_size"]
        centers = row["is_center"]
        graph_ids_col.append(gids)
        timestamps_col.append(row["timestamps"])
        is_center_col.append(centers)
        group_size_col.append(gsize)
        spd_sub = (
            spd_sparse_to_dense(
                spd_csr[gids, :][:, gids],
                max_dist=max_dist,
                node_ids=gids,
            )
            .reshape(-1)
            .astype(np.int32)
            .tolist()
        )
        spd_bias_col.append(spd_sub)
        center_mat = _build_center_attention_matrix(gsize, centers).reshape(-1).tolist()
        center_matrix_col.append(center_mat)

    table = pa.Table.from_arrays(
        [
            pa.array(graph_ids_col, type=pa.list_(pa.int32())),
            pa.array(timestamps_col, type=pa.list_(pa.string())),
            pa.array(is_center_col, type=pa.list_(pa.int32())),
            pa.array(group_size_col, type=pa.list_(pa.int32())),
            pa.array(spd_bias_col, type=pa.list_(pa.int32())),
            pa.array(center_matrix_col, type=pa.list_(pa.int16())),
        ],
        schema=schema,
    )
    pq.write_table(table, parquet_path)


def build_trajectory_city_dataset(
    city_dir: str,
    output_dir: str,
    group_size: int = 32,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    lappe_dim: int = 8,
    rwse_dim: int = 16,
    spd_max_dist: int = 10,
    min_traj_len: int = 5,
    num_freqs: int = 4,
    max_freq: float = 4.0,
    coord_dim: Optional[int] = None,
    use_polyline_encoding: bool = False,
    partition_method: str = "rtree",
    quantile: float = 0.35,
    seed: int = 42,
    tracks_csv: Optional[str] = None,
    road_features_dir: Optional[str] = None,
) -> Dict:
    geo_path, rel_path = _find_geo_and_rel(city_dir)
    if geo_path is None or rel_path is None:
        raise FileNotFoundError(f"Expected .geo and .rel files inside {city_dir}")

    os.makedirs(output_dir, exist_ok=True)
    geo_feature_dir = os.path.join(output_dir, "geo_feature")
    structure_dir = os.path.join(output_dir, "structure")
    groups_dir = os.path.join(output_dir, "groups")
    os.makedirs(geo_feature_dir, exist_ok=True)
    os.makedirs(structure_dir, exist_ok=True)
    os.makedirs(groups_dir, exist_ok=True)

    road_network, sorted_nodes, node_to_idx = load_road_network(geo_path, rel_path)
    num_nodes = len(sorted_nodes)
    if num_nodes == 0:
        raise ValueError(f"Empty road network loaded from {geo_path}")

    midpoints = []
    polylines = []
    for node in sorted_nodes:
        data = road_network.nodes[node]
        mid = data["geometry"].interpolate(0.5, normalized=True).coords[0]
        midpoints.append([float(mid[0]), float(mid[1])])
        polylines.append(data["raw_coords"])

    coords_arr = np.asarray(midpoints, dtype=np.float32)
    np.save(os.path.join(output_dir, "sp_gt.npy"), coords_arr)

    if use_polyline_encoding:
        norm_polylines = normalize_polylines(polylines)
        fourier_coords = encode_polyline_coords(
            norm_polylines,
            out_dim=coord_dim,
            min_freq=1.0,
            max_freq=max_freq,
            num_freqs=num_freqs,
        )
    else:
        unbiased_coords = normalize_coords(coords_arr)
        fourier_coords = encode_point_coords(
            unbiased_coords,
            out_dim=coord_dim,
            min_freq=1.0,
            max_freq=max_freq,
            num_freqs=num_freqs,
        )
    np.save(os.path.join(geo_feature_dir, "coordinate.npy"), fourier_coords)

    search_dirs = [
        road_features_dir or "",
        city_dir,
        os.path.join(city_dir, "geo_feature"),
        output_dir,
        geo_feature_dir,
    ]
    self_road_type = _load_optional_npz_array(search_dirs, "self_road_type.npz")
    tf_idf_matrix = _load_optional_npz_array(search_dirs, "tf_idf_matrix.npz")

    if self_road_type is not None and tf_idf_matrix is not None and len(self_road_type) == num_nodes and len(tf_idf_matrix) == num_nodes:
        geo_feat_matrix = np.concatenate([self_road_type, tf_idf_matrix], axis=1).astype(np.float32)
        np.savez(os.path.join(geo_feature_dir, "self_road_type.npz"), self_road_type)
        np.savez(os.path.join(geo_feature_dir, "tf_idf_matrix.npz"), tf_idf_matrix)
    else:
        geo_feat_matrix = fourier_coords.astype(np.float32)
    np.save(os.path.join(geo_feature_dir, "geo_feature.npy"), geo_feat_matrix)

    graph_adj = nx.to_scipy_sparse_array(road_network, nodelist=sorted_nodes, format="csr", dtype=np.float64)
    codes = generate_graph_codes(
        graph_adj,
        output_dir=structure_dir,
        pe_dim=lappe_dim,
        walk_length=rwse_dim,
        max_dist=spd_max_dist,
    )
    spd_csr = codes["spd_bias"].tocsr()

    if partition_method == "bfs":
        partition2node, node2partition = partition_road_segments_bfs(
            graph=road_network,
            node_indices=list(range(num_nodes)),
            idx_to_node=sorted_nodes,
            node_to_idx=node_to_idx,
            group_size=group_size,
            seed=seed,
        )
        groups = [partition2node[k] for k in sorted(partition2node.keys())]
    else:
        max_cap = max(2, min(int(group_size), num_nodes))
        min_cap = max(1, min(max_cap // 2, max_cap))
        groups = partition_graph_nodes(
            coords_arr,
            group_size=group_size,
            min_capacity=min_cap,
            max_capacity=max_cap,
        )
        partition2node = {gid: [int(n) for n in group] for gid, group in enumerate(groups)}
        node2partition = {}
        for gid, members in partition2node.items():
            for member in members:
                node2partition[member] = gid

    group_centers = np.array(
        [np.mean(coords_arr[group], axis=0) for group in groups],
        dtype=np.float64,
    )
    outer_graph = build_outer_graph(group_centers, quantile=quantile)

    with open(os.path.join(groups_dir, "partition2node.pkl"), "wb") as f:
        pickle.dump(partition2node, f)
    with open(os.path.join(groups_dir, "node2partition.pkl"), "wb") as f:
        pickle.dump(node2partition, f)
    np.save(os.path.join(groups_dir, "outer_graph.npy"), outer_graph)

    traj_csv_path = _find_trajectory_csv(city_dir, explicit_csv=tracks_csv)
    traj_df = pd.read_csv(traj_csv_path, encoding="utf-8")

    parsed_rows: List[Tuple[str, int, Dict]] = []
    for orig_idx, row in traj_df.iterrows():
        raw_ids_val = row["ids"]
        if isinstance(raw_ids_val, str):
            raw_ids = ast.literal_eval(raw_ids_val)
        elif raw_ids_val is None or (isinstance(raw_ids_val, float) and np.isnan(raw_ids_val)):
            continue
        else:
            raw_ids = raw_ids_val

        if "timestamps" in traj_df.columns:
            raw_ts_val = row["timestamps"]
            if isinstance(raw_ts_val, str):
                raw_ts_stripped = raw_ts_val.strip()
                if not raw_ts_stripped or raw_ts_stripped.lower() in ("nan", "none"):
                    raw_times = [""] * len(raw_ids)
                else:
                    parsed_ts = ast.literal_eval(raw_ts_stripped)
                    raw_times = (
                        list(parsed_ts)
                        if isinstance(parsed_ts, (list, tuple, np.ndarray))
                        else [""] * len(raw_ids)
                    )
            elif raw_ts_val is None or (isinstance(raw_ts_val, float) and np.isnan(raw_ts_val)):
                raw_times = [""] * len(raw_ids)
            elif isinstance(raw_ts_val, (list, tuple, np.ndarray)):
                raw_times = list(raw_ts_val)
            else:
                raw_times = [""] * len(raw_ids)
        else:
            raw_times = [""] * len(raw_ids)

        if len(raw_times) < len(raw_ids):
            raw_times = list(raw_times) + [""] * (len(raw_ids) - len(raw_times))

        mapped_ids: List[int] = []
        mapped_times: List[str] = []
        for rid, ts in zip(raw_ids, raw_times):
            idx_val = node_to_idx.get(int(rid))
            if idx_val is not None and idx_val in node2partition:
                mapped_ids.append(idx_val)
                if ts is None or (isinstance(ts, float) and np.isnan(ts)):
                    mapped_times.append("")
                else:
                    mapped_times.append(str(ts))

        if len(mapped_ids) < min_traj_len:
            continue

        graph_ids, is_center, group_size_list = build_grouped_trajectory(
            mapped_ids,
            node2partition=node2partition,
            partition2node=partition2node,
        )
        ts_mask = build_timestamp_mask(mapped_times)
        sort_key = _first_valid_timestamp(mapped_times)
        parsed_rows.append(
            (
                sort_key,
                int(orig_idx),
                {
                    "ids": mapped_ids,
                    "timestamps": mapped_times,
                    "timestamp_mask": ts_mask,
                    "graph_ids": graph_ids,
                    "is_center": is_center,
                    "group_size": group_size_list,
                },
            )
        )

    has_any_timestamps = any(item[0] != "" for item in parsed_rows)
    if has_any_timestamps:
        parsed_rows.sort(key=lambda item: (item[0] == "", item[0], item[1]))
    ordered_rows = [item[2] for item in parsed_rows]

    final_df = pd.DataFrame(
        ordered_rows,
        columns=["ids", "timestamps", "timestamp_mask", "graph_ids", "is_center", "group_size"],
    )
    final_df.to_csv(os.path.join(output_dir, "final_traj.csv"), index=False)

    (tr0, tr1), (va0, va1), (te0, te1) = compute_chronological_splits(
        len(ordered_rows),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )
    write_trajectory_parquet(
        ordered_rows,
        spd_csr,
        os.path.join(output_dir, "data.parquet"),
        max_dist=spd_max_dist,
    )
    write_trajectory_parquet(
        ordered_rows[tr0:tr1],
        spd_csr,
        os.path.join(output_dir, "train.parquet"),
        max_dist=spd_max_dist,
    )
    write_trajectory_parquet(
        ordered_rows[va0:va1],
        spd_csr,
        os.path.join(output_dir, "val.parquet"),
        max_dist=spd_max_dist,
    )
    write_trajectory_parquet(
        ordered_rows[te0:te1],
        spd_csr,
        os.path.join(output_dir, "test.parquet"),
        max_dist=spd_max_dist,
    )

    logger.info(
        "Built trajectory dataset in %s: nodes=%d groups=%d trajectories=%d (train=%d, val=%d, test=%d)",
        output_dir,
        num_nodes,
        len(groups),
        len(ordered_rows),
        tr1 - tr0,
        va1 - va0,
        te1 - te0,
    )
    return {
        "num_nodes": num_nodes,
        "num_groups": len(groups),
        "num_trajectories": len(ordered_rows),
        "train_trajectories": tr1 - tr0,
        "val_trajectories": va1 - va0,
        "test_trajectories": te1 - te0,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--train-ratio", type=float, default=0.6)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--lappe-dim", type=int, default=8)
    parser.add_argument("--rwse-dim", type=int, default=16)
    parser.add_argument("--spd-max-dist", type=int, default=10)
    parser.add_argument("--min-traj-len", type=int, default=5)
    parser.add_argument("--num-freqs", type=int, default=4)
    parser.add_argument("--max-freq", type=float, default=4.0)
    parser.add_argument("--coord-dim", type=int, default=None)
    parser.add_argument("--use-polyline-encoding", action="store_true")
    parser.add_argument("--partition-method", type=str, choices=["rtree", "bfs"], default="rtree")
    parser.add_argument("--quantile", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tracks-csv", type=str, default=None)
    parser.add_argument("--road-features-dir", type=str, default=None)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    geo_path, rel_path = _find_geo_and_rel(args.city_dir)
    if geo_path is not None and rel_path is not None:
        build_trajectory_city_dataset(
            city_dir=args.city_dir,
            output_dir=args.output_dir,
            group_size=args.group_size,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            lappe_dim=args.lappe_dim,
            rwse_dim=args.rwse_dim,
            spd_max_dist=args.spd_max_dist,
            min_traj_len=args.min_traj_len,
            num_freqs=args.num_freqs,
            max_freq=args.max_freq,
            coord_dim=args.coord_dim,
            use_polyline_encoding=args.use_polyline_encoding,
            partition_method=args.partition_method,
            quantile=args.quantile,
            seed=args.seed,
            tracks_csv=args.tracks_csv,
            road_features_dir=args.road_features_dir,
        )
        return

    city_subdirs = [
        d for d in sorted(os.listdir(args.city_dir)) if os.path.isdir(os.path.join(args.city_dir, d))
    ]
    for city_name in city_subdirs:
        sub_dir = os.path.join(args.city_dir, city_name)
        sub_geo, sub_rel = _find_geo_and_rel(sub_dir)
        if sub_geo is None or sub_rel is None:
            continue
        sub_road_feats = (
            os.path.join(args.road_features_dir, city_name)
            if args.road_features_dir is not None
            else None
        )
        build_trajectory_city_dataset(
            city_dir=sub_dir,
            output_dir=os.path.join(args.output_dir, city_name),
            group_size=args.group_size,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            lappe_dim=args.lappe_dim,
            rwse_dim=args.rwse_dim,
            spd_max_dist=args.spd_max_dist,
            min_traj_len=args.min_traj_len,
            num_freqs=args.num_freqs,
            max_freq=args.max_freq,
            coord_dim=args.coord_dim,
            use_polyline_encoding=args.use_polyline_encoding,
            partition_method=args.partition_method,
            quantile=args.quantile,
            seed=args.seed,
            road_features_dir=sub_road_feats,
        )


if __name__ == "__main__":
    main()
