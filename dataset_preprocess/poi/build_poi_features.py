import argparse
import ast
import json
import logging
import os
import pickle
from collections import Counter
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp
import torch
import yaml
from scipy.linalg import block_diag
from shapely.geometry import MultiPoint
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.neighbors import BallTree

from dataset_preprocess.common.graph_code import (
    generate_graph_codes,
    spd_sparse_to_dense,
)
from dataset_preprocess.common.node_features import (
    aggregate_graph_features,
    encode_point_coords,
)
from dataset_preprocess.common.rtree_graph import (
    build_outer_graph,
    partition_graph_nodes,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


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
    normed = np.column_stack([np.clip(norm_lon, 0.0, 1.0), np.clip(norm_lat, 0.0, 1.0)])
    return normed.astype(np.float32)


def build_inner_adjacency(num_nodes: int, groups: Sequence[Sequence[int]]) -> sp.csr_matrix:
    rows: List[int] = []
    cols: List[int] = []
    for group in groups:
        g_list = [int(x) for x in group]
        g_len = len(g_list)
        for i in range(g_len):
            u = g_list[i]
            for j in range(i + 1, g_len):
                v = g_list[j]
                rows.append(u)
                cols.append(v)
                rows.append(v)
                cols.append(u)
    if not rows:
        return sp.csr_matrix((num_nodes, num_nodes), dtype=np.float32)
    data = np.ones(len(rows), dtype=np.float32)
    return sp.coo_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes)).tocsr()


def merge_hierarchical_graph(
    inner_adj: sp.csr_matrix,
    outer_adj: np.ndarray,
    groups: Sequence[Sequence[int]],
) -> Tuple[sp.csr_matrix, nx.Graph]:
    inner_size = inner_adj.shape[0]
    outer_size = outer_adj.shape[0]
    total_size = inner_size + outer_size

    inner_coo = inner_adj.tocoo()
    outer_coo = sp.csr_matrix(outer_adj, dtype=np.float32).tocoo()

    rows = [inner_coo.row, outer_coo.row + inner_size]
    cols = [inner_coo.col, outer_coo.col + inner_size]
    vals = [inner_coo.data.astype(np.float32), outer_coo.data.astype(np.float32)]

    link_rows: List[int] = []
    link_cols: List[int] = []
    for oi, group in enumerate(groups):
        outer_node = oi + inner_size
        for ni in group:
            ni_int = int(ni)
            link_rows.append(ni_int)
            link_cols.append(outer_node)
            link_rows.append(outer_node)
            link_cols.append(ni_int)

    if link_rows:
        rows.append(np.asarray(link_rows, dtype=np.int32))
        cols.append(np.asarray(link_cols, dtype=np.int32))
        vals.append(np.ones(len(link_rows), dtype=np.float32))

    merged_adj = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(total_size, total_size),
    ).tocsr()
    merged_graph = nx.from_scipy_sparse_array(merged_adj)
    return merged_adj, merged_graph


def _parse_timestamp(ts_str: str) -> Optional[datetime]:
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(str(ts_str), fmt)
        except ValueError:
            continue
    return None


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


def _build_grouped_poi_row(
    venue_ids: Sequence[int],
    node2partition: Dict[int, int],
    partition2node: Dict[int, List[int]],
) -> Tuple[List[int], List[int], List[int]]:
    graph_ids: List[int] = []
    is_center: List[int] = []
    group_size: List[int] = []
    prev_group_id: Optional[int] = None
    current_pos_map: Dict[int, int] = {}

    for node_id in venue_ids:
        nid = int(node_id)
        group_id = node2partition[nid]
        if group_id != prev_group_id:
            block_start = len(graph_ids)
            block_nodes = partition2node[group_id]
            graph_ids.extend(block_nodes)
            group_size.append(len(block_nodes))
            current_pos_map = {
                int(n): block_start + offset for offset, n in enumerate(block_nodes)
            }
            prev_group_id = group_id
        is_center.append(current_pos_map[nid])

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


def write_poi_parquet(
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


class POIGeoFeatureBuilder:
    def __init__(
        self,
        merge_yaml_path: str,
        category_vectors_path: str,
        radius_km: float = 0.5,
        group_size: int = 32,
        quantile: float = 0.35,
        lappe_dim: int = 8,
        rwse_dim: int = 16,
        spd_max_dist: int = 10,
        num_freqs: int = 4,
        max_freq: float = 4.0,
        coord_dim: Optional[int] = None,
        max_seq_len: int = 64,
        min_seq_len: int = 5,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
    ):
        self.merge_yaml_path = merge_yaml_path
        self.category_vectors_path = category_vectors_path
        self.radius_km = radius_km
        self.group_size = group_size
        self.quantile = quantile
        self.lappe_dim = lappe_dim
        self.rwse_dim = rwse_dim
        self.spd_max_dist = spd_max_dist
        self.num_freqs = num_freqs
        self.max_freq = max_freq
        self.coord_dim = coord_dim
        self.max_seq_len = max_seq_len
        self.min_seq_len = min_seq_len
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio

        self.poi_categories: Dict[str, List[str]] = {}
        self.poi_to_category: Dict[str, str] = {}
        self.poi_to_category_lower: Dict[str, str] = {}
        self.category_vectors_data: Dict = {}
        self.category_to_idx: Dict[str, int] = {}

        self._load_poi_categories()
        self._load_category_vectors()

    def _load_poi_categories(self) -> None:
        if not os.path.exists(self.merge_yaml_path):
            raise FileNotFoundError(f"Merge YAML not found: {self.merge_yaml_path}")
        with open(self.merge_yaml_path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        self.poi_categories = {
            str(k): [str(v) for v in (items if isinstance(items, list) else [])]
            for k, items in loaded.items()
        }
        for category, poi_list in self.poi_categories.items():
            for poi_name in poi_list:
                self.poi_to_category[poi_name] = category
                self.poi_to_category_lower[poi_name.lower()] = category
        logger.info(
            "Loaded %d categories (%d mapped POI names)",
            len(self.poi_categories),
            len(self.poi_to_category),
        )

    def _load_category_vectors(self) -> None:
        if not os.path.exists(self.category_vectors_path):
            raise FileNotFoundError(f"Category vectors file not found: {self.category_vectors_path}")
        with open(self.category_vectors_path, "rb") as f:
            self.category_vectors_data = pickle.load(f)
        category_order = self.category_vectors_data.get("category_order", [])
        self.category_to_idx = {cat: idx for idx, cat in enumerate(category_order)}

    def get_poi_category(self, poi_name: object) -> str:
        if poi_name is None or (isinstance(poi_name, float) and np.isnan(poi_name)):
            return "unknown"
        name_str = str(poi_name)
        if name_str in ("Caf\x1a\x1a", "Caf\x1a"):
            return "coffee_culture"
        if name_str in self.poi_to_category:
            return self.poi_to_category[name_str]
        name_lower = name_str.lower()
        if name_lower in self.poi_to_category_lower:
            return self.poi_to_category_lower[name_lower]
        for known_lower, category in self.poi_to_category_lower.items():
            if name_lower in known_lower or known_lower in name_lower:
                return category
        logger.debug("Unmapped POI category '%s', assigning 'unknown'", name_str)
        return "unknown"

    def load_city_pois(self, city_dir: str) -> pd.DataFrame:
        pois_file = os.path.join(city_dir, "pois.csv")
        if not os.path.exists(pois_file):
            raise FileNotFoundError(f"pois.csv not found in {city_dir}")
        pois_df = pd.read_csv(pois_file)
        required_cols = ["venue_id", "latitude", "longitude", "category"]
        missing = [col for col in required_cols if col not in pois_df.columns]
        if missing:
            raise ValueError(f"Missing required columns {missing} in {pois_file}")
        pois_df = pois_df.rename(
            columns={
                "venue_id": "poi_id",
                "latitude": "lat",
                "longitude": "lon",
                "category": "original_category",
            }
        )
        pois_df["mapped_category"] = pois_df["original_category"].apply(self.get_poi_category)
        return pois_df

    def extract_neighborhood_tfidf(self, pois_df: pd.DataFrame) -> np.ndarray:
        num_pois = len(pois_df)
        categories = list(self.poi_categories.keys())
        num_cats = len(categories)
        cat_to_col = {cat: idx for idx, cat in enumerate(categories)}

        if num_pois == 0 or num_cats == 0:
            return np.zeros((num_pois, num_cats), dtype=np.float32)

        coords_rad = np.deg2rad(pois_df[["lat", "lon"]].to_numpy(dtype=np.float64))
        tree = BallTree(coords_rad, metric="haversine")
        radius_rad = float(self.radius_km) / 6371.0
        mapped_cats = pois_df["mapped_category"].tolist()

        neighbors_list = tree.query_radius(coords_rad, r=radius_rad)
        count_matrix = np.zeros((num_pois, num_cats), dtype=np.float32)
        for idx, nbrs in enumerate(neighbors_list):
            counts = Counter(mapped_cats[j] for j in nbrs if j != idx)
            for cat, cnt in counts.items():
                col = cat_to_col.get(cat)
                if col is not None:
                    count_matrix[idx, col] = float(cnt)

        transformer = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True)
        return transformer.fit_transform(count_matrix).toarray().astype(np.float32)

    def extract_category_vectors(self, pois_df: pd.DataFrame) -> np.ndarray:
        vector_matrix = np.asarray(self.category_vectors_data["vector_matrix"], dtype=np.float32)
        vector_dim = int(self.category_vectors_data.get("vector_dim", vector_matrix.shape[1] if vector_matrix.ndim == 2 else 0))
        zero_vec = np.zeros(vector_dim, dtype=np.float32)
        vectors = []
        for mapped_cat in pois_df["mapped_category"]:
            cat_idx = self.category_to_idx.get(mapped_cat)
            if cat_idx is not None and cat_idx < len(vector_matrix):
                vectors.append(vector_matrix[cat_idx])
            else:
                vectors.append(zero_vec)
        if not vectors:
            return np.zeros((0, vector_dim), dtype=np.float32)
        return np.stack(vectors, axis=0).astype(np.float32)

    def process_single_poi_traj(
        self,
        venue_ids: Sequence[int],
        local_times: Sequence[str],
        graph: nx.Graph,
    ) -> Tuple[List[List[int]], List[List[str]], List[List[int]]]:
        if not venue_ids:
            return [], [], []

        is_center: List[int] = [0]
        complete_traj_ids: List[int] = [int(venue_ids[0])]
        complete_traj_times: List[str] = [str(local_times[0])]

        for i in range(1, len(venue_ids)):
            current_node = int(venue_ids[i - 1])
            next_node = int(venue_ids[i])
            if current_node == next_node:
                continue
            if graph.has_edge(current_node, next_node):
                complete_traj_ids.append(next_node)
            else:
                try:
                    shortest_path = nx.shortest_path(graph, current_node, next_node)
                    complete_traj_ids.extend(int(n) for n in shortest_path[1:])
                    inter_count = max(0, len(shortest_path) - 2)
                    is_center.extend([1] * inter_count)
                    start_dt = _parse_timestamp(local_times[i - 1])
                    end_dt = _parse_timestamp(local_times[i])
                    steps = len(shortest_path) - 1
                    if start_dt is not None and end_dt is not None and steps > 0:
                        per_step = (end_dt - start_dt) / steps
                        complete_traj_times.extend(
                            (start_dt + per_step * j).strftime("%Y-%m-%d %H:%M:%S")
                            for j in range(1, steps)
                        )
                    else:
                        complete_traj_times.extend([str(local_times[i - 1])] * inter_count)
                except nx.NetworkXNoPath:
                    logger.debug("No path found between %d and %d", current_node, next_node)
                    complete_traj_ids.append(next_node)
            is_center.append(0)
            complete_traj_times.append(str(local_times[i]))

        result_ids: List[List[int]] = []
        result_times: List[List[str]] = []
        result_is_center: List[List[int]] = []
        idx = 0
        total_len = len(complete_traj_ids)

        while total_len - idx > self.max_seq_len:
            result_ids.append(complete_traj_ids[idx : idx + self.max_seq_len])
            result_times.append(complete_traj_times[idx : idx + self.max_seq_len])
            result_is_center.append(is_center[idx : idx + self.max_seq_len])
            idx += self.max_seq_len
            while idx < len(is_center) and is_center[idx] == 1:
                result_ids[-1].append(complete_traj_ids[idx])
                result_times[-1].append(complete_traj_times[idx])
                result_is_center[-1].append(is_center[idx])
                idx += 1
            if 0 < total_len - idx < self.min_seq_len:
                result_ids[-1].extend(complete_traj_ids[idx:])
                result_times[-1].extend(complete_traj_times[idx:])
                result_is_center[-1].extend(is_center[idx:])
                idx = total_len

        if idx < total_len:
            result_ids.append(complete_traj_ids[idx:])
            result_times.append(complete_traj_times[idx:])
            result_is_center.append(is_center[idx:])

        return result_ids, result_times, result_is_center

    def process_checkins(
        self,
        city_dir: str,
        output_dir: str,
        graph: nx.Graph,
        num_inner_pois: int,
        node2partition: Dict[int, int],
        partition2node: Dict[int, List[int]],
        spd_csr: sp.csr_matrix,
    ) -> None:
        checkins_path = os.path.join(city_dir, "checkins.csv")
        if not os.path.exists(checkins_path):
            logger.info("No checkins.csv found in %s; skipping sequence generation", city_dir)
            return

        checkins_df = pd.read_csv(checkins_path)
        if checkins_df.empty:
            logger.warning("Empty checkins.csv in %s", city_dir)
            return

        if "start_time" in checkins_df.columns:
            checkins_df = checkins_df.sort_values("start_time", kind="mergesort").reset_index(drop=True)

        visit_sequences: List[np.ndarray] = []
        parquet_rows: List[Dict] = []
        traj_records: List[Dict] = []

        for _, row in checkins_df.iterrows():
            user_id = row["user_id"]
            raw_venue_ids = ast.literal_eval(row["venue_ids"]) if isinstance(row["venue_ids"], str) else row["venue_ids"]
            raw_times = ast.literal_eval(row["local_times"]) if isinstance(row["local_times"], str) else row["local_times"]

            valid_pairs = [
                (int(vid), str(ts))
                for vid, ts in zip(raw_venue_ids, raw_times)
                if 0 <= int(vid) < num_inner_pois
            ]
            if len(valid_pairs) < 2:
                continue

            venue_ids = [p[0] for p in valid_pairs]
            local_times = [p[1] for p in valid_pairs]
            visit_sequences.append(np.asarray(venue_ids, dtype=np.int64))

            gids, centers, gsize = _build_grouped_poi_row(venue_ids, node2partition, partition2node)
            parquet_rows.append(
                {
                    "graph_ids": gids,
                    "timestamps": local_times,
                    "is_center": centers,
                    "group_size": gsize,
                }
            )

            res_ids, res_times, res_is_center = self.process_single_poi_traj(venue_ids, local_times, graph)
            for ids_chunk, times_chunk, center_chunk in zip(res_ids, res_times, res_is_center):
                traj_records.append(
                    {
                        "user_id": user_id,
                        "poi_id": ids_chunk,
                        "timestamp": times_chunk,
                        "is_center": center_chunk,
                    }
                )

        visits_array = np.empty(len(visit_sequences), dtype=object)
        for idx, seq in enumerate(visit_sequences):
            visits_array[idx] = seq
        np.save(os.path.join(output_dir, "visits_full.npy"), visits_array)

        (tr0, tr1), (va0, va1), (te0, te1) = compute_chronological_splits(
            len(visit_sequences),
            train_ratio=self.train_ratio,
            val_ratio=self.val_ratio,
        )
        np.save(os.path.join(output_dir, "visits_train.npy"), visits_array[tr0:tr1])
        np.save(os.path.join(output_dir, "visits_val.npy"), visits_array[va0:va1])
        np.save(os.path.join(output_dir, "visits_test.npy"), visits_array[te0:te1])

        write_poi_parquet(
            parquet_rows,
            spd_csr,
            os.path.join(output_dir, "data.parquet"),
            max_dist=self.spd_max_dist,
        )
        write_poi_parquet(
            parquet_rows[tr0:tr1],
            spd_csr,
            os.path.join(output_dir, "train.parquet"),
            max_dist=self.spd_max_dist,
        )
        write_poi_parquet(
            parquet_rows[va0:va1],
            spd_csr,
            os.path.join(output_dir, "val.parquet"),
            max_dist=self.spd_max_dist,
        )
        write_poi_parquet(
            parquet_rows[te0:te1],
            spd_csr,
            os.path.join(output_dir, "test.parquet"),
            max_dist=self.spd_max_dist,
        )

        traj_df = pd.DataFrame(traj_records, columns=["user_id", "poi_id", "timestamp", "is_center"])
        traj_df.to_csv(os.path.join(output_dir, "poi_traj.csv"), index=False)

        logger.info(
            "Saved %d visit sequences (train=%d, val=%d, test=%d) to %s",
            len(visit_sequences),
            tr1 - tr0,
            va1 - va0,
            te1 - te0,
            output_dir,
        )

    def process_city(self, city_dir: str, output_dir: str) -> Dict:
        os.makedirs(output_dir, exist_ok=True)
        geo_feature_dir = os.path.join(output_dir, "geo_feature")
        structure_dir = os.path.join(output_dir, "structure")
        groups_dir = os.path.join(output_dir, "groups")
        os.makedirs(geo_feature_dir, exist_ok=True)
        os.makedirs(structure_dir, exist_ok=True)
        os.makedirs(groups_dir, exist_ok=True)

        pois_df = self.load_city_pois(city_dir)
        num_inner = len(pois_df)
        if num_inner == 0:
            raise ValueError(f"No POIs loaded from {city_dir}")

        coords = np.column_stack(
            [
                pois_df["lon"].to_numpy(dtype=np.float64),
                pois_df["lat"].to_numpy(dtype=np.float64),
            ]
        )

        max_capacity = max(2, min(int(self.group_size), num_inner))
        min_capacity = max(1, min(max_capacity // 2, max_capacity))
        groups = partition_graph_nodes(
            coords,
            group_size=self.group_size,
            min_capacity=min_capacity,
            max_capacity=max_capacity,
        )

        multipoints = [MultiPoint([coords[idx] for idx in group]) for group in groups]
        outer_coords = np.array(
            [[mp.centroid.x, mp.centroid.y] for mp in multipoints],
            dtype=np.float64,
        )

        inner_adj = build_inner_adjacency(num_inner, groups)
        outer_adj = build_outer_graph(outer_coords, quantile=self.quantile)
        merged_adj, merged_graph = merge_hierarchical_graph(inner_adj, outer_adj, groups)

        codes = generate_graph_codes(
            merged_adj,
            output_dir=structure_dir,
            pe_dim=self.lappe_dim,
            walk_length=self.rwse_dim,
            max_dist=self.spd_max_dist,
        )

        full_coords = np.concatenate([coords, outer_coords], axis=0).astype(np.float32)
        np.save(os.path.join(output_dir, "sp_gt.npy"), full_coords)

        unbiased_coords = normalize_coords(full_coords)
        with torch.no_grad():
            fourier_coords = encode_point_coords(
                unbiased_coords,
                out_dim=self.coord_dim,
                min_freq=1.0,
                max_freq=self.max_freq,
                num_freqs=self.num_freqs,
            )
        np.save(os.path.join(geo_feature_dir, "coordinate.npy"), fourier_coords)

        p2n: Dict[int, List[int]] = {}
        n2p: Dict[int, int] = {}
        for idx, group in enumerate(groups):
            group_id = idx + num_inner
            group_nodes = [int(n) for n in group]
            p2n[group_id] = group_nodes
            for node in group_nodes:
                n2p[node] = group_id

        with open(os.path.join(groups_dir, "partition2node.pkl"), "wb") as f:
            pickle.dump(p2n, f)
        with open(os.path.join(groups_dir, "node2partition.pkl"), "wb") as f:
            pickle.dump(n2p, f)
        np.save(os.path.join(groups_dir, "groups.npy"), np.array(groups, dtype=object))

        tfidf_matrix = self.extract_neighborhood_tfidf(pois_df)
        category_vectors = self.extract_category_vectors(pois_df)
        inner_geo = np.concatenate([tfidf_matrix, category_vectors], axis=1).astype(np.float32)
        full_geo = aggregate_graph_features(inner_geo, p2n, include_inner=True).astype(np.float32)

        np.save(os.path.join(geo_feature_dir, "geo_feature.npy"), full_geo)
        with open(os.path.join(geo_feature_dir, "poi_geo_vectors.pkl"), "wb") as f:
            pickle.dump(full_geo, f)

        spd_csr = codes["spd_bias"].tocsr()
        self.process_checkins(
            city_dir=city_dir,
            output_dir=output_dir,
            graph=merged_graph,
            num_inner_pois=num_inner,
            node2partition=n2p,
            partition2node=p2n,
            spd_csr=spd_csr,
        )

        meta = {
            "num_inner_nodes": int(num_inner),
            "num_inner_pois": int(num_inner),
            "num_groups": int(len(groups)),
            "num_total_nodes": int(full_coords.shape[0]),
            "geo_feature_dim": int(full_geo.shape[1]),
            "coord_feature_dim": int(fourier_coords.shape[1]),
            "train_ratio": float(self.train_ratio),
            "val_ratio": float(self.val_ratio),
        }
        with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        return meta


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city-dir", type=str, required=True)
    parser.add_argument("--merge-yaml", type=str, required=True)
    parser.add_argument("--category-vectors", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--train-ratio", type=float, default=0.6)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--radius-km", type=float, default=0.5)
    parser.add_argument("--quantile", type=float, default=0.35)
    parser.add_argument("--lappe-dim", type=int, default=8)
    parser.add_argument("--rwse-dim", type=int, default=16)
    parser.add_argument("--spd-max-dist", type=int, default=10)
    parser.add_argument("--num-freqs", type=int, default=4)
    parser.add_argument("--max-freq", type=float, default=4.0)
    parser.add_argument("--coord-dim", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=64)
    parser.add_argument("--min-seq-len", type=int, default=5)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    builder = POIGeoFeatureBuilder(
        merge_yaml_path=args.merge_yaml,
        category_vectors_path=args.category_vectors,
        radius_km=args.radius_km,
        group_size=args.group_size,
        quantile=args.quantile,
        lappe_dim=args.lappe_dim,
        rwse_dim=args.rwse_dim,
        spd_max_dist=args.spd_max_dist,
        num_freqs=args.num_freqs,
        max_freq=args.max_freq,
        coord_dim=args.coord_dim,
        max_seq_len=args.max_seq_len,
        min_seq_len=args.min_seq_len,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )

    if os.path.exists(os.path.join(args.city_dir, "pois.csv")):
        stats = builder.process_city(args.city_dir, args.output_dir)
        logger.info("Finished POI feature build: %s", stats)
        return

    city_subdirs = [
        d
        for d in sorted(os.listdir(args.city_dir))
        if os.path.isdir(os.path.join(args.city_dir, d))
        and os.path.exists(os.path.join(args.city_dir, d, "pois.csv"))
    ]
    for city_name in city_subdirs:
        stats = builder.process_city(
            city_dir=os.path.join(args.city_dir, city_name),
            output_dir=os.path.join(args.output_dir, city_name),
        )
        logger.info("Finished city %s: %s", city_name, stats)


if __name__ == "__main__":
    main()
