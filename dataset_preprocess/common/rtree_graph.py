import argparse
import ast
import json
import os
import pickle

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, QhullError
from scipy.spatial.distance import pdist, squareform
from shapely.geometry import MultiPoint
from shapely.wkt import dumps as wkt_dumps
from sklearn.neighbors import BallTree


def partition_graph_nodes(coords, group_size=32, min_capacity=None, max_capacity=None):
    coords_arr = np.asarray(coords, dtype=np.float64)
    if coords_arr.ndim != 2 or coords_arr.shape[1] != 2:
        raise ValueError("coords must have shape (N, 2) in [lon, lat] order")

    num_nodes = coords_arr.shape[0]
    if num_nodes == 0:
        return []

    max_cap = max(1, int(max_capacity if max_capacity is not None else group_size))
    min_cap = max(
        1, int(min_capacity if min_capacity is not None else max(1, max_cap // 2))
    )
    if min_cap > max_cap:
        min_cap = max_cap

    if num_nodes <= max_cap:
        return [list(range(num_nodes))]

    coords_rad = np.deg2rad(np.column_stack([coords_arr[:, 1], coords_arr[:, 0]]))
    ungrouped = set(range(num_nodes))
    active_indices = np.arange(num_nodes, dtype=np.int64)
    tree = BallTree(coords_rad[active_indices], metric="haversine")
    groups = []
    seed_cursor = 0

    while ungrouped:
        while seed_cursor not in ungrouped:
            seed_cursor += 1
        seed_idx = seed_cursor

        target_size = min(max_cap, len(ungrouped))
        k_query = min(len(active_indices), max(target_size, max_cap))
        candidate = []

        while True:
            _, nbrs = tree.query(coords_rad[seed_idx : seed_idx + 1], k=k_query)
            candidate = [
                int(active_indices[pos])
                for pos in nbrs[0]
                if int(active_indices[pos]) in ungrouped
            ]
            if seed_idx not in candidate:
                candidate.insert(0, seed_idx)
            if len(candidate) >= target_size or k_query >= len(active_indices):
                break
            k_query = min(len(active_indices), k_query * 2)

        group = candidate[:target_size]
        groups.append(group)
        for idx in group:
            ungrouped.remove(idx)

        if 0 < len(ungrouped) <= len(active_indices) // 2:
            active_indices = np.array(sorted(ungrouped), dtype=np.int64)
            tree = BallTree(coords_rad[active_indices], metric="haversine")

    while len(groups) > 1:
        small_index = None
        for idx, group in enumerate(groups):
            if len(group) < min_cap:
                small_index = idx
                break
        if small_index is None:
            break

        small_group = groups.pop(small_index)
        small_center = np.mean(coords_rad[small_group], axis=0)
        other_centers = np.array(
            [np.mean(coords_rad[g], axis=0) for g in groups], dtype=np.float64
        )
        nearest_idx = int(np.argmin(np.linalg.norm(other_centers - small_center, axis=1)))
        groups[nearest_idx].extend(small_group)

    assigned = sorted(idx for group in groups for idx in group)
    if assigned != list(range(num_nodes)):
        raise RuntimeError("Partition failed to cover all nodes uniquely")

    return groups


def _union_find_connect(num_nodes, candidate_edges, adj):
    parent = list(range(num_nodes))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry
            return True
        return False

    for u in range(num_nodes):
        for v in range(u + 1, num_nodes):
            if adj[u, v] > 0:
                union(u, v)

    components = len({find(i) for i in range(num_nodes)})
    for _, u, v in sorted(candidate_edges):
        if components == 1:
            break
        if union(u, v):
            adj[u, v] = 1
            adj[v, u] = 1
            components -= 1

    return components, find


def build_outer_graph(group_centers, quantile=0.35):
    points = np.asarray(group_centers, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("group_centers must have shape (M, 2)")

    n = points.shape[0]
    adj = np.zeros((n, n), dtype=np.int32)
    if n <= 1:
        return adj
    if n == 2:
        adj[0, 1] = 1
        adj[1, 0] = 1
        return adj

    pairwise = pdist(points)
    max_distance = float(np.quantile(pairwise, quantile)) if pairwise.size > 0 else 0.0

    delaunay_edges = set()
    try:
        tri = Delaunay(points)
        for simplex in tri.simplices:
            for i in range(3):
                for j in range(i + 1, 3):
                    u, v = int(simplex[i]), int(simplex[j])
                    if u > v:
                        u, v = v, u
                    delaunay_edges.add((u, v))
    except QhullError:
        for u in range(n):
            for v in range(u + 1, n):
                delaunay_edges.add((u, v))

    remain_edges = []
    for u, v in delaunay_edges:
        dist = float(np.linalg.norm(points[u] - points[v]))
        if dist <= max_distance:
            adj[u, v] = 1
            adj[v, u] = 1
        else:
            remain_edges.append((dist, u, v))

    components, find = _union_find_connect(n, remain_edges, adj)
    if components > 1:
        dist_mat = squareform(pairwise)
        fallback_edges = []
        for u in range(n):
            for v in range(u + 1, n):
                if find(u) != find(v):
                    fallback_edges.append((float(dist_mat[u, v]), u, v))
        _union_find_connect(n, fallback_edges, adj)

    return adj


def build_inner_graph(num_nodes, groups):
    adj = np.zeros((num_nodes, num_nodes), dtype=np.int32)
    for group in groups:
        group_len = len(group)
        for i in range(group_len):
            u = group[i]
            for j in range(i + 1, group_len):
                v = group[j]
                adj[u, v] = 1
                adj[v, u] = 1
    return adj


def _flatten_coord_pairs(obj):
    if isinstance(obj, (list, tuple)):
        if (
            len(obj) >= 2
            and isinstance(obj[0], (int, float))
            and isinstance(obj[1], (int, float))
        ):
            return [(float(obj[0]), float(obj[1]))]
        pairs = []
        for item in obj:
            pairs.extend(_flatten_coord_pairs(item))
        return pairs
    return []


def _extract_centroid(raw_coord, geom_type):
    parsed = ast.literal_eval(raw_coord) if isinstance(raw_coord, str) else raw_coord
    pairs = _flatten_coord_pairs(parsed)
    if not pairs:
        raise ValueError(f"Could not parse coordinates for geom_type={geom_type}")
    if geom_type == "point":
        return pairs[0]
    arr = np.asarray(pairs, dtype=np.float64)
    if geom_type == "polygon":
        min_lon, min_lat = arr.min(axis=0)
        max_lon, max_lat = arr.max(axis=0)
        return (0.5 * (min_lon + max_lon), 0.5 * (min_lat + max_lat))
    return (float(arr[:, 0].mean()), float(arr[:, 1].mean()))


def _load_coordinates(geo_path, geom_type):
    if geom_type not in ("point", "polygon", "line", "polyline"):
        raise ValueError(f"Unsupported geom_type: {geom_type}")

    coordinates = []
    if geo_path.endswith(".jsonl"):
        with open(geo_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                record = next(iter(json.loads(stripped).values()))
                center = record["center_coordinate"]
                coordinates.append((float(center["lon"]), float(center["lat"])))
        return coordinates

    geo_df = pd.read_csv(geo_path)
    if "coordinates" in geo_df.columns:
        for raw in geo_df["coordinates"]:
            coordinates.append(_extract_centroid(raw, geom_type))
    elif "longitude" in geo_df.columns and "latitude" in geo_df.columns:
        coordinates = list(
            zip(
                geo_df["longitude"].astype(float).tolist(),
                geo_df["latitude"].astype(float).tolist(),
            )
        )
    elif "lon" in geo_df.columns and "lat" in geo_df.columns:
        coordinates = list(
            zip(
                geo_df["lon"].astype(float).tolist(),
                geo_df["lat"].astype(float).tolist(),
            )
        )
    else:
        raise ValueError(f"No coordinate columns found in {geo_path}")
    return coordinates


def run_rtree_partition(
    geo_path,
    output_dir,
    geom_type="point",
    group_size=32,
    quantile=0.35,
    min_capacity=None,
    max_capacity=None,
):
    if geom_type not in ("point", "polygon", "line", "polyline"):
        raise ValueError(f"Unsupported geom_type: {geom_type}")

    os.makedirs(output_dir, exist_ok=True)
    coordinates = _load_coordinates(geo_path, geom_type)

    groups = partition_graph_nodes(
        coordinates,
        group_size=group_size,
        min_capacity=min_capacity,
        max_capacity=max_capacity,
    )

    multipoints = [MultiPoint([coordinates[idx] for idx in group]) for group in groups]
    group_centers = np.array(
        [[mp.centroid.x, mp.centroid.y] for mp in multipoints], dtype=np.float64
    )
    num_nodes = len(coordinates)
    inner_graph = build_inner_graph(num_nodes, groups)
    outer_graph = build_outer_graph(group_centers, quantile=quantile)

    node2partition = {}
    partition2node = {}
    for idx, group in enumerate(groups):
        partition_id = idx + num_nodes
        partition2node[partition_id] = list(group)
        for node in group:
            node2partition[node] = partition_id

    np.save(os.path.join(output_dir, "inner_graph.npy"), inner_graph)
    np.save(os.path.join(output_dir, "outer_graph.npy"), outer_graph)
    np.save(
        os.path.join(output_dir, "groups.npy"),
        np.array(groups, dtype=object),
    )
    with open(os.path.join(output_dir, "node2partition.pkl"), "wb") as f:
        pickle.dump(node2partition, f)
    with open(os.path.join(output_dir, "partition2node.pkl"), "wb") as f:
        pickle.dump(partition2node, f)
    with open(os.path.join(output_dir, "multipoints.wkt"), "w", encoding="utf-8") as f:
        for mp in multipoints:
            f.write(wkt_dumps(mp) + "\n")

    if geom_type == "point":
        outer_nx = nx.from_numpy_array(outer_graph)
        shortest_by_source = dict(nx.all_pairs_shortest_path(outer_nx))
        all_shortest_paths = {}
        nodes = list(outer_nx.nodes)
        for u in nodes:
            source_paths = shortest_by_source.get(u, {})
            for v in nodes:
                if u != v:
                    all_shortest_paths[(u, v)] = source_paths.get(v)
        with open(os.path.join(output_dir, "all_shortest_paths.pkl"), "wb") as f:
            pickle.dump(all_shortest_paths, f)

    if geo_path.endswith(".geo"):
        geo_jsonl = os.path.join(output_dir, "geo_partition.jsonl")
        with open(geo_jsonl, "w", encoding="utf-8") as f:
            for idx, mp in enumerate(multipoints):
                json.dump({idx: list(mp.bounds)}, f)
                f.write("\n")

    return {
        "groups": groups,
        "group_centers": group_centers,
        "inner_graph": inner_graph,
        "outer_graph": outer_graph,
        "node2partition": node2partition,
        "partition2node": partition2node,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--geo-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--geom-type",
        type=str,
        default="point",
        choices=["point", "polygon", "line", "polyline"],
    )
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--min-capacity", type=int, default=None)
    parser.add_argument("--max-capacity", type=int, default=None)
    parser.add_argument("--quantile", type=float, default=0.35)
    args = parser.parse_args()

    run_rtree_partition(
        geo_path=args.geo_path,
        output_dir=args.output_dir,
        geom_type=args.geom_type,
        group_size=args.group_size,
        quantile=args.quantile,
        min_capacity=args.min_capacity,
        max_capacity=args.max_capacity,
    )


if __name__ == "__main__":
    main()
