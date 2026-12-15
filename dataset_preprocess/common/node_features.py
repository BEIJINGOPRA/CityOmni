import argparse
import ast
import math
import os

import numpy as np
import pandas as pd
import torch

from ..fourier.point import PointEncoder
from ..fourier.polygon import PolygonEncoder
from ..fourier.polyline import PolylineEncoder


def _resolve_num_freqs(out_dim, num_freqs):
    if num_freqs is not None:
        nf = max(1, int(num_freqs))
    elif out_dim is None:
        nf = 4
    else:
        min_grid = int(math.ceil(math.sqrt(max(1, int(out_dim)) / 2.0)))
        nf = max(1, min_grid // 2)
        while 2 * ((2 * nf + 1) ** 2) < int(out_dim):
            nf += 1
    if out_dim is not None:
        while 2 * ((2 * nf + 1) ** 2) < int(out_dim):
            nf += 1
    return nf


def _slice_fourier_output(raw_features, num_freq_pairs, out_dim):
    if out_dim is None:
        return raw_features.astype(np.float32)
    half_re = (out_dim + 1) // 2
    half_im = out_dim // 2
    re_part = raw_features[:, :half_re]
    im_part = raw_features[:, num_freq_pairs : num_freq_pairs + half_im]
    return np.concatenate([re_part, im_part], axis=-1).astype(np.float32)


def normalize_coordinates(coords):
    arr = np.asarray(coords, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    mins = arr.min(axis=0)
    maxs = arr.max(axis=0)
    spans = np.where(maxs - mins > 1e-12, maxs - mins, 1.0)
    normed = (arr - mins) / spans
    return normed.astype(np.float32)


def _extract_coord_pairs(geom):
    if isinstance(geom, np.ndarray):
        geom = geom.tolist()
    if isinstance(geom, (list, tuple)) and len(geom) > 0:
        first = geom[0]
        if isinstance(first, (int, float, np.number)) and len(geom) >= 2:
            return [(float(geom[0]), float(geom[1]))]
        pairs = []
        for item in geom:
            pairs.extend(_extract_coord_pairs(item))
        return pairs
    return []


def normalize_geometry_coords(geometries, unwrap_rings=False):
    all_pairs = []
    for geom in geometries:
        all_pairs.extend(_extract_coord_pairs(geom))
    if not all_pairs:
        return []
    arr = np.asarray(all_pairs, dtype=np.float64)
    mins = arr.min(axis=0)
    maxs = arr.max(axis=0)
    spans = np.where(maxs - mins > 1e-12, maxs - mins, 1.0)

    def _norm_ring(ring):
        ring_arr = np.asarray(ring, dtype=np.float64)
        if ring_arr.size == 0:
            return []
        if ring_arr.ndim == 1:
            ring_arr = ring_arr.reshape(1, -1)
        normed = np.clip((ring_arr[:, :2] - mins) / spans, 0.0, 1.0)
        return normed.astype(np.float32).tolist()

    normalized = []
    for geom in geometries:
        target = geom
        if (
            unwrap_rings
            and isinstance(target, (list, tuple))
            and len(target) > 0
            and isinstance(target[0], (list, tuple))
            and len(target[0]) > 0
            and isinstance(target[0][0], (list, tuple))
        ):
            target = target[0]
        normalized.append(_norm_ring(target))
    return normalized


def encode_point_coords(points, out_dim=16, min_freq=1.0, max_freq=4.0, num_freqs=None):
    pts_arr = np.asarray(points, dtype=np.float32)
    if pts_arr.size == 0:
        pts_arr = pts_arr.reshape(0, 2)
    elif pts_arr.ndim == 1:
        pts_arr = pts_arr.reshape(1, -1)
    nf = _resolve_num_freqs(out_dim, num_freqs)
    encoder = PointEncoder(min_freq=min_freq, max_freq=max_freq, num_freqs=nf)
    with torch.no_grad():
        raw = encoder(torch.from_numpy(pts_arr)).cpu().numpy()
    return _slice_fourier_output(raw, encoder.num_features, out_dim)


def encode_polygon_coords(
    polygons, out_dim=16, min_freq=1.0, max_freq=4.0, num_freqs=None
):
    nf = _resolve_num_freqs(out_dim, num_freqs)
    encoder = PolygonEncoder(min_freq=min_freq, max_freq=max_freq, num_freqs=nf)
    with torch.no_grad():
        raw = encoder(list(polygons)).cpu().numpy()
    return _slice_fourier_output(raw, encoder.num_features, out_dim)


def encode_polyline_coords(
    polylines, out_dim=16, min_freq=1.0, max_freq=4.0, num_freqs=None
):
    nf = _resolve_num_freqs(out_dim, num_freqs)
    encoder = PolylineEncoder(min_freq=min_freq, max_freq=max_freq, num_freqs=nf)
    with torch.no_grad():
        raw = encoder(list(polylines)).cpu().numpy()
    return _slice_fourier_output(raw, encoder.num_features, out_dim)


def aggregate_graph_features(inner_feats, partition2node, include_inner=True):
    inner_arr = np.asarray(inner_feats, dtype=np.float32)
    if inner_arr.ndim == 1:
        inner_arr = inner_arr[:, None]
    num_inner, feat_dim = inner_arr.shape

    if isinstance(partition2node, dict):
        sorted_keys = sorted(partition2node.keys())
        groups = [partition2node[k] for k in sorted_keys]
    else:
        sorted_keys = None
        groups = list(partition2node)

    outer_feats = np.zeros((len(groups), feat_dim), dtype=np.float32)
    for idx, node_indices in enumerate(groups):
        if len(node_indices) > 0:
            outer_feats[idx] = np.mean(inner_arr[list(node_indices)], axis=0)

    if not include_inner:
        return outer_feats

    if sorted_keys and min(sorted_keys) >= num_inner:
        total_nodes = max(sorted_keys) + 1
        full_feats = np.zeros((total_nodes, feat_dim), dtype=np.float32)
        full_feats[:num_inner] = inner_arr
        for key, row in zip(sorted_keys, outer_feats):
            full_feats[key] = row
        return full_feats

    return np.concatenate([inner_arr, outer_feats], axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--has-type",
        type=str,
        required=True,
        choices=["inner_graph", "outer_graph"],
    )
    parser.add_argument("--data-file", type=str, default=None)
    parser.add_argument(
        "--data-type",
        type=str,
        required=True,
        choices=["grid", "point", "polygon", "polyline"],
    )
    parser.add_argument("--groups-file", type=str, required=True)
    parser.add_argument("--tf-idf-dir", type=str, required=True)
    parser.add_argument("--out-dim", type=int, default=16)
    args = parser.parse_args()

    exist_dir = os.path.join(args.tf_idf_dir, args.has_type)
    exist_poi = np.load(os.path.join(exist_dir, "poi.npy"))
    exist_road = np.load(os.path.join(exist_dir, "road.npy"))
    exist_region = np.load(os.path.join(exist_dir, "region.npy"))
    groups = list(np.load(args.groups_file, allow_pickle=True))

    if args.has_type == "inner_graph":
        exist_coord = np.load(os.path.join(exist_dir, "coordinate.npy"))
        gen_poi = aggregate_graph_features(exist_poi, groups, include_inner=False)
        gen_road = aggregate_graph_features(exist_road, groups, include_inner=False)
        gen_region = aggregate_graph_features(exist_region, groups, include_inner=False)
        gen_coord = aggregate_graph_features(exist_coord, groups, include_inner=False)
        output_dir = os.path.join(args.tf_idf_dir, "outer_graph")
    else:
        if not args.data_file:
            raise ValueError("--data-file is required when --has-type=outer_graph")
        geo_df = pd.read_csv(args.data_file, usecols=["coordinates"])
        parsed_coords = [ast.literal_eval(c) for c in geo_df["coordinates"]]

        node_to_group = {}
        for group_idx, members in enumerate(groups):
            for node_idx in members:
                node_to_group[int(node_idx)] = group_idx

        group_indices = [node_to_group[i] for i in range(len(parsed_coords))]
        gen_poi = exist_poi[group_indices]
        gen_road = exist_road[group_indices]
        gen_region = exist_region[group_indices]

        if args.data_type == "point":
            norm_pts = normalize_coordinates(parsed_coords)
            gen_coord = encode_point_coords(norm_pts, out_dim=args.out_dim)
        elif args.data_type == "polygon":
            norm_polys = normalize_geometry_coords(parsed_coords, unwrap_rings=True)
            gen_coord = encode_polygon_coords(norm_polys, out_dim=args.out_dim)
        elif args.data_type == "polyline":
            norm_lines = normalize_geometry_coords(parsed_coords, unwrap_rings=False)
            gen_coord = encode_polyline_coords(norm_lines, out_dim=args.out_dim)
        else:
            norm_pts = normalize_coordinates(parsed_coords)
            gen_coord = encode_point_coords(norm_pts, out_dim=args.out_dim)

        output_dir = os.path.join(args.tf_idf_dir, "inner_graph")

    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "poi.npy"), gen_poi)
    np.save(os.path.join(output_dir, "road.npy"), gen_road)
    np.save(os.path.join(output_dir, "region.npy"), gen_region)
    np.save(os.path.join(output_dir, "coordinate.npy"), gen_coord)


if __name__ == "__main__":
    main()
