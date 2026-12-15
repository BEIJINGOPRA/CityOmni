import argparse
import json
import os
from collections import Counter
from urllib.parse import urlencode

import numpy as np
import requests
import yaml
from sklearn.feature_extraction.text import TfidfTransformer

from .node_features import encode_point_coords

DEFAULT_OVERPASS_ENDPOINT = "https://overpass-api.de/api/interpreter"
NODE_PRIORITY = [
    "amenity",
    "shop",
    "natural",
    "public_transport",
    "tourism",
    "office",
    "leisure",
]
WAY_PRIORITY = [
    "highway",
    "amenity",
    "building",
    "landuse",
    "railway",
    "waterway",
    "leisure",
]
RELATION_PRIORITY = ["landuse", "site"]


def _parse_bbox(bbox):
    if isinstance(bbox, dict):
        min_lat = float(bbox["min_lat"])
        min_lon = float(bbox["min_lon"])
        max_lat = float(bbox["max_lat"])
        max_lon = float(bbox["max_lon"])
    else:
        min_lat, min_lon, max_lat, max_lon = [float(x) for x in bbox]
    if min_lat > max_lat or min_lon > max_lon:
        raise ValueError("Invalid bbox: min coordinates must not exceed max coordinates")
    return min_lat, min_lon, max_lat, max_lon


def _filter_main_tags(tags, priority_keys):
    for key in priority_keys:
        if key in tags:
            return {key: tags[key]}
    return {}


def fetch_osm_elements(bbox, endpoint=DEFAULT_OVERPASS_ENDPOINT, timeout=180):
    min_lat, min_lon, max_lat, max_lon = _parse_bbox(bbox)
    query = (
        f"[out:json][timeout:{int(timeout)}];\n"
        f"(\n"
        f'    node({min_lat},{min_lon},{max_lat},{max_lon})[~"."~"."];\n'
        f'    way({min_lat},{min_lon},{max_lat},{max_lon})[~"."~"."];\n'
        f'    relation({min_lat},{min_lon},{max_lat},{max_lon})[~"."~"."];\n'
        f");\n"
        f"out tags;\n"
    )
    response = requests.post(endpoint, data=query, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    return payload.get("elements", [])


def process_osm_tags(raw_elements, bbox, out_dim=16, global_bbox=None):
    elements = (
        raw_elements.get("elements", [])
        if isinstance(raw_elements, dict)
        else list(raw_elements)
    )
    min_lat, min_lon, max_lat, max_lon = _parse_bbox(bbox)

    node_counts = {}
    way_counts = {}
    relation_counts = {}

    for element in elements:
        elem_type = element.get("type")
        elem_tags = element.get("tags") or {}
        if not elem_tags:
            continue

        if elem_type == "node":
            selected = _filter_main_tags(elem_tags, NODE_PRIORITY)
            tag_str = urlencode(selected)
            if tag_str:
                node_counts[tag_str] = node_counts.get(tag_str, 0) + 1
        elif elem_type == "way":
            working_tags = elem_tags
            if "building" in working_tags:
                if "amenity" in working_tags:
                    working_tags = {"amenity": working_tags["amenity"]}
                else:
                    continue
            selected = _filter_main_tags(working_tags, WAY_PRIORITY)
            tag_str = urlencode(selected)
            if tag_str:
                way_counts[tag_str] = way_counts.get(tag_str, 0) + 1
        elif elem_type == "relation":
            selected = _filter_main_tags(elem_tags, RELATION_PRIORITY)
            tag_str = urlencode(selected)
            if tag_str:
                relation_counts[tag_str] = relation_counts.get(tag_str, 0) + 1

    center_lon = 0.5 * (min_lon + max_lon)
    center_lat = 0.5 * (min_lat + max_lat)

    if global_bbox is not None:
        g_min_lat, g_min_lon, g_max_lat, g_max_lon = _parse_bbox(global_bbox)
    else:
        g_min_lat, g_min_lon, g_max_lat, g_max_lon = min_lat, min_lon, max_lat, max_lon

    lon_span = g_max_lon - g_min_lon
    lat_span = g_max_lat - g_min_lat
    norm_lon = (center_lon - g_min_lon) / lon_span if lon_span > 1e-12 else 0.5
    norm_lat = (center_lat - g_min_lat) / lat_span if lat_span > 1e-12 else 0.5

    if not (
        norm_lon >= 0.0
        and norm_lat >= 0.0
        and norm_lon <= 1.0
        and norm_lat <= 1.0
    ):
        raise ValueError(
            f"Normalized coordinates out of [0, 1] bounds: ({norm_lon}, {norm_lat})"
        )

    coord_feature = encode_point_coords([[norm_lon, norm_lat]], out_dim=out_dim)[0]

    return {
        "node": node_counts,
        "way": way_counts,
        "relation": relation_counts,
        "center_coordinate": {"lon": center_lon, "lat": center_lat},
        "min_max_lat_lon": {
            "min_lon": min_lon,
            "min_lat": min_lat,
            "max_lon": max_lon,
            "max_lat": max_lat,
        },
        "coord_feature": coord_feature,
    }


def _filter_tag_dict(tag_counts, filter_rules):
    if not filter_rules:
        return dict(tag_counts)
    filtered = {}
    for key, count in tag_counts.items():
        if "=" not in key:
            continue
        tag_type, tag_name = key.split("=", 1)
        if "%" in tag_name:
            tag_name = tag_name.split("%", 1)[0]
            key = key.split("%", 1)[0]
        excluded = filter_rules.get(tag_type, [])
        if tag_name not in excluded:
            filtered[key] = filtered.get(key, 0) + count
    return filtered


def _merge_tag_dict(tag_counts, merge_rules):
    merged = {group_name: 0 for group_name in merge_rules.keys()}
    for tag_key, count in tag_counts.items():
        for group_name, allowed_tags in merge_rules.items():
            if tag_key in allowed_tags:
                merged[group_name] += count
    return [merged[group_name] for group_name in merge_rules.keys()]


def aggregate_tag_counts(jsonl_paths, output_dir):
    if isinstance(jsonl_paths, (str, os.PathLike)):
        paths = [str(jsonl_paths)]
    else:
        paths = [str(p) for p in jsonl_paths]

    os.makedirs(output_dir, exist_ok=True)
    node_totals = Counter()
    way_totals = Counter()
    relation_totals = Counter()

    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                record = next(iter(json.loads(stripped).values()))
                node_totals.update(record.get("node", {}))
                way_totals.update(record.get("way", {}))
                relation_totals.update(record.get("relation", {}))

    outputs = [
        ("poi.jsonl", node_totals),
        ("road.jsonl", way_totals),
        ("region.jsonl", relation_totals),
    ]
    for filename, counter in outputs:
        out_file = os.path.join(output_dir, filename)
        with open(out_file, "w", encoding="utf-8") as f:
            for tag, count in sorted(counter.items()):
                json.dump([tag, count], f)
                f.write("\n")

    return {
        "node": dict(node_totals),
        "way": dict(way_totals),
        "relation": dict(relation_totals),
    }


def build_osm_tfidf_features(
    jsonl_path,
    output_dir,
    poi_filter=None,
    road_filter=None,
    region_filter=None,
    poi_merge=None,
    road_merge=None,
    region_merge=None,
    out_dim=16,
):
    os.makedirs(output_dir, exist_ok=True)
    records = []
    min_lon, min_lat, max_lon, max_lat = 180.0, 90.0, -180.0, -90.0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            record = next(iter(json.loads(stripped).values()))
            bounds = record["min_max_lat_lon"]
            min_lon = min(min_lon, float(bounds["min_lon"]))
            min_lat = min(min_lat, float(bounds["min_lat"]))
            max_lon = max(max_lon, float(bounds["max_lon"]))
            max_lat = max(max_lat, float(bounds["max_lat"]))
            records.append(record)

    lon_span = max_lon - min_lon
    lat_span = max_lat - min_lat
    norm_coords = []
    poi_rows = []
    road_rows = []
    region_rows = []

    for record in records:
        center = record["center_coordinate"]
        center_lon = (float(center["lon"]) - min_lon) / lon_span if lon_span > 1e-12 else 0.5
        center_lat = (float(center["lat"]) - min_lat) / lat_span if lat_span > 1e-12 else 0.5
        if not (
            center_lon >= 0.0
            and center_lat >= 0.0
            and center_lon <= 1.0
            and center_lat <= 1.0
        ):
            raise ValueError(
                f"Normalized coordinate out of [0, 1]: ({center_lon}, {center_lat})"
            )
        norm_coords.append([center_lon, center_lat])

        poi_filtered = _filter_tag_dict(record.get("node", {}), poi_filter)
        road_filtered = _filter_tag_dict(record.get("way", {}), road_filter)
        region_filtered = _filter_tag_dict(record.get("relation", {}), region_filter)
        poi_rows.append(poi_filtered)
        road_rows.append(road_filtered)
        region_rows.append(region_filtered)

    def _vectorize(rows, merge_rules):
        if merge_rules is not None:
            mat = np.asarray([_merge_tag_dict(r, merge_rules) for r in rows], dtype=np.float32)
        else:
            vocab = sorted({k for r in rows for k in r.keys()})
            vocab_idx = {k: i for i, k in enumerate(vocab)}
            mat = np.zeros((len(rows), max(1, len(vocab))), dtype=np.float32)
            for r_idx, row in enumerate(rows):
                for k, v in row.items():
                    mat[r_idx, vocab_idx[k]] = float(v)
        if mat.shape[0] == 0:
            return mat
        return TfidfTransformer().fit_transform(mat).toarray().astype(np.float32)

    poi_tfidf = _vectorize(poi_rows, poi_merge)
    road_tfidf = _vectorize(road_rows, road_merge)
    region_tfidf = _vectorize(region_rows, region_merge)
    coord_features = encode_point_coords(norm_coords, out_dim=out_dim)

    np.save(os.path.join(output_dir, "poi.npy"), poi_tfidf)
    np.save(os.path.join(output_dir, "road.npy"), road_tfidf)
    np.save(os.path.join(output_dir, "region.npy"), region_tfidf)
    np.save(os.path.join(output_dir, "coordinate.npy"), coord_features)

    return {
        "poi": poi_tfidf,
        "road": road_tfidf,
        "region": region_tfidf,
        "coordinate": coord_features,
    }


def bbox_partition(bbox, row_len, col_len):
    min_lat, min_lon, max_lat, max_lon = _parse_bbox(bbox)
    lat_step = (max_lat - min_lat) / row_len
    lon_step = (max_lon - min_lon) / col_len
    boxes = []
    for row_idx in range(row_len):
        for col_idx in range(col_len):
            boxes.append(
                {
                    "min_lat": min_lat + row_idx * lat_step,
                    "max_lat": min_lat + (row_idx + 1) * lat_step,
                    "min_lon": min_lon + col_idx * lon_step,
                    "max_lon": min_lon + (col_idx + 1) * lon_step,
                }
            )
    return boxes


def _load_yaml_optional(path):
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["fetch", "aggregate", "tfidf"],
    )
    parser.add_argument("--data-path", type=str, nargs="+", default=None)
    parser.add_argument("--output-path", type=str, required=True)
    parser.add_argument("--bbox", type=float, nargs=4, default=None)
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument("--cols", type=int, default=1)
    parser.add_argument("--endpoint", type=str, default=DEFAULT_OVERPASS_ENDPOINT)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--out-dim", type=int, default=16)
    parser.add_argument("--poi-filter", type=str, default=None)
    parser.add_argument("--road-filter", type=str, default=None)
    parser.add_argument("--region-filter", type=str, default=None)
    parser.add_argument("--poi-merge", type=str, default=None)
    parser.add_argument("--road-merge", type=str, default=None)
    parser.add_argument("--region-merge", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "fetch":
        if args.bbox is None:
            raise ValueError("--bbox min_lat min_lon max_lat max_lon is required for fetch")
        os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
        boxes = bbox_partition(args.bbox, args.rows, args.cols)
        with open(args.output_path, "w", encoding="utf-8") as f:
            for idx, box in enumerate(boxes):
                elements = fetch_osm_elements(box, endpoint=args.endpoint, timeout=args.timeout)
                processed = process_osm_tags(
                    elements, box, out_dim=args.out_dim, global_bbox=args.bbox
                )
                serializable = {
                    "node": processed["node"],
                    "way": processed["way"],
                    "relation": processed["relation"],
                    "center_coordinate": processed["center_coordinate"],
                    "min_max_lat_lon": processed["min_max_lat_lon"],
                }
                json.dump({idx: serializable}, f)
                f.write("\n")
    elif args.mode == "aggregate":
        if not args.data_path:
            raise ValueError("--data-path is required for aggregate mode")
        aggregate_tag_counts(args.data_path, args.output_path)
    elif args.mode == "tfidf":
        if not args.data_path:
            raise ValueError("--data-path is required for tfidf mode")
        build_osm_tfidf_features(
            jsonl_path=args.data_path[0],
            output_dir=args.output_path,
            poi_filter=_load_yaml_optional(args.poi_filter),
            road_filter=_load_yaml_optional(args.road_filter),
            region_filter=_load_yaml_optional(args.region_filter),
            poi_merge=_load_yaml_optional(args.poi_merge),
            road_merge=_load_yaml_optional(args.road_merge),
            region_merge=_load_yaml_optional(args.region_merge),
            out_dim=args.out_dim,
        )


if __name__ == "__main__":
    main()
