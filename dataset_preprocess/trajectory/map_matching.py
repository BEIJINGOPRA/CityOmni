import argparse
import ast
import csv
import json
import logging
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2.0) ** 2
    a = min(1.0, max(0.0, a))
    return 2.0 * 6371.0 * math.asin(math.sqrt(a))


def load_network(geo_path: str, rel_path: str) -> nx.Graph:
    graph = nx.Graph()
    geo_df = pd.read_csv(geo_path)
    node_centers: Dict[int, Tuple[float, float]] = {}
    for _, row in geo_df.iterrows():
        geo_id = int(row["geo_id"])
        coordinates = ast.literal_eval(row["coordinates"])
        line = LineString(coordinates)
        graph.add_node(geo_id, geometry=line)
        center = line.interpolate(0.5, normalized=True).coords[0]
        node_centers[geo_id] = (center[1], center[0])

    rel_df = pd.read_csv(rel_path)
    for _, row in rel_df.iterrows():
        origin_id = int(row["origin_id"])
        destination_id = int(row["destination_id"])
        if origin_id in graph and destination_id in graph:
            edge_length = (
                haversine_km(
                    node_centers[origin_id][0],
                    node_centers[origin_id][1],
                    node_centers[destination_id][0],
                    node_centers[destination_id][1],
                )
                * 1000.0
            )
            graph.add_edge(origin_id, destination_id, length=edge_length)
    return graph


def load_trajectories(tracks_path: str) -> List[Dict]:
    trajectories: List[Dict] = []
    if os.path.isfile(tracks_path):
        with open(tracks_path, "r", encoding="utf-8") as f:
            traj_data = json.load(f)
            trajectories.extend(traj_data.get("features", []))
        return trajectories

    if os.path.isdir(tracks_path):
        for filename in sorted(os.listdir(tracks_path)):
            if filename.endswith(".geojson"):
                with open(os.path.join(tracks_path, filename), "r", encoding="utf-8") as f:
                    traj_data = json.load(f)
                    trajectories.extend(traj_data.get("features", []))
        return trajectories

    raise FileNotFoundError(f"Tracks path not found: {tracks_path}")


def is_valid_linestring(linestring: LineString) -> bool:
    if not isinstance(linestring, LineString):
        return False
    return len(linestring.coords) >= 2


def build_edge_spatial_index(
    graph: nx.Graph,
) -> Tuple[STRtree, List[int], Dict[int, LineString], Dict[int, int]]:
    lines: List[LineString] = []
    idx_to_node_id: List[int] = []
    node_to_line: Dict[int, LineString] = {}
    geom_id_to_node: Dict[int, int] = {}

    for node in sorted(graph.nodes()):
        geom = graph.nodes[node].get("geometry")
        if geom is not None and is_valid_linestring(geom):
            lines.append(geom)
            idx_to_node_id.append(node)
            node_to_line[node] = geom
            geom_id_to_node[id(geom)] = node

    if not lines:
        raise ValueError("Road network contains no valid LineString geometries")
    tree = STRtree(lines)
    return tree, idx_to_node_id, node_to_line, geom_id_to_node


def snap_point_to_edge(
    graph: nx.Graph,
    point: Sequence,
    tree: Optional[STRtree] = None,
    idx_to_node_id: Optional[List[int]] = None,
    node_to_line: Optional[Dict[int, LineString]] = None,
    geom_id_to_node: Optional[Dict[int, int]] = None,
) -> Tuple[int, Tuple[float, float], str]:
    if len(point) == 2:
        timestamp = ""
        xy = point
    else:
        timestamp = str(point[-1]) if point[-1] is not None else ""
        xy = point[:-1]

    point_geom = Point(xy[0], xy[1])
    if not point_geom.is_valid:
        raise ValueError(f"Invalid point geometry: {point_geom}")

    if tree is None or idx_to_node_id is None or node_to_line is None or geom_id_to_node is None:
        tree, idx_to_node_id, node_to_line, geom_id_to_node = build_edge_spatial_index(graph)

    nearest_result = tree.nearest(point_geom)
    if isinstance(nearest_result, (int, np.integer)):
        node_id = idx_to_node_id[int(nearest_result)]
    elif id(nearest_result) in geom_id_to_node:
        node_id = geom_id_to_node[id(nearest_result)]
    else:
        raise RuntimeError(f"Unable to map nearest geometry result {nearest_result!r} to road node")

    nearest_edge = node_to_line[node_id]
    nearest_center = nearest_edge.interpolate(0.5, normalized=True).coords[0]
    return int(node_id), (float(nearest_center[0]), float(nearest_center[1])), timestamp


def remove_adjacent_duplicate_edges(
    edge_ids: List[int],
    edge_centers: List[Tuple[float, float]],
    timestamps: List[str],
) -> Tuple[List[int], List[Tuple[float, float]], List[str]]:
    if not edge_ids:
        return [], [], []
    new_edge_ids = [edge_ids[0]]
    new_edge_centers = [edge_centers[0]]
    new_timestamps = [timestamps[0]]
    for i in range(1, len(edge_ids)):
        if edge_ids[i] != edge_ids[i - 1]:
            new_edge_ids.append(edge_ids[i])
            new_edge_centers.append(edge_centers[i])
            new_timestamps.append(timestamps[i])
    return new_edge_ids, new_edge_centers, new_timestamps


def remove_loops(
    ids: List[int],
    coords: List[Tuple[float, float]],
    timestamps: List[str],
) -> Tuple[List[int], List[Tuple[float, float]], List[str]]:
    stack: List[int] = []
    id_pos: Dict[int, int] = {}
    for i, eid in enumerate(ids):
        if eid in id_pos:
            pos = id_pos[eid]
            while len(stack) > pos + 1:
                removed_idx = stack.pop()
                id_pos.pop(ids[removed_idx], None)
        else:
            stack.append(i)
            id_pos[eid] = len(stack) - 1
    return (
        [ids[i] for i in stack],
        [coords[i] for i in stack],
        [timestamps[i] for i in stack],
    )


def fill_gaps_with_shortest_path(
    graph: nx.Graph,
    edge_ids: List[int],
    edge_centers: List[Tuple[float, float]],
    timestamps: List[str],
    max_gap_km: float = 1.5,
) -> Tuple[List[int], List[Tuple[float, float]], List[str]]:
    if not edge_ids:
        return [], [], []
    full_edge_ids = [edge_ids[0]]
    full_coords = [edge_centers[0]]
    full_timestamps = [timestamps[0]]

    for i in range(1, len(edge_ids)):
        prev_e = full_edge_ids[-1]
        curr_e = edge_ids[i]
        if prev_e == curr_e:
            continue
        if not graph.has_edge(prev_e, curr_e):
            try:
                path = nx.shortest_path(graph, source=prev_e, target=curr_e, weight="length")
                for intermediate_edge in path[1:-1]:
                    center = graph.nodes[intermediate_edge]["geometry"].interpolate(
                        0.5, normalized=True
                    ).coords[0]
                    full_coords.append((float(center[0]), float(center[1])))
                    full_edge_ids.append(int(intermediate_edge))
                    full_timestamps.append("")
            except nx.NetworkXNoPath:
                prev_center = full_coords[-1]
                curr_center = edge_centers[i]
                dist_km = haversine_km(
                    prev_center[1], prev_center[0], curr_center[1], curr_center[0]
                )
                if dist_km >= max_gap_km:
                    continue
        full_coords.append(edge_centers[i])
        full_edge_ids.append(curr_e)
        full_timestamps.append(timestamps[i])
    return full_edge_ids, full_coords, full_timestamps


def process_trajectories(
    graph: nx.Graph,
    trajectories: List[Dict],
    max_gap_km: float = 1.5,
) -> List[Dict]:
    processed_trajectories: List[Dict] = []
    tree, idx_to_node_id, node_to_line, geom_id_to_node = build_edge_spatial_index(graph)

    for feature in tqdm(trajectories, desc="Map-matching trajectories"):
        coords = feature.get("geometry", {}).get("coordinates", [])
        if len(coords) < 2:
            continue
        edge_ids: List[int] = []
        edge_centers: List[Tuple[float, float]] = []
        timestamps: List[str] = []

        for coord in coords:
            edge_id, center, timestamp = snap_point_to_edge(
                graph,
                coord,
                tree=tree,
                idx_to_node_id=idx_to_node_id,
                node_to_line=node_to_line,
                geom_id_to_node=geom_id_to_node,
            )
            edge_ids.append(edge_id)
            edge_centers.append(center)
            timestamps.append(timestamp)

        edge_ids, edge_centers, timestamps = remove_adjacent_duplicate_edges(
            edge_ids, edge_centers, timestamps
        )
        edge_ids, edge_centers, timestamps = fill_gaps_with_shortest_path(
            graph, edge_ids, edge_centers, timestamps, max_gap_km=max_gap_km
        )
        edge_ids, edge_centers, timestamps = remove_loops(edge_ids, edge_centers, timestamps)

        if len(edge_ids) < 2:
            continue
        processed_trajectories.append(
            {
                "ids": edge_ids,
                "coords": [[c[0], c[1]] for c in edge_centers],
                "timestamps": timestamps,
            }
        )
    return processed_trajectories


def save_csv(trajectories: List[Dict], output_path: str) -> None:
    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["trajectory_id", "ids", "coords", "timestamps"])
        for traj_idx, traj in enumerate(trajectories):
            writer.writerow(
                [traj_idx, str(traj["ids"]), str(traj["coords"]), str(traj["timestamps"])]
            )


def _find_geo_and_rel(directory: str) -> Tuple[Optional[str], Optional[str]]:
    geo_path = None
    rel_path = None
    for fname in sorted(os.listdir(directory)):
        if fname.endswith(".geo") and geo_path is None:
            geo_path = os.path.join(directory, fname)
        elif fname.endswith(".rel") and rel_path is None:
            rel_path = os.path.join(directory, fname)
    return geo_path, rel_path


def run_map_matching(
    city_dir: str,
    tracks_path: Optional[str] = None,
    output_path: Optional[str] = None,
    max_gap_km: float = 1.5,
) -> List[Dict]:
    geo_path, rel_path = _find_geo_and_rel(city_dir)
    if geo_path is None or rel_path is None:
        raise FileNotFoundError(f"Expected .geo and .rel files inside {city_dir}")

    resolved_tracks = tracks_path if tracks_path is not None else os.path.join(city_dir, "all_tracks.geojson")
    resolved_output = output_path if output_path is not None else os.path.join(city_dir, "trajectory.csv")

    road_network = load_network(geo_path, rel_path)
    trajectories = load_trajectories(resolved_tracks)
    logger.info("Loaded %d raw GPS tracks from %s", len(trajectories), resolved_tracks)
    processed = process_trajectories(road_network, trajectories, max_gap_km=max_gap_km)
    save_csv(processed, resolved_output)
    logger.info("Saved %d map-matched trajectories to %s", len(processed), resolved_output)
    return processed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city-dir", type=str, required=True)
    parser.add_argument("--tracks-path", type=str, default=None)
    parser.add_argument("--output-path", type=str, default=None)
    parser.add_argument("--max-gap-km", type=float, default=1.5)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_map_matching(
        city_dir=args.city_dir,
        tracks_path=args.tracks_path,
        output_path=args.output_path,
        max_gap_km=args.max_gap_km,
    )


if __name__ == "__main__":
    main()
