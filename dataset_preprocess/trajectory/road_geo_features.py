import argparse
import ast
import logging
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import requests
from shapely.geometry import LineString
from sklearn.feature_extraction.text import TfidfTransformer
from tqdm import tqdm

DEFAULT_OVERPASS_ENDPOINT = "https://overpass-api.de/api/interpreter"
DEFAULT_USER_AGENT = "CityOmniRoadFeatureExtractor/1.0"

HIGHWAY_TYPE_ORDER: Dict[str, int] = {
    "motorway": 0,
    "motorway_link": 1,
    "trunk": 2,
    "trunk_link": 3,
    "primary": 4,
    "primary_link": 5,
    "secondary": 6,
    "secondary_link": 7,
    "tertiary": 8,
    "tertiary_link": 9,
    "unclassified": 10,
    "residential": 11,
    "living_street": 12,
    "service": 13,
    "pedestrian": 14,
    "track": 15,
    "bus_guideway": 16,
    "escape": 17,
    "raceway": 18,
    "road": 19,
    "footway": 20,
    "cycleway": 21,
    "bridleway": 22,
    "path": 23,
    "steps": 24,
    "corridor": 25,
    "platform": 26,
    "construction": 27,
    "proposed": 28,
    "services": 29,
    "crossing": 30,
    "rest_area": 31,
    "emergency_access_point": 32,
}

logger = logging.getLogger(__name__)


def _empty_highway_record() -> Dict:
    return {
        "type": "",
        "lanes": 0,
        "maxspeed": -1,
        "type_vec": [0] * len(HIGHWAY_TYPE_ORDER),
    }


def load_network(geo_path: str, rel_path: str) -> nx.Graph:
    graph = nx.Graph()
    geo_df = pd.read_csv(geo_path)
    for _, row in geo_df.iterrows():
        geo_id = int(row["geo_id"])
        coordinates = ast.literal_eval(row["coordinates"])
        graph.add_node(geo_id, geometry=LineString(coordinates))

    rel_df = pd.read_csv(rel_path)
    for _, row in rel_df.iterrows():
        origin_id = int(row["origin_id"])
        destination_id = int(row["destination_id"])
        if origin_id in graph and destination_id in graph:
            graph.add_edge(origin_id, destination_id)
    return graph


def overpass_query(
    query: str,
    endpoint: str = DEFAULT_OVERPASS_ENDPOINT,
    user_agent: str = DEFAULT_USER_AGENT,
    max_retry: int = 3,
    timeout: int = 60,
) -> Dict:
    sleep_time = 0.2
    headers = {"User-Agent": user_agent}
    for retry in range(max_retry):
        try:
            response = requests.get(endpoint, params={"data": query}, headers=headers, timeout=timeout)
            if response.status_code == 200:
                return response.json()
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(sleep_time + random.uniform(0.0, 0.1))
                sleep_time *= 2.0
            else:
                logger.warning("Unexpected Overpass status code: %d", response.status_code)
                break
        except requests.RequestException as exc:
            logger.warning("Overpass request error (%s), retry %d/%d", exc, retry + 1, max_retry)
            time.sleep(sleep_time + random.uniform(0.0, 0.1))
            sleep_time *= 2.0
    return {}


def get_osm_highway_type(
    linestring: LineString,
    endpoint: str = DEFAULT_OVERPASS_ENDPOINT,
    user_agent: str = DEFAULT_USER_AGENT,
    max_retry: int = 3,
) -> Dict:
    mid_point = linestring.interpolate(0.5, normalized=True)
    lat, lon = mid_point.y, mid_point.x
    results = _empty_highway_record()
    query = (
        "[out:json];\n"
        f'way(around:10,{lat},{lon})["highway"];\n'
        "out tags center 1;\n"
    )
    data = overpass_query(query, endpoint=endpoint, user_agent=user_agent, max_retry=max_retry)
    for way in data.get("elements", []):
        tags = way.get("tags", {})
        highway_tag = tags.get("highway", "")
        if highway_tag:
            results["type"] = highway_tag
            if highway_tag in HIGHWAY_TYPE_ORDER:
                results["type_vec"][HIGHWAY_TYPE_ORDER[highway_tag]] += 1
            else:
                logger.debug("Unknown OSM highway tag: %s", highway_tag)
        if "lanes" in tags:
            results["lanes"] = tags["lanes"]
        if "maxspeed" in tags:
            results["maxspeed"] = tags["maxspeed"]
    return results


def get_pois_near_linestring(
    linestring: LineString,
    radius: int = 500,
    step: float = 10.0,
    endpoint: str = DEFAULT_OVERPASS_ENDPOINT,
    user_agent: str = DEFAULT_USER_AGENT,
    max_retry: int = 3,
) -> Dict[str, int]:
    pois_dict: Dict[int, Dict[str, str]] = {}
    results: Dict[str, int] = {}
    length = linestring.length
    num_points = max(int(length // step) + 2, 2)
    sample_points = [
        linestring.interpolate(float(i) / float(num_points - 1), normalized=True)
        for i in range(num_points)
    ]
    for pt in sample_points:
        lat, lon = pt.y, pt.x
        query = (
            "[out:json][timeout:25];\n"
            "(\n"
            f'node(around:{radius},{lat},{lon})["amenity"];\n'
            f'relation(around:{radius},{lat},{lon})["landuse"];\n'
            ");\n"
            "out tags center 20;\n"
        )
        data = overpass_query(query, endpoint=endpoint, user_agent=user_agent, max_retry=max_retry)
        for node in data.get("elements", []):
            tags = node.get("tags", {})
            amenity = tags.get("amenity")
            poi_id = node["id"]
            if amenity and poi_id not in pois_dict:
                pois_dict[poi_id] = {"amenity": amenity}
    for poi in pois_dict.values():
        amenity = poi["amenity"]
        results[amenity] = results.get(amenity, 0) + 1
    return results


def enrich_road_network(
    graph: nx.Graph,
    endpoint: str = DEFAULT_OVERPASS_ENDPOINT,
    user_agent: str = DEFAULT_USER_AGENT,
    max_workers: int = 4,
    max_retry: int = 3,
) -> nx.Graph:
    nodes = list(graph.nodes(data=True))

    def process_node(item: Tuple[int, Dict]) -> Tuple[int, Dict]:
        node_id, data = item
        highway_geo = get_osm_highway_type(
            data["geometry"],
            endpoint=endpoint,
            user_agent=user_agent,
            max_retry=max_retry,
        )
        return node_id, highway_geo

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_node = {executor.submit(process_node, item): item[0] for item in nodes}
        for idx, future in enumerate(as_completed(future_to_node), start=1):
            node = future_to_node[future]
            try:
                node_id, highway_geo = future.result()
                graph.nodes[node_id]["highway_type"] = highway_geo
            except Exception as exc:
                logger.warning("Failed to enrich road segment %s: %s", node, exc)
                graph.nodes[node]["highway_type"] = _empty_highway_record()
            if idx % 100 == 0:
                logger.info("Enriched %d/%d road segments", idx, len(nodes))
    return graph


def get_neighbor_geofea(graph: nx.Graph, hop_cutoff: int = 3) -> nx.Graph:
    num_types = len(HIGHWAY_TYPE_ORDER)
    for node, data in graph.nodes(data=True):
        neighbors = nx.single_source_shortest_path_length(graph, node, cutoff=hop_cutoff)
        neighbor_counts = np.zeros(num_types, dtype=np.float32)
        for neighbor in neighbors:
            if neighbor != node:
                neighbor_type = graph.nodes[neighbor].get("highway_type", _empty_highway_record())
                neighbor_counts += np.asarray(neighbor_type["type_vec"], dtype=np.float32)
        data["neighbor_types"] = neighbor_counts
    return graph


def get_road_tf_idf_geofea(graph: nx.Graph) -> Tuple[np.ndarray, np.ndarray]:
    sorted_nodes = sorted(graph.nodes())
    self_road_type = []
    neighbor_counts = []
    for node in sorted_nodes:
        data = graph.nodes[node]
        highway_info = data.get("highway_type", _empty_highway_record())
        self_road_type.append(highway_info["type_vec"])
        neighbor_counts.append(data["neighbor_types"].tolist())
    self_road_arr = np.asarray(self_road_type, dtype=np.float32)
    if not neighbor_counts:
        return self_road_arr, np.zeros((0, len(HIGHWAY_TYPE_ORDER)), dtype=np.float32)
    transformer = TfidfTransformer()
    tf_idf_matrix = transformer.fit_transform(neighbor_counts).toarray().astype(np.float32)
    return self_road_arr, tf_idf_matrix


def _find_geo_and_rel(directory: str) -> Tuple[Optional[str], Optional[str]]:
    geo_path = None
    rel_path = None
    for fname in sorted(os.listdir(directory)):
        if fname.endswith(".geo") and geo_path is None:
            geo_path = os.path.join(directory, fname)
        elif fname.endswith(".rel") and rel_path is None:
            rel_path = os.path.join(directory, fname)
    return geo_path, rel_path


def process_city_road_features(
    city_dir: str,
    output_dir: str,
    endpoint: str = DEFAULT_OVERPASS_ENDPOINT,
    user_agent: str = DEFAULT_USER_AGENT,
    max_workers: int = 4,
    hop_cutoff: int = 3,
    max_retry: int = 3,
    overwrite: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    os.makedirs(output_dir, exist_ok=True)
    self_out = os.path.join(output_dir, "self_road_type.npz")
    tfidf_out = os.path.join(output_dir, "tf_idf_matrix.npz")
    if not overwrite and os.path.exists(self_out) and os.path.exists(tfidf_out):
        logger.info("Skipping %s because output feature files already exist", output_dir)
        return np.load(self_out)["arr_0"], np.load(tfidf_out)["arr_0"]

    geo_path, rel_path = _find_geo_and_rel(city_dir)
    if geo_path is None or rel_path is None:
        raise FileNotFoundError(f"Expected .geo and .rel files inside {city_dir}")

    logger.info("Loading road network from %s and %s", geo_path, rel_path)
    road_network = load_network(geo_path, rel_path)
    enriched = enrich_road_network(
        road_network,
        endpoint=endpoint,
        user_agent=user_agent,
        max_workers=max_workers,
        max_retry=max_retry,
    )
    enriched = get_neighbor_geofea(enriched, hop_cutoff=hop_cutoff)
    self_road_type, tf_idf_matrix = get_road_tf_idf_geofea(enriched)
    np.savez(self_out, self_road_type)
    np.savez(tfidf_out, tf_idf_matrix)
    logger.info(
        "Saved road features to %s and %s (nodes=%d)",
        self_out,
        tfidf_out,
        len(self_road_type),
    )
    return self_road_type, tf_idf_matrix


def configure_logging(log_file: Optional[str] = None) -> None:
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_dir = os.path.dirname(os.path.abspath(log_file))
        os.makedirs(log_dir, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=handlers,
        force=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--user-agent", type=str, default=DEFAULT_USER_AGENT)
    parser.add_argument("--endpoint", type=str, default=DEFAULT_OVERPASS_ENDPOINT)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--hop-cutoff", type=int, default=3)
    parser.add_argument("--max-retry", type=int, default=3)
    parser.add_argument("--log-file", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    configure_logging(args.log_file)

    geo_path, rel_path = _find_geo_and_rel(args.city_dir)
    if geo_path is not None and rel_path is not None:
        process_city_road_features(
            city_dir=args.city_dir,
            output_dir=args.output_dir,
            endpoint=args.endpoint,
            user_agent=args.user_agent,
            max_workers=args.max_workers,
            hop_cutoff=args.hop_cutoff,
            max_retry=args.max_retry,
            overwrite=args.overwrite,
        )
        return

    city_subdirs = [
        d for d in sorted(os.listdir(args.city_dir)) if os.path.isdir(os.path.join(args.city_dir, d))
    ]
    for city_name in tqdm(city_subdirs, desc="Extracting road features"):
        sub_city_dir = os.path.join(args.city_dir, city_name)
        sub_geo, sub_rel = _find_geo_and_rel(sub_city_dir)
        if sub_geo is None or sub_rel is None:
            continue
        process_city_road_features(
            city_dir=sub_city_dir,
            output_dir=os.path.join(args.output_dir, city_name),
            endpoint=args.endpoint,
            user_agent=args.user_agent,
            max_workers=args.max_workers,
            hop_cutoff=args.hop_cutoff,
            max_retry=args.max_retry,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
