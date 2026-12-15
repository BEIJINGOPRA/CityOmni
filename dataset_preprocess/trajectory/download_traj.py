import argparse
import ast
import json
import logging
import math
import os
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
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


def download_page(
    page: int,
    bbox: Sequence[float],
    total: int,
    gpx_city_dir: str,
    date: str = "2000-01-01T00:00:00Z",
    max_retries: int = 5,
    user_agent: str = "CityOmniOSMTraceDownloader/1.0",
) -> Optional[str]:
    url = (
        f"https://api.openstreetmap.org/api/0.6/trackpoints"
        f"?bbox={bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}"
        f"&page={page}&date={date}"
    )
    os.makedirs(gpx_city_dir, exist_ok=True)
    filename = os.path.join(gpx_city_dir, f"trackpoints_page{page}.gpx")
    if os.path.exists(filename):
        logger.debug("Page %d/%d already exists at %s", page, total, filename)
        return filename

    headers = {"User-Agent": user_agent}
    for retry in range(max_retries):
        try:
            with requests.get(url, stream=True, timeout=180, headers=headers) as resp:
                if resp.status_code == 200:
                    with open(filename, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=4096):
                            if chunk:
                                f.write(chunk)
                    logger.debug("Page %d/%d saved to %s", page, total, filename)
                    return filename
                logger.warning("Page %d/%d failed with HTTP %d", page, total, resp.status_code)
                return None
        except requests.RequestException as exc:
            logger.warning(
                "Page %d/%d download exception (%s), retry %d/%d",
                page,
                total,
                exc,
                retry + 1,
                max_retries,
            )
            time.sleep(2 ** retry)
    logger.error("Page %d/%d failed after %d retries", page, total, max_retries)
    return None


def _normalize_timestamp(ts: Optional[datetime]) -> Optional[datetime]:
    if ts is None:
        return None
    if ts.tzinfo is not None:
        return ts.astimezone(timezone.utc).replace(tzinfo=None)
    return ts


def _parse_iso_timestamp(text: Optional[str]) -> Optional[datetime]:
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        return _normalize_timestamp(datetime.fromisoformat(cleaned))
    except ValueError:
        return None


def _parse_gpx_xml(gpx_file: str) -> List[Dict]:
    points: List[Dict] = []
    try:
        tree = ET.parse(gpx_file)
    except Exception as exc:
        logger.warning("Failed to parse GPX XML %s: %s", gpx_file, exc)
        return points
    root = tree.getroot()
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag in ("trkpt", "wpt"):
            lat_val = elem.attrib.get("lat")
            lon_val = elem.attrib.get("lon")
            if lat_val is None or lon_val is None:
                continue
            time_dt = None
            for child in elem:
                if child.tag.split("}")[-1] == "time":
                    time_dt = _parse_iso_timestamp(child.text)
                    break
            points.append(
                {
                    "lat": float(lat_val),
                    "lon": float(lon_val),
                    "time": time_dt,
                }
            )
    return points


def parse_gpx_to_points(gpx_file: str) -> List[Dict]:
    try:
        import gpxpy
    except ImportError:
        return _parse_gpx_xml(gpx_file)

    points: List[Dict] = []
    with open(gpx_file, "r", encoding="utf-8") as f:
        try:
            gpx = gpxpy.parse(f)
        except Exception as exc:
            logger.warning("Failed to parse GPX file %s: %s", gpx_file, exc)
            return points

        for trk in gpx.tracks:
            for seg in trk.segments:
                for pt in seg.points:
                    points.append(
                        {
                            "lat": pt.latitude,
                            "lon": pt.longitude,
                            "time": _normalize_timestamp(pt.time),
                        }
                    )
        for wp in gpx.waypoints:
            points.append(
                {
                    "lat": wp.latitude,
                    "lon": wp.longitude,
                    "time": _normalize_timestamp(wp.time),
                }
            )
    return points


def cluster_points_to_lines(
    points: List[Dict],
    max_time_gap: Optional[timedelta] = None,
    max_points: int = 1024,
    max_distance_km: float = 0.3,
    max_total_distance_km: float = 5.0,
) -> List[List[Dict]]:
    if not points:
        return []
    if max_time_gap is not None:
        points_with_time = [p for p in points if p.get("time") is not None]
        points_without_time = [p for p in points if p.get("time") is None]
        points = sorted(points_with_time, key=lambda x: x["time"]) + points_without_time

    lines: List[List[Dict]] = []
    current_line = [points[0]]
    current_dist = 0.0
    prev_point = points[0]

    for curr_point in points[1:]:
        time_gap_ok = True
        if max_time_gap is not None and curr_point.get("time") is not None and prev_point.get("time") is not None:
            if curr_point["time"] - prev_point["time"] > max_time_gap:
                time_gap_ok = False

        dist_km = haversine_km(
            prev_point["lat"],
            prev_point["lon"],
            curr_point["lat"],
            curr_point["lon"],
        )
        dist_gap_ok = dist_km <= max_distance_km

        if (
            not time_gap_ok
            or not dist_gap_ok
            or len(current_line) >= max_points
            or current_dist + dist_km > max_total_distance_km
        ):
            if len(current_line) > 1:
                lines.append(current_line)
            current_line = [curr_point]
            current_dist = 0.0
        else:
            current_dist += dist_km
            current_line.append(curr_point)
        prev_point = curr_point

    if len(current_line) > 1:
        lines.append(current_line)
    return lines


def export_linestring_geojson(lines: List[List[Dict]], out_path: str) -> None:
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    features = []
    for idx, line in enumerate(lines):
        coords_with_timestamps = []
        for point in line:
            timestamp = point.get("time")
            if isinstance(timestamp, datetime):
                ts_str = timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")
            elif timestamp is None:
                ts_str = ""
            else:
                ts_str = str(timestamp)
            coords_with_timestamps.append([point["lon"], point["lat"], ts_str])
        if len(coords_with_timestamps) < 2:
            continue
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords_with_timestamps},
                "properties": {"track_index": idx},
            }
        )

    geojson = {"type": "FeatureCollection", "features": features}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(geojson, f, ensure_ascii=False, indent=2)


def compute_geo_bbox(geo_path: str) -> Tuple[float, float, float, float]:
    geo_coords = pd.read_csv(geo_path, sep=",", encoding="utf-8")["coordinates"].tolist()
    min_lon, max_lon, min_lat, max_lat = 180.0, -180.0, 90.0, -90.0
    for raw_coords in geo_coords:
        parsed = np.asarray(ast.literal_eval(raw_coords), dtype=np.float64)
        if parsed.ndim == 1:
            parsed = parsed.reshape(1, -1)
        if parsed.size == 0:
            continue
        min_lon = min(min_lon, float(np.min(parsed[:, 0])))
        max_lon = max(max_lon, float(np.max(parsed[:, 0])))
        min_lat = min(min_lat, float(np.min(parsed[:, 1])))
        max_lat = max(max_lat, float(np.max(parsed[:, 1])))
    if min_lon > max_lon or min_lat > max_lat:
        raise ValueError(f"Could not compute valid bounding box from {geo_path}")
    return (min_lon, min_lat, max_lon, max_lat)


def get_city_bboxes(city_dir: str) -> List[Tuple[str, Tuple[float, float, float, float]]]:
    bboxes: List[Tuple[str, Tuple[float, float, float, float]]] = []
    direct_geo_files = [f for f in sorted(os.listdir(city_dir)) if f.endswith(".geo")]
    if direct_geo_files:
        city_name = os.path.basename(os.path.abspath(city_dir))
        bboxes.append((city_name, compute_geo_bbox(os.path.join(city_dir, direct_geo_files[0]))))
        return bboxes

    sub_dirs = [
        d for d in sorted(os.listdir(city_dir)) if os.path.isdir(os.path.join(city_dir, d))
    ]
    for sub_dir in tqdm(sub_dirs, desc="Computing city bounding boxes"):
        sub_path = os.path.join(city_dir, sub_dir)
        geo_files = [f for f in sorted(os.listdir(sub_path)) if f.endswith(".geo")]
        if not geo_files:
            continue
        city_name = os.path.splitext(geo_files[0])[0]
        bboxes.append((city_name, compute_geo_bbox(os.path.join(sub_path, geo_files[0]))))
    return bboxes


def download_and_cluster_city(
    city_name: str,
    bbox: Sequence[float],
    gpx_root_dir: str,
    output_dir: str,
    date: str = "2000-01-01T00:00:00Z",
    max_pages: int = 100,
    threads: int = 2,
    max_retries: int = 5,
    max_time_gap_minutes: float = 5.0,
    max_points: int = 1024,
    max_distance_km: float = 0.3,
    max_total_distance_km: float = 5.0,
    user_agent: str = "CityOmniOSMTraceDownloader/1.0",
    skip_download: bool = False,
) -> int:
    gpx_city_dir = os.path.join(gpx_root_dir, city_name)
    city_out_dir = os.path.join(output_dir, city_name)
    os.makedirs(gpx_city_dir, exist_ok=True)
    os.makedirs(city_out_dir, exist_ok=True)

    if not skip_download:
        logger.info("Downloading up to %d GPX pages for %s (bbox=%s)", max_pages, city_name, list(bbox))
        with ThreadPoolExecutor(max_workers=threads) as executor:
            futures = [
                executor.submit(
                    download_page,
                    page=page,
                    bbox=bbox,
                    total=max_pages,
                    gpx_city_dir=gpx_city_dir,
                    date=date,
                    max_retries=max_retries,
                    user_agent=user_agent,
                )
                for page in range(0, max_pages)
            ]
            for _ in tqdm(as_completed(futures), total=max_pages, desc=f"Downloading {city_name}"):
                pass

    gpx_files = sorted(f for f in os.listdir(gpx_city_dir) if f.endswith(".gpx"))
    max_time_gap = timedelta(minutes=max_time_gap_minutes)
    all_lines: List[List[Dict]] = []
    for fname in tqdm(gpx_files, desc=f"Clustering GPX for {city_name}"):
        points = parse_gpx_to_points(os.path.join(gpx_city_dir, fname))
        lines = cluster_points_to_lines(
            points,
            max_time_gap=max_time_gap,
            max_points=max_points,
            max_distance_km=max_distance_km,
            max_total_distance_km=max_total_distance_km,
        )
        all_lines.extend(lines)

    geojson_path = os.path.join(city_out_dir, "all_tracks.geojson")
    if all_lines:
        export_linestring_geojson(all_lines, geojson_path)
        logger.info("Exported %d tracks to %s", len(all_lines), geojson_path)
    else:
        logger.warning("No valid tracks clustered for %s", city_name)
    return len(all_lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--gpx-dir", type=str, default=None)
    parser.add_argument("--bbox", type=float, nargs=4, default=None)
    parser.add_argument("--city-name", type=str, default="region")
    parser.add_argument("--date", type=str, default="2000-01-01T00:00:00Z")
    parser.add_argument("--max-pages", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--max-time-gap-minutes", type=float, default=5.0)
    parser.add_argument("--max-points", type=int, default=1024)
    parser.add_argument("--max-distance-km", type=float, default=0.3)
    parser.add_argument("--max-total-distance-km", type=float, default=5.0)
    parser.add_argument("--user-agent", type=str, default="CityOmniOSMTraceDownloader/1.0")
    parser.add_argument("--skip-download", action="store_true")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.city_dir is None and args.bbox is None:
        raise ValueError("Provide either --city-dir or --bbox")

    os.makedirs(args.output_dir, exist_ok=True)
    gpx_root_dir = args.gpx_dir if args.gpx_dir is not None else os.path.join(args.output_dir, "gpx")
    os.makedirs(gpx_root_dir, exist_ok=True)

    if args.bbox is not None:
        city_targets = [(args.city_name, tuple(args.bbox))]
    else:
        city_targets = get_city_bboxes(args.city_dir)

    total_lines = 0
    for city_name, bbox in city_targets:
        total_lines += download_and_cluster_city(
            city_name=city_name,
            bbox=bbox,
            gpx_root_dir=gpx_root_dir,
            output_dir=args.output_dir,
            date=args.date,
            max_pages=args.max_pages,
            threads=args.threads,
            max_retries=args.max_retries,
            max_time_gap_minutes=args.max_time_gap_minutes,
            max_points=args.max_points,
            max_distance_km=args.max_distance_km,
            max_total_distance_km=args.max_total_distance_km,
            user_agent=args.user_agent,
            skip_download=args.skip_download,
        )
    logger.info("Total clustered tracks exported across all cities: %d", total_lines)


if __name__ == "__main__":
    main()
