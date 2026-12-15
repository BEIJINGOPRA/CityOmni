import argparse
import ast
import csv
import json
import logging
import math
import os
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class FoursquareDataSplitter:
    def __init__(self, cities_file: str, pois_file: str, checkins_file: str):
        self.cities_file = cities_file
        self.pois_file = pois_file
        self.checkins_file = checkins_file
        self.cities: List[Dict] = []
        self.venue_to_city: Dict[str, str] = {}
        self.venue_to_poi_info: Dict[str, Dict] = {}
        self.poi_name_counts: Dict[str, int] = defaultdict(int)
        self.poi_visit_counts: Dict[str, int] = defaultdict(int)

    def load_cities(self) -> List[Dict]:
        if not os.path.exists(self.cities_file):
            raise FileNotFoundError(f"Cities file not found: {self.cities_file}")
        logger.info("Loading city metadata from %s", self.cities_file)
        cities: List[Dict] = []
        with open(self.cities_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 6:
                    city_data = {
                        "city_name": parts[0],
                        "latitude": float(parts[1]),
                        "longitude": float(parts[2]),
                        "country_code": parts[3],
                        "country_name": parts[4],
                        "city_type": parts[5],
                        "city_folder": self._clean_city_name(parts[0]),
                    }
                    cities.append(city_data)
        self.cities = cities
        logger.info("Loaded %d cities", len(cities))
        return cities

    def _clean_city_name(self, city_name: str) -> str:
        invalid_chars = '<>:"/\\|?*'
        for char in invalid_chars:
            city_name = city_name.replace(char, "_")
        city_name = city_name.replace(" ", "_")
        return "_".join(filter(None, city_name.split("_")))

    def _calculate_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        lat1_rad = math.radians(lat1)
        lon1_rad = math.radians(lon1)
        lat2_rad = math.radians(lat2)
        lon2_rad = math.radians(lon2)
        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad
        a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2.0) ** 2
        a = min(1.0, max(0.0, a))
        c = 2.0 * math.asin(math.sqrt(a))
        return 6371.0 * c

    def _find_nearest_city(self, poi_lat: float, poi_lon: float) -> Optional[str]:
        if not self.cities:
            return None
        min_distance = float("inf")
        nearest_city = None
        for city in self.cities:
            distance = self._calculate_distance(
                poi_lat,
                poi_lon,
                city["latitude"],
                city["longitude"],
            )
            if distance < min_distance:
                min_distance = distance
                nearest_city = city["city_folder"]
        return nearest_city

    def load_pois_data(self) -> None:
        if not os.path.exists(self.pois_file):
            raise FileNotFoundError(f"POIs file not found: {self.pois_file}")
        logger.info("Loading POI metadata from %s", self.pois_file)
        total_pois = 0
        processed_count = 0
        with open(self.pois_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 5:
                    venue_id = parts[0]
                    latitude = float(parts[1])
                    longitude = float(parts[2])
                    category = parts[3]
                    country_code = parts[4]
                    city = self._find_nearest_city(latitude, longitude)
                    if city:
                        self.venue_to_city[venue_id] = city
                        self.venue_to_poi_info[venue_id] = {
                            "venue_id": venue_id,
                            "latitude": latitude,
                            "longitude": longitude,
                            "category": category,
                            "country_code": country_code,
                        }
                        self.poi_name_counts[category] += 1
                        total_pois += 1
                processed_count += 1
                if processed_count % 100000 == 0:
                    logger.info(
                        "Processed %d POI rows (%d assigned to cities)",
                        processed_count,
                        len(self.venue_to_city),
                    )
        logger.info("Loaded %d POIs across %d unique categories", total_pois, len(self.poi_name_counts))

    def _parse_checkin_time(self, utc_time: str, timezone_offset: int) -> Optional[str]:
        for fmt in ("%a %b %d %H:%M:%S +0000 %Y", "%Y-%m-%d %H:%M:%S"):
            try:
                utc_dt = datetime.strptime(utc_time, fmt)
                local_dt = utc_dt + timedelta(minutes=timezone_offset)
                return local_dt.strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
        return None

    def process_checkins_streaming(
        self,
        output_dir: str,
        min_checkins: int = 5,
        min_trajectory_length: int = 10,
        max_trajectory_length: int = 64,
        max_time_interval_hours: float = 24.0,
    ) -> None:
        if not os.path.exists(self.checkins_file):
            raise FileNotFoundError(f"Check-ins file not found: {self.checkins_file}")

        os.makedirs(output_dir, exist_ok=True)
        logger.info("First pass: counting POI visits from %s", self.checkins_file)
        with open(self.checkins_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 4:
                    venue_id = parts[1]
                    self.poi_visit_counts[venue_id] += 1

        valid_venue_ids = {
            venue_id
            for venue_id, count in self.poi_visit_counts.items()
            if count >= min_checkins and venue_id in self.venue_to_poi_info
        }
        total_pois_before = len(self.venue_to_poi_info)
        self.venue_to_city = {k: v for k, v in self.venue_to_city.items() if k in valid_venue_ids}
        self.venue_to_poi_info = {k: v for k, v in self.venue_to_poi_info.items() if k in valid_venue_ids}
        total_pois_after = len(self.venue_to_poi_info)
        logger.info(
            "Filtered POIs with visits >= %d: %d -> %d",
            min_checkins,
            total_pois_before,
            total_pois_after,
        )

        city_venue_to_index: Dict[str, Dict[str, int]] = {}
        for city in self.cities:
            city_folder = city["city_folder"]
            city_pois = [
                (venue_id, poi_info)
                for venue_id, poi_info in self.venue_to_poi_info.items()
                if self.venue_to_city.get(venue_id) == city_folder
            ]
            city_pois.sort(key=lambda x: x[0])
            city_venue_to_index[city_folder] = {venue_id: idx for idx, (venue_id, _) in enumerate(city_pois)}
            city_path = os.path.join(output_dir, city_folder)
            os.makedirs(city_path, exist_ok=True)
            if city_pois:
                pois_out_path = os.path.join(city_path, "pois.csv")
                with open(pois_out_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=["venue_id", "latitude", "longitude", "category", "country_code"],
                    )
                    writer.writeheader()
                    for _, poi_info in city_pois:
                        writer.writerow(poi_info)

        logger.info("Second pass: filtering and grouping check-ins...")
        all_valid_checkins: List[Dict] = []
        processed_count = 0
        valid_checkins_count = 0
        filtered_checkins_count = 0
        time_format_error_count = 0

        with open(self.checkins_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 4:
                    user_id = parts[0]
                    venue_id = parts[1]
                    utc_time = parts[2]
                    try:
                        timezone_offset = int(parts[3])
                    except ValueError:
                        timezone_offset = 0

                    if venue_id not in valid_venue_ids:
                        filtered_checkins_count += 1
                        processed_count += 1
                        continue

                    local_time = self._parse_checkin_time(utc_time, timezone_offset)
                    if local_time is None:
                        time_format_error_count += 1
                        processed_count += 1
                        continue

                    poi_info = self.venue_to_poi_info[venue_id]
                    city = self.venue_to_city[venue_id]
                    if city not in city_venue_to_index or venue_id not in city_venue_to_index[city]:
                        filtered_checkins_count += 1
                        processed_count += 1
                        continue

                    poi_index = city_venue_to_index[city][venue_id]
                    all_valid_checkins.append(
                        {
                            "user_id": user_id,
                            "venue_id": str(poi_index),
                            "original_venue_id": venue_id,
                            "poi_latitude": poi_info["latitude"],
                            "poi_longitude": poi_info["longitude"],
                            "local_time": local_time,
                        }
                    )
                    valid_checkins_count += 1

                processed_count += 1
                if processed_count % 1000000 == 0:
                    logger.info("Processed %d check-ins (%d valid)", processed_count, valid_checkins_count)

        all_valid_checkins.sort(key=lambda x: (x["user_id"], x["local_time"]))
        city_trajectories: Dict[str, List[Dict]] = {city["city_folder"]: [] for city in self.cities}

        current_user: Optional[str] = None
        current_user_checkins: List[Dict] = []
        total_trajectories = 0
        processed_users = 0

        for checkin in all_valid_checkins:
            if current_user != checkin["user_id"]:
                if current_user_checkins and current_user is not None:
                    total_trajectories += self._process_user_trajectories(
                        current_user,
                        current_user_checkins,
                        city_trajectories,
                        min_trajectory_length,
                        max_trajectory_length,
                        max_time_interval_hours,
                    )
                    processed_users += 1
                current_user = checkin["user_id"]
                current_user_checkins = [checkin]
            else:
                current_user_checkins.append(checkin)

        if current_user_checkins and current_user is not None:
            total_trajectories += self._process_user_trajectories(
                current_user,
                current_user_checkins,
                city_trajectories,
                min_trajectory_length,
                max_trajectory_length,
                max_time_interval_hours,
            )
            processed_users += 1

        logger.info(
            "Check-ins summary: processed=%d valid=%d filtered=%d time_errors=%d users=%d trajectories=%d",
            processed_count,
            valid_checkins_count,
            filtered_checkins_count,
            time_format_error_count,
            processed_users,
            total_trajectories,
        )

        for city in self.cities:
            city_folder = city["city_folder"]
            city_path = os.path.join(output_dir, city_folder)
            if city_trajectories[city_folder]:
                checkins_out_path = os.path.join(city_path, "checkins.csv")
                with open(checkins_out_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=[
                            "user_id",
                            "trajectory_length",
                            "start_time",
                            "end_time",
                            "venue_ids",
                            "original_venue_ids",
                            "poi_coordinates",
                            "local_times",
                        ],
                    )
                    writer.writeheader()
                    for trajectory in city_trajectories[city_folder]:
                        writer.writerow(
                            {
                                "user_id": trajectory["user_id"],
                                "trajectory_length": trajectory["trajectory_length"],
                                "start_time": trajectory["start_time"],
                                "end_time": trajectory["end_time"],
                                "venue_ids": str(trajectory["venue_ids"]),
                                "original_venue_ids": str(trajectory["original_venue_ids"]),
                                "poi_coordinates": str(trajectory["poi_coordinates"]),
                                "local_times": str(trajectory["local_times"]),
                            }
                        )
                logger.info("City %s: saved %d trajectories", city_folder, len(city_trajectories[city_folder]))

    def _process_user_trajectories(
        self,
        user_id: str,
        checkins: List[Dict],
        city_trajectories: Dict[str, List[Dict]],
        min_length: int,
        max_length: int,
        max_time_interval_hours: float = 24.0,
    ) -> int:
        if len(checkins) < min_length:
            return 0
        checkins.sort(key=lambda x: x["local_time"])
        city_segments = self._split_trajectory_by_city(checkins, min_length, max_length, max_time_interval_hours)
        trajectories_written = 0
        for city, segment in city_segments:
            if city in city_trajectories:
                city_trajectories[city].append(self._trajectory_to_row(user_id, segment))
                trajectories_written += 1
        return trajectories_written

    def _trajectory_to_row(self, user_id: str, trajectory: List[Dict]) -> Dict:
        if not trajectory:
            raise ValueError("Trajectory cannot be empty")
        venue_ids = [c["venue_id"] for c in trajectory]
        original_venue_ids = [c["original_venue_id"] for c in trajectory]
        poi_coordinates = [[c["poi_longitude"], c["poi_latitude"]] for c in trajectory]
        local_times = [c["local_time"] for c in trajectory]
        return {
            "user_id": user_id,
            "trajectory_length": len(trajectory),
            "start_time": trajectory[0]["local_time"],
            "end_time": trajectory[-1]["local_time"],
            "venue_ids": venue_ids,
            "original_venue_ids": original_venue_ids,
            "poi_coordinates": poi_coordinates,
            "local_times": local_times,
        }

    def _split_trajectory_by_city(
        self,
        trajectory: List[Dict],
        min_length: int,
        max_length: int,
        max_time_interval_hours: float = 24.0,
    ) -> List[Tuple[str, List[Dict]]]:
        city_segments: List[Tuple[str, List[Dict]]] = []
        current_city: Optional[str] = None
        current_segment: List[Dict] = []

        for checkin in trajectory:
            original_venue_id = checkin["original_venue_id"]
            city = self.venue_to_city.get(original_venue_id)
            if city is None:
                continue

            should_split = False
            if current_segment:
                prev_checkin = current_segment[-1]
                time_interval = self._calculate_time_interval_hours(
                    prev_checkin["local_time"],
                    checkin["local_time"],
                )
                if time_interval > max_time_interval_hours:
                    should_split = True

            if current_city is None:
                current_city = city
                current_segment = [checkin]
            elif city == current_city and not should_split:
                current_segment.append(checkin)
            else:
                if current_segment and current_city is not None:
                    city_segments.extend(
                        self._split_long_trajectory(current_city, current_segment, min_length, max_length)
                    )
                current_city = city
                current_segment = [checkin]

        if current_segment and current_city is not None:
            city_segments.extend(
                self._split_long_trajectory(current_city, current_segment, min_length, max_length)
            )
        return city_segments

    def _split_long_trajectory(
        self,
        city: str,
        segment: List[Dict],
        min_length: int,
        max_length: int,
    ) -> List[Tuple[str, List[Dict]]]:
        if len(segment) < min_length:
            return []
        if len(segment) <= max_length:
            return [(city, segment)]
        result: List[Tuple[str, List[Dict]]] = []
        for i in range(0, len(segment), max_length):
            sub_trajectory = segment[i : i + max_length]
            if len(sub_trajectory) >= min_length:
                result.append((city, sub_trajectory))
        return result

    def save_poi_distance_statistics(self, output_dir: str) -> None:
        for city in self.cities:
            city_folder = city["city_folder"]
            city_path = os.path.join(output_dir, city_folder)
            city_pois = [
                (
                    self._calculate_distance(
                        poi_info["latitude"],
                        poi_info["longitude"],
                        city["latitude"],
                        city["longitude"],
                    ),
                    poi_info,
                )
                for venue_id, poi_info in self.venue_to_poi_info.items()
                if self.venue_to_city.get(venue_id) == city_folder
            ]
            if not city_pois:
                continue
            os.makedirs(city_path, exist_ok=True)
            city_pois.sort(key=lambda x: x[0], reverse=True)
            distance_file = os.path.join(city_path, "poi_distances_sorted.csv")
            with open(distance_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["distance_km", "venue_id", "latitude", "longitude", "category", "country_code"])
                for distance, poi_data in city_pois:
                    writer.writerow(
                        [
                            distance,
                            poi_data["venue_id"],
                            poi_data["latitude"],
                            poi_data["longitude"],
                            poi_data["category"],
                            poi_data["country_code"],
                        ]
                    )
            distances = [d for d, _ in city_pois]
            sorted_distances = sorted(distances)
            n = len(sorted_distances)
            stats_file = os.path.join(city_path, "poi_distance_stats.csv")
            with open(stats_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["statistic", "value_km"])
                writer.writerow(["total_pois", n])
                writer.writerow(["max_distance_km", max(distances)])
                writer.writerow(["min_distance_km", min(distances)])
                writer.writerow(["avg_distance_km", sum(distances) / n])
                writer.writerow(["median_distance_km", sorted_distances[n // 2]])
                writer.writerow(["q75_distance_km", sorted_distances[min(n - 1, int(0.75 * n))]])
                writer.writerow(["q25_distance_km", sorted_distances[int(0.25 * n)]])

    def save_poi_name_statistics(self, output_dir: str) -> None:
        sorted_poi_names = sorted(self.poi_name_counts.items(), key=lambda x: x[1], reverse=True)
        poi_names_file = os.path.join(output_dir, "poi_names_statistics.csv")
        with open(poi_names_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["poi_category", "count"])
            for poi_name, count in sorted_poi_names:
                writer.writerow([poi_name, count])
        poi_names_json_file = os.path.join(output_dir, "poi_names_statistics.json")
        with open(poi_names_json_file, "w", encoding="utf-8") as f:
            json.dump(dict(sorted_poi_names), f, indent=2, ensure_ascii=False)

    def save_poi_visit_statistics(self, output_dir: str) -> None:
        sorted_visit_counts = sorted(self.poi_visit_counts.items(), key=lambda x: x[1], reverse=True)
        visit_counts_file = os.path.join(output_dir, "poi_visit_counts.csv")
        with open(visit_counts_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["venue_id", "visit_count"])
            for venue_id, count in sorted_visit_counts:
                writer.writerow([venue_id, count])

    def save_summary(self, output_dir: str) -> None:
        summary_file = os.path.join(output_dir, "cities_summary.csv")
        with open(summary_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "city_name",
                    "city_folder",
                    "latitude",
                    "longitude",
                    "country_code",
                    "country_name",
                    "city_type",
                    "pois_count",
                    "max_poi_distance_km",
                    "avg_poi_distance_km",
                ],
            )
            writer.writeheader()
            for city in self.cities:
                city_folder = city["city_folder"]
                city_pois = [
                    poi_info
                    for venue_id, poi_info in self.venue_to_poi_info.items()
                    if self.venue_to_city.get(venue_id) == city_folder
                ]
                max_distance = 0.0
                avg_distance = 0.0
                if city_pois:
                    distances = [
                        self._calculate_distance(
                            poi["latitude"],
                            poi["longitude"],
                            city["latitude"],
                            city["longitude"],
                        )
                        for poi in city_pois
                    ]
                    max_distance = max(distances)
                    avg_distance = sum(distances) / len(distances)
                writer.writerow(
                    {
                        "city_name": city["city_name"],
                        "city_folder": city_folder,
                        "latitude": city["latitude"],
                        "longitude": city["longitude"],
                        "country_code": city["country_code"],
                        "country_name": city["country_name"],
                        "city_type": city["city_type"],
                        "pois_count": len(city_pois),
                        "max_poi_distance_km": max_distance,
                        "avg_poi_distance_km": avg_distance,
                    }
                )

    def _verify_poi_index_consistency(self, output_dir: str) -> None:
        for city in self.cities:
            city_folder = city["city_folder"]
            city_path = os.path.join(output_dir, city_folder)
            pois_file = os.path.join(city_path, "pois.csv")
            checkins_file = os.path.join(city_path, "checkins.csv")
            if not os.path.exists(pois_file) or not os.path.exists(checkins_file):
                continue
            with open(pois_file, "r", encoding="utf-8") as f:
                pois_data = list(csv.DictReader(f))
            with open(checkins_file, "r", encoding="utf-8") as f:
                trajectories = list(csv.DictReader(f))
            for i, trajectory in enumerate(trajectories):
                venue_ids = ast.literal_eval(trajectory["venue_ids"])
                original_venue_ids = ast.literal_eval(trajectory["original_venue_ids"])
                for j, (poi_index, original_venue_id) in enumerate(zip(venue_ids, original_venue_ids)):
                    poi_index_int = int(poi_index)
                    if poi_index_int < 0 or poi_index_int >= len(pois_data):
                        raise ValueError(
                            f"Invalid POI index {poi_index_int} in {city_folder} trajectory {i} position {j}"
                        )
                    expected_venue_id = pois_data[poi_index_int]["venue_id"]
                    if expected_venue_id != original_venue_id:
                        raise ValueError(
                            f"POI index mismatch in {city_folder}: expected {expected_venue_id}, got {original_venue_id}"
                        )

    def save_city_trajectory_statistics(self, output_dir: str) -> None:
        trajectory_stats_list: List[Dict] = []
        for city in self.cities:
            city_folder = city["city_folder"]
            checkins_file = os.path.join(output_dir, city_folder, "checkins.csv")
            if os.path.exists(checkins_file):
                with open(checkins_file, "r", encoding="utf-8") as f:
                    trajectory_count = sum(1 for _ in csv.DictReader(f))
                trajectory_stats_list.append(
                    {
                        "city_name": city["city_name"],
                        "city_folder": city_folder,
                        "trajectory_count": trajectory_count,
                    }
                )
        trajectory_stats_list.sort(key=lambda x: x["trajectory_count"], reverse=True)
        stats_csv = os.path.join(output_dir, "city_trajectory_statistics.csv")
        with open(stats_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["city_name", "city_folder", "trajectory_count"])
            writer.writeheader()
            writer.writerows(trajectory_stats_list)
        stats_json = os.path.join(output_dir, "city_trajectory_statistics.json")
        with open(stats_json, "w", encoding="utf-8") as f:
            json.dump(trajectory_stats_list, f, indent=2, ensure_ascii=False)

    def _calculate_time_interval_hours(self, time1_str: str, time2_str: str) -> float:
        try:
            time1 = datetime.strptime(time1_str, "%Y-%m-%d %H:%M:%S")
            time2 = datetime.strptime(time2_str, "%Y-%m-%d %H:%M:%S")
            return abs((time2 - time1).total_seconds()) / 3600.0
        except ValueError:
            return 0.0

    def run(
        self,
        output_dir: str,
        min_checkins: int = 5,
        min_trajectory_length: int = 10,
        max_trajectory_length: int = 64,
        max_time_interval_hours: float = 24.0,
    ) -> None:
        if min_checkins < 1:
            raise ValueError("min_checkins must be >= 1")
        if min_trajectory_length < 1:
            raise ValueError("min_trajectory_length must be >= 1")
        if max_trajectory_length < min_trajectory_length:
            raise ValueError("max_trajectory_length must be >= min_trajectory_length")
        if max_time_interval_hours <= 0:
            raise ValueError("max_time_interval_hours must be > 0")

        os.makedirs(output_dir, exist_ok=True)
        self.load_cities()
        self.load_pois_data()
        self.process_checkins_streaming(
            output_dir=output_dir,
            min_checkins=min_checkins,
            min_trajectory_length=min_trajectory_length,
            max_trajectory_length=max_trajectory_length,
            max_time_interval_hours=max_time_interval_hours,
        )
        self.save_poi_distance_statistics(output_dir)
        self.save_poi_name_statistics(output_dir)
        self.save_poi_visit_statistics(output_dir)
        self.save_summary(output_dir)
        self._verify_poi_index_consistency(output_dir)
        self.save_city_trajectory_statistics(output_dir)
        logger.info("Completed city splitting into %s", output_dir)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cities-file", type=str, required=True)
    parser.add_argument("--pois-file", type=str, required=True)
    parser.add_argument("--checkins-file", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--min-checkins", type=int, default=5)
    parser.add_argument("--min-trajectory-length", type=int, default=10)
    parser.add_argument("--max-trajectory-length", type=int, default=64)
    parser.add_argument("--max-time-interval-hours", type=float, default=24.0)
    parser.add_argument("--verbose", action="store_true")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    splitter = FoursquareDataSplitter(
        cities_file=args.cities_file,
        pois_file=args.pois_file,
        checkins_file=args.checkins_file,
    )
    splitter.run(
        output_dir=args.output_dir,
        min_checkins=args.min_checkins,
        min_trajectory_length=args.min_trajectory_length,
        max_trajectory_length=args.max_trajectory_length,
        max_time_interval_hours=args.max_time_interval_hours,
    )


if __name__ == "__main__":
    main()
