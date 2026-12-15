import argparse
import json
import os

import numpy as np
import pandas as pd


def _load_static_geo_matrices(geo_dir):
    coord_file = os.path.join(geo_dir, "coordinate.npy")
    if not os.path.exists(coord_file):
        raise FileNotFoundError(f"Missing coordinate.npy in {geo_dir}")
    coord_matrix = np.load(coord_file)

    merged_geo_file = os.path.join(geo_dir, "geo_feature.npy")
    if os.path.exists(merged_geo_file):
        geo_matrix = np.load(merged_geo_file)
    else:
        poi_matrix = np.load(os.path.join(geo_dir, "poi.npy"))
        road_matrix = np.load(os.path.join(geo_dir, "road.npy"))
        region_matrix = np.load(os.path.join(geo_dir, "region.npy"))
        geo_matrix = np.concatenate([poi_matrix, road_matrix, region_matrix], axis=-1)

    return geo_matrix, coord_matrix


def merge_geo_with_dyna(
    dyna_file,
    geo_dir,
    output_file,
    row_num=None,
    col_num=None,
    chunk_size=10000,
    sep="\t",
):
    if not os.path.exists(dyna_file):
        raise FileNotFoundError(f"Dynamic data file not found: {dyna_file}")

    geo_matrix, coord_matrix = _load_static_geo_matrices(geo_dir)
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    if os.path.exists(output_file):
        os.remove(output_file)

    grid_geo = None
    grid_coord = None
    if row_num is not None and col_num is not None:
        grid_geo = geo_matrix.reshape(row_num, col_num, -1)
        grid_coord = coord_matrix.reshape(row_num, col_num, -1)

    first_chunk = True
    with pd.read_csv(dyna_file, sep=",", chunksize=chunk_size) as reader, open(
        output_file, "w", encoding="utf-8"
    ) as fout:
        for chunk in reader:
            if "row_id" in chunk.columns and "column_id" in chunk.columns:
                if grid_geo is None or grid_coord is None:
                    raise ValueError(
                        "row_num and col_num are required for grid-based dynamic files"
                    )
                row_ids = chunk["row_id"].to_numpy(dtype=np.int64)
                col_ids = chunk["column_id"].to_numpy(dtype=np.int64)
                geo_data = grid_geo[row_ids, col_ids, :]
                coord_data = grid_coord[row_ids, col_ids, :]
            elif "entity_id" in chunk.columns:
                entity_ids = chunk["entity_id"].to_numpy(dtype=np.int64)
                geo_data = geo_matrix[entity_ids]
                coord_data = coord_matrix[entity_ids]
            else:
                raise ValueError(
                    "Dynamic table must contain either (row_id, column_id) or entity_id"
                )

            chunk["geo_features"] = [json.dumps(row.tolist()) for row in geo_data]
            chunk["center_coordinates"] = [
                json.dumps(row.tolist()) for row in coord_data
            ]
            chunk.to_csv(fout, sep=sep, index=False, header=first_chunk)
            first_chunk = False

    return output_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dyna-file", type=str, required=True)
    parser.add_argument("--geo-dir", type=str, required=True)
    parser.add_argument("--output-file", type=str, required=True)
    parser.add_argument("--row-num", type=int, default=None)
    parser.add_argument("--col-num", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=10000)
    parser.add_argument("--sep", type=str, default="\t")
    args = parser.parse_args()

    merge_geo_with_dyna(
        dyna_file=args.dyna_file,
        geo_dir=args.geo_dir,
        output_file=args.output_file,
        row_num=args.row_num,
        col_num=args.col_num,
        chunk_size=args.chunk_size,
        sep=args.sep,
    )


if __name__ == "__main__":
    main()
