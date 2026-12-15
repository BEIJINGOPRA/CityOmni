import argparse
import os

import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import ArpackNoConvergence, eigsh


def _to_csr_adjacency(adj):
    if isinstance(adj, nx.Graph):
        return nx.to_scipy_sparse_array(adj, format="csr", dtype=np.float64)
    if sp.issparse(adj):
        return adj.tocsr().astype(np.float64)
    return sp.csr_matrix(np.asarray(adj, dtype=np.float64))


def compute_laplacian_pe(adj, pe_dim=8, tol=1e-10):
    adj_csr = _to_csr_adjacency(adj)
    num_nodes = adj_csr.shape[0]
    if adj_csr.shape[0] != adj_csr.shape[1]:
        raise ValueError("Adjacency matrix must be square")
    if num_nodes == 0:
        return np.zeros((0, pe_dim), dtype=np.float32)
    if num_nodes == 1 or pe_dim <= 0:
        return np.zeros((num_nodes, max(0, pe_dim)), dtype=np.float32)

    sym_adj = 0.5 * (adj_csr + adj_csr.T)
    deg = np.asarray(sym_adj.sum(axis=1)).ravel()
    inv_sqrt_deg = np.zeros(num_nodes, dtype=np.float64)
    positive = deg > 0
    inv_sqrt_deg[positive] = 1.0 / np.sqrt(deg[positive])
    d_inv_sqrt = sp.diags(inv_sqrt_deg, format="csr")
    norm_lap = sp.eye(num_nodes, format="csr", dtype=np.float64) - (
        d_inv_sqrt @ sym_adj @ d_inv_sqrt
    )

    num_eigs = min(pe_dim + 1, num_nodes)
    if num_nodes <= 256 or num_eigs >= num_nodes - 1:
        vals, vecs = np.linalg.eigh(norm_lap.toarray())
    else:
        ncv = min(num_nodes - 1, max(4 * num_eigs + 1, 40))
        effective_tol = min(float(tol), 1e-10)
        try:
            vals, vecs = eigsh(
                norm_lap, k=num_eigs, which="SM", tol=effective_tol, ncv=ncv
            )
            if np.min(vals) > 1e-4 and np.any(positive):
                vals, vecs = eigsh(
                    norm_lap, k=num_eigs, sigma=-1e-6, which="LM", tol=1e-8
                )
        except (ArpackNoConvergence, RuntimeError):
            try:
                vals, vecs = eigsh(
                    norm_lap, k=num_eigs, sigma=-1e-6, which="LM", tol=1e-8
                )
            except (ArpackNoConvergence, RuntimeError):
                vals, vecs = np.linalg.eigh(norm_lap.toarray())

    order = np.argsort(vals)
    vecs = vecs[:, order]
    nontrivial = vecs[:, 1 : 1 + pe_dim]
    norms = np.linalg.norm(nontrivial, axis=0, keepdims=True)
    nontrivial = nontrivial / (norms + 1e-8)

    pe = np.zeros((num_nodes, pe_dim), dtype=np.float32)
    available = nontrivial.shape[1]
    if available > 0:
        pe[:, :available] = nontrivial.astype(np.float32)
    return pe


def compute_random_walk_se(adj, walk_length=8):
    adj_csr = _to_csr_adjacency(adj)
    num_nodes = adj_csr.shape[0]
    if adj_csr.shape[0] != adj_csr.shape[1]:
        raise ValueError("Adjacency matrix must be square")
    if num_nodes == 0 or walk_length <= 0:
        return np.zeros((num_nodes, max(0, walk_length)), dtype=np.float32)

    deg = np.asarray(adj_csr.sum(axis=1)).ravel()
    inv_deg = np.zeros(num_nodes, dtype=np.float64)
    positive = deg > 0
    inv_deg[positive] = 1.0 / deg[positive]
    trans = (sp.diags(inv_deg, format="csr") @ adj_csr).tocsr()

    rw_se = np.zeros((num_nodes, walk_length), dtype=np.float32)

    if num_nodes <= 2048:
        p_dense = trans.toarray()
        p_power = p_dense.copy()
        rw_se[:, 0] = np.diag(p_power).astype(np.float32)
        for step in range(1, walk_length):
            p_power = p_power @ p_dense
            rw_se[:, step] = np.diag(p_power).astype(np.float32)
        return rw_se

    p_power = trans.copy()
    rw_se[:, 0] = p_power.diagonal().astype(np.float32)
    avg_deg = float(trans.nnz) / max(num_nodes, 1)
    switched_step = None

    for step in range(1, walk_length):
        if p_power.nnz * max(avg_deg, 1.0) > 5e7:
            switched_step = step
            break
        p_power = (p_power @ trans).tocsr()
        rw_se[:, step] = p_power.diagonal().astype(np.float32)

    if switched_step is not None:
        batch_size = max(1, min(256, num_nodes))
        for start in range(0, num_nodes, batch_size):
            end = min(num_nodes, start + batch_size)
            block = p_power[start:end].toarray()
            col_indices = np.arange(start, end)
            row_indices = np.arange(end - start)
            for step in range(switched_step, walk_length):
                block = block @ trans
                rw_se[start:end, step] = block[row_indices, col_indices].astype(
                    np.float32
                )

    return rw_se


def compute_spd_bias_matrix(adj, max_dist=8, return_sparse=True):
    if isinstance(adj, nx.Graph):
        graph = adj
        num_nodes = graph.number_of_nodes()
    else:
        adj_csr = _to_csr_adjacency(adj)
        num_nodes = adj_csr.shape[0]
        graph = nx.from_scipy_sparse_array(adj_csr)

    if not return_sparse:
        spd_dense = np.full((num_nodes, num_nodes), max_dist, dtype=np.int32)
        for src in range(num_nodes):
            lengths = nx.single_source_shortest_path_length(graph, src, cutoff=max_dist)
            for dst, dist in lengths.items():
                spd_dense[src, dst] = min(int(dist), max_dist)
        return spd_dense

    rows = []
    cols = []
    data = []
    for src in range(num_nodes):
        lengths = nx.single_source_shortest_path_length(graph, src, cutoff=max_dist)
        for dst, dist in lengths.items():
            dist_val = min(int(dist), max_dist)
            if 1 <= dist_val <= max_dist:
                rows.append(src)
                cols.append(dst)
                data.append(dist_val)

    return sp.coo_matrix(
        (
            np.asarray(data, dtype=np.int32),
            (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
        ),
        shape=(num_nodes, num_nodes),
    )


def spd_sparse_to_dense(spd_mat, max_dist=8, node_ids=None):
    dense = (
        spd_mat.toarray().astype(np.int32, copy=True)
        if sp.issparse(spd_mat)
        else np.array(spd_mat, dtype=np.int32, copy=True)
    )
    if dense.ndim != 2:
        raise ValueError(f"Expected 2D SPD matrix, got shape {dense.shape}")
    n_rows, n_cols = dense.shape
    if n_rows == 0 or n_cols == 0:
        return dense
    fill_val = int(max_dist)
    zero_mask = dense == 0
    if node_ids is not None and n_rows == n_cols and len(node_ids) == n_rows:
        ids_arr = np.asarray(node_ids, dtype=np.int64)
        self_mask = ids_arr[:, None] == ids_arr[None, :]
        zero_mask = zero_mask & (~self_mask)
        dense[zero_mask] = fill_val
        dense[self_mask] = 0
        return dense
    if n_rows == n_cols:
        np.fill_diagonal(zero_mask, False)
    dense[zero_mask] = fill_val
    if n_rows == n_cols:
        np.fill_diagonal(dense, 0)
    return dense


def merge_inner_outer_graph(inner_graph, outer_graph, groups, outer_weight=1.0):
    inner_csr = _to_csr_adjacency(inner_graph)
    outer_csr = _to_csr_adjacency(outer_graph) * float(outer_weight)
    inner_size = inner_csr.shape[0]
    outer_size = outer_csr.shape[0]
    total_size = inner_size + outer_size

    inner_coo = inner_csr.tocoo()
    outer_coo = outer_csr.tocoo()

    rows = [inner_coo.row, outer_coo.row + inner_size]
    cols = [inner_coo.col, outer_coo.col + inner_size]
    vals = [inner_coo.data, outer_coo.data]

    link_rows = []
    link_cols = []
    for oi in range(outer_size):
        outer_node = oi + inner_size
        for ni in groups[oi]:
            link_rows.append(int(ni))
            link_cols.append(outer_node)
            link_rows.append(outer_node)
            link_cols.append(int(ni))

    if link_rows:
        rows.append(np.asarray(link_rows, dtype=np.int32))
        cols.append(np.asarray(link_cols, dtype=np.int32))
        vals.append(np.ones(len(link_rows), dtype=np.float64))

    merged = sp.coo_matrix(
        (
            np.concatenate(vals),
            (np.concatenate(rows), np.concatenate(cols)),
        ),
        shape=(total_size, total_size),
    ).tocsr()
    return merged


def generate_graph_codes(adj, output_dir, pe_dim=8, walk_length=8, max_dist=8):
    os.makedirs(output_dir, exist_ok=True)
    equiv_pe = compute_laplacian_pe(adj, pe_dim=pe_dim)
    rwse = compute_random_walk_se(adj, walk_length=walk_length)
    spd_bias = compute_spd_bias_matrix(adj, max_dist=max_dist, return_sparse=True)

    np.save(os.path.join(output_dir, "equiv_pe.npy"), equiv_pe)
    np.save(os.path.join(output_dir, "rwse.npy"), rwse)
    sp.save_npz(os.path.join(output_dir, "spd_bias.npz"), spd_bias)

    return {
        "equiv_pe": equiv_pe,
        "rwse": rwse,
        "spd_bias": spd_bias,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inner-graph-path", type=str, required=True)
    parser.add_argument("--outer-graph-path", type=str, required=True)
    parser.add_argument("--groups-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--pe-dim", type=int, default=8)
    parser.add_argument("--walk-length", type=int, default=8)
    parser.add_argument("--max-dist", type=int, default=8)
    parser.add_argument("--outer-weight", type=float, default=1.0)
    args = parser.parse_args()

    inner_graph = np.load(args.inner_graph_path)
    outer_graph = np.load(args.outer_graph_path)
    groups = np.load(args.groups_path, allow_pickle=True)
    merged_adj = merge_inner_outer_graph(
        inner_graph, outer_graph, groups, outer_weight=args.outer_weight
    )
    generate_graph_codes(
        merged_adj,
        output_dir=args.output_dir,
        pe_dim=args.pe_dim,
        walk_length=args.walk_length,
        max_dist=args.max_dist,
    )


if __name__ == "__main__":
    main()
