import numpy as np

EARTH_RADIUS_M = 6378137.0


def haversine_m(lon1, lat1, lon2, lat2):
    lon1_rad = np.radians(np.asarray(lon1, dtype=np.float64))
    lat1_rad = np.radians(np.asarray(lat1, dtype=np.float64))
    lon2_rad = np.radians(np.asarray(lon2, dtype=np.float64))
    lat2_rad = np.radians(np.asarray(lat2, dtype=np.float64))
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat * 0.5) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * (np.sin(dlon * 0.5) ** 2)
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def haversine_km(lon1, lat1, lon2, lat2):
    return haversine_m(lon1, lat1, lon2, lat2) / 1000.0


def _valid_mask(target, null_val=0.0, eps=1e-6):
    tgt = np.asarray(target, dtype=np.float64)
    if null_val is None or (isinstance(null_val, float) and np.isnan(null_val)):
        return np.isfinite(tgt)
    return np.isfinite(tgt) & (np.abs(tgt - float(null_val)) > eps)


def masked_mae(pred, target, null_val=0.0, eps=1e-6):
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f'shape mismatch: {p.shape} vs {t.shape}')
    valid = _valid_mask(t, null_val=null_val, eps=eps) & np.isfinite(p)
    if not np.any(valid):
        return 0.0
    return float(np.mean(np.abs(p[valid] - t[valid])))


def masked_rmse(pred, target, null_val=0.0, eps=1e-6):
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f'shape mismatch: {p.shape} vs {t.shape}')
    valid = _valid_mask(t, null_val=null_val, eps=eps) & np.isfinite(p)
    if not np.any(valid):
        return 0.0
    return float(np.sqrt(np.mean((p[valid] - t[valid]) ** 2)))


def masked_mape(pred, target, null_val=0.0, eps=1e-6):
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f'shape mismatch: {p.shape} vs {t.shape}')
    valid = _valid_mask(t, null_val=null_val, eps=eps) & np.isfinite(p) & (np.abs(t) > eps)
    if not np.any(valid):
        return 0.0
    return float(np.mean(np.abs(p[valid] - t[valid]) / np.abs(t[valid])))


def mae(pred, target):
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f'shape mismatch: {p.shape} vs {t.shape}')
    if p.size == 0:
        return 0.0
    return float(np.mean(np.abs(p - t)))


def mse(pred, target):
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f'shape mismatch: {p.shape} vs {t.shape}')
    if p.size == 0:
        return 0.0
    return float(np.mean((p - t) ** 2))


def rmse(pred, target):
    return float(np.sqrt(mse(pred, target)))


def smape(pred, target, eps=1e-6):
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f'shape mismatch: {p.shape} vs {t.shape}')
    denom = np.abs(p) + np.abs(t)
    valid = np.isfinite(p) & np.isfinite(t) & (denom > eps)
    if not np.any(valid):
        return 0.0
    return float(2.0 * np.mean(np.abs(p[valid] - t[valid]) / denom[valid]))


def compute_expected_rank(scores, target_idx):
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    idx = int(target_idx)
    if idx < 0 or idx >= len(arr) or not np.isfinite(arr[idx]):
        return float(len(arr))
    target_score = arr[idx]
    higher = int(np.sum(arr > target_score))
    equal = int(np.sum(arr == target_score)) - 1
    return float(higher) + 0.5 * float(max(equal, 0))


def compute_hit_at_k(scores, target_idx, ks=(1, 3, 5)):
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    idx = int(target_idx)
    if idx < 0 or idx >= len(arr) or not np.isfinite(arr[idx]):
        return {int(k): 0.0 for k in ks}
    target_score = arr[idx]
    higher = int(np.sum(arr > target_score))
    equal = int(np.sum(arr == target_score)) - 1
    tied = max(equal, 0) + 1
    result = {}
    for k in ks:
        kk = int(k)
        slots = min(max(kk - higher, 0), tied)
        result[kk] = float(slots) / float(tied)
    return result


def compute_loc_freq_jsd(pred_seqs, gt_seqs):
    pred_counts = {}
    gt_counts = {}
    for seq in pred_seqs:
        for item in seq:
            key = int(item)
            pred_counts[key] = pred_counts.get(key, 0) + 1
    for seq in gt_seqs:
        for item in seq:
            key = int(item)
            gt_counts[key] = gt_counts.get(key, 0) + 1
    vocab = sorted(set(pred_counts.keys()) | set(gt_counts.keys()))
    if not vocab:
        return 0.0
    p = np.array([pred_counts.get(v, 0) for v in vocab], dtype=np.float64)
    q = np.array([gt_counts.get(v, 0) for v in vocab], dtype=np.float64)
    p_sum = float(p.sum())
    q_sum = float(q.sum())
    p = p / p_sum if p_sum > 0.0 else np.full(len(vocab), 1.0 / len(vocab), dtype=np.float64)
    q = q / q_sum if q_sum > 0.0 else np.full(len(vocab), 1.0 / len(vocab), dtype=np.float64)
    m = 0.5 * (p + q)
    p_pos = p > 0.0
    q_pos = q > 0.0
    kl_pm = float(np.sum(p[p_pos] * np.log(p[p_pos] / m[p_pos]))) if np.any(p_pos) else 0.0
    kl_qm = float(np.sum(q[q_pos] * np.log(q[q_pos] / m[q_pos]))) if np.any(q_pos) else 0.0
    return float(0.5 * (kl_pm + kl_qm))


def _pairwise_haversine_km(coords_a, coords_b):
    a = np.asarray(coords_a, dtype=np.float64)
    b = np.asarray(coords_b, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if b.ndim == 1:
        b = b.reshape(1, -1)
    return haversine_km(a[:, None, 0], a[:, None, 1], b[None, :, 0], b[None, :, 1])


def compute_hausdorff_km(pred_coords, gt_coords):
    a = np.asarray(pred_coords, dtype=np.float64)
    b = np.asarray(gt_coords, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return 0.0
    dist_mat = _pairwise_haversine_km(a, b)
    d_ab = float(np.max(np.min(dist_mat, axis=1)))
    d_ba = float(np.max(np.min(dist_mat, axis=0)))
    return max(d_ab, d_ba)


def compute_dtw_km(pred_coords, gt_coords):
    a = np.asarray(pred_coords, dtype=np.float64)
    b = np.asarray(gt_coords, dtype=np.float64)
    n = len(a)
    m = len(b)
    if n == 0 or m == 0:
        return 0.0
    dist_mat = _pairwise_haversine_km(a, b)
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        row_prev = dp[i - 1]
        row_curr = dp[i]
        d_row = dist_mat[i - 1]
        for j in range(1, m + 1):
            best = row_prev[j]
            if row_curr[j - 1] < best:
                best = row_curr[j - 1]
            if row_prev[j - 1] < best:
                best = row_prev[j - 1]
            row_curr[j] = d_row[j - 1] + best
    return float(dp[n, m])


def edit_distance(seq_a, seq_b):
    n = len(seq_a)
    m = len(seq_b)
    dp = [[i + j for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m]


def lcs(seq_a, seq_b):
    n = len(seq_a)
    m = len(seq_b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if seq_a[i - 1] == seq_b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[n][m]


def sequence_f1(pred_seq, gt_seq):
    if len(pred_seq) == 0 or len(gt_seq) == 0:
        return 0.0
    common = lcs(pred_seq, gt_seq)
    if common == 0:
        return 0.0
    prec = float(common) / float(len(pred_seq))
    rec = float(common) / float(len(gt_seq))
    return float(2.0 * prec * rec / (prec + rec))
