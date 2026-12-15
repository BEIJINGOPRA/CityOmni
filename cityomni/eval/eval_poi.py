import argparse
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from cityomni.eval.metrics import compute_hit_at_k
from cityomni.train.train_poi_head import (
    POI_FEATURE_DIM,
    POIScorer,
    build_candidate_features,
    compute_train_stats,
    is_lonlat,
    load_poi_city,
    sample_negatives_excluding,
    slice_train_fraction,
)


def _extract_state_dict(obj: Any) -> Dict[str, torch.Tensor]:
    if isinstance(obj, dict):
        if 'state_dict' in obj and isinstance(obj['state_dict'], dict):
            return obj['state_dict']
        if 'model_state_dict' in obj and isinstance(obj['model_state_dict'], dict):
            return obj['model_state_dict']
    return obj


def _extract_feature_config(obj: Any) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        return {}
    cfg = obj.get('feature_config')
    out = dict(cfg) if isinstance(cfg, dict) else {}
    for key in ('disable_fourier', 'disable_category', 'data_fraction', 'use_popularity', 'feature_dim'):
        if key not in out and key in obj:
            out[key] = obj[key]
    return out


def _infer_model_dims(sd: Dict[str, torch.Tensor], obj: Any) -> Tuple[int, int]:
    if 'in_proj.0.weight' in sd:
        w = sd['in_proj.0.weight']
        return int(w.shape[1]), int(w.shape[0])
    if 'net.0.weight' in sd:
        w = sd['net.0.weight']
        return int(w.shape[1]), int(w.shape[0])
    if isinstance(obj, dict):
        d_in = int(obj.get('d_in', POI_FEATURE_DIM))
        hidden = int(obj.get('hidden', 128))
        return d_in, hidden
    return int(POI_FEATURE_DIM), 128


def _select_bundle_entries(
    section: Dict[str, Any],
    mode: str,
    city_name: str,
    seeds: Optional[Sequence[int]] = None,
) -> List[Tuple[str, Any]]:
    mode_tags = ('in_domain', 'in') if mode == 'in_domain' else ('zero_shot', 'zs')
    name_variants = list(dict.fromkeys([
        city_name,
        city_name.replace('-', '_'),
        city_name.replace('_', '-'),
    ]))
    if seeds:
        selected: List[Tuple[str, Any]] = []
        for seed in seeds:
            matched = None
            for tag in mode_tags:
                for nm in name_variants:
                    cand = f'poi_{tag}_{nm}_s{seed}'
                    if cand in section:
                        matched = cand
                        break
                if matched is not None:
                    break
            if matched is None:
                for tag in mode_tags:
                    cand = f'poi_{tag}_loo_s{seed}'
                    if cand in section:
                        matched = cand
                        break
            if matched is None:
                for tag in mode_tags:
                    cand = f'poi_head_{tag}_s{seed}'
                    if cand in section:
                        matched = cand
                        break
            if matched is not None:
                selected.append((matched, section[matched]))
        if selected:
            return selected

    seeded_matches: List[Tuple[int, str, Any]] = []
    exact_matches: List[Tuple[str, Any]] = []
    for tag in mode_tags:
        for nm in name_variants:
            prefix = f'poi_{tag}_{nm}'
            pat = re.compile(rf'^{re.escape(prefix)}_s(\d+)$')
            for key, val in section.items():
                m = pat.match(key)
                if m:
                    seeded_matches.append((int(m.group(1)), key, val))
                elif key == prefix:
                    exact_matches.append((key, val))
        if seeded_matches or exact_matches:
            break

    if not seeded_matches and not exact_matches:
        for tag in mode_tags:
            prefix = f'poi_{tag}_loo'
            pat = re.compile(rf'^{re.escape(prefix)}_s(\d+)$')
            for key, val in section.items():
                m = pat.match(key)
                if m:
                    seeded_matches.append((int(m.group(1)), key, val))
                elif key == prefix:
                    exact_matches.append((key, val))
            if seeded_matches or exact_matches:
                break

    if not seeded_matches and not exact_matches:
        for tag in mode_tags:
            prefix = f'poi_head_{tag}'
            pat = re.compile(rf'^{re.escape(prefix)}_s(\d+)$')
            for key, val in section.items():
                m = pat.match(key)
                if m:
                    seeded_matches.append((int(m.group(1)), key, val))
                elif key == prefix:
                    exact_matches.append((key, val))
            if seeded_matches or exact_matches:
                break

    if seeded_matches:
        seeded_matches.sort(key=lambda item: item[0])
        return [(k, v) for _, k, v in seeded_matches]
    if exact_matches:
        return exact_matches
    raise KeyError(
        f'no matching POI checkpoints in bundle for mode={mode}, city={city_name}; '
        f'available={sorted(section.keys())}'
    )


def _load_poi_models(
    mode: str,
    device: str,
    checkpoints: Optional[Sequence[str]] = None,
    bundle_path: Optional[str] = None,
    city_name: Optional[str] = None,
    seeds: Optional[Sequence[int]] = None,
) -> Tuple[List[torch.nn.Module], List[str], Dict[str, Any]]:
    raw_entries: List[Tuple[str, Any]] = []
    if checkpoints:
        for path in checkpoints:
            raw_entries.append((path, torch.load(path, map_location='cpu', weights_only=False)))
    elif bundle_path:
        if not city_name:
            raise ValueError('--city-name is required when using --bundle')
        bundle = torch.load(bundle_path, map_location='cpu', weights_only=False)
        section = bundle.get('poi', {})
        raw_entries = _select_bundle_entries(section, mode, city_name, seeds=seeds)
    else:
        raise ValueError('either --checkpoints or --bundle must be provided')

    models: List[torch.nn.Module] = []
    sources: List[str] = []
    merged_cfg: Dict[str, Any] = {}
    for src, obj in raw_entries:
        sd = _extract_state_dict(obj)
        cfg = _extract_feature_config(obj)
        for key in ('disable_fourier', 'disable_category', 'data_fraction'):
            if key in cfg:
                if key in merged_cfg and merged_cfg[key] != cfg[key]:
                    raise ValueError(
                        f'conflicting checkpoint feature_config for {key}: '
                        f'{merged_cfg[key]} vs {cfg[key]} in {src}'
                    )
                merged_cfg[key] = cfg[key]
        d_in, hidden = _infer_model_dims(sd, obj)
        model = POIScorer(d_in=d_in, hidden=hidden).to(device)
        model.load_state_dict(sd, strict=True)
        model.eval()
        models.append(model)
        sources.append(src)
    return models, sources, merged_cfg


@torch.no_grad()
def evaluate_poi(
    city_dir: str,
    mode: str = 'in_domain',
    checkpoints: Optional[Sequence[str]] = None,
    bundle_path: Optional[str] = None,
    city_name: Optional[str] = None,
    seeds: Optional[Sequence[int]] = None,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    data_fraction: Optional[float] = None,
    disable_fourier: Optional[bool] = None,
    disable_category: Optional[bool] = None,
    window: int = 0,
    max_rows: int = 0,
    stats_seed: int = 42,
    eval_candidates: int = 100,
    eval_seed: int = 42,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    eval_cands_int = int(eval_candidates)
    if eval_cands_int < 0 or eval_cands_int == 1:
        raise ValueError(f'eval_candidates must be 0 or > 1, got {eval_cands_int}')
    dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    city_data = load_poi_city(city_dir, train_ratio=train_ratio, val_ratio=val_ratio)
    cname = city_name or city_data['name']
    models, sources, ckpt_cfg = _load_poi_models(
        mode=mode,
        device=dev,
        checkpoints=checkpoints,
        bundle_path=bundle_path,
        city_name=cname,
        seeds=seeds,
    )

    eff_disable_fourier = (
        bool(disable_fourier)
        if disable_fourier is not None
        else bool(ckpt_cfg.get('disable_fourier', False))
    )
    eff_disable_category = (
        bool(disable_category)
        if disable_category is not None
        else bool(ckpt_cfg.get('disable_category', False))
    )
    eff_data_fraction = (
        float(data_fraction)
        if data_fraction is not None
        else float(ckpt_cfg.get('data_fraction', 1.0))
    )
    if eff_data_fraction <= 0.0 or eff_data_fraction > 1.0:
        raise ValueError(f'data_fraction must be in (0, 1], got {eff_data_fraction}')

    use_popularity = mode == 'in_domain'
    if use_popularity and eff_data_fraction < 1.0:
        city_data = slice_train_fraction(city_data, data_fraction=eff_data_fraction)

    stats = compute_train_stats(
        city_data,
        use_popularity=use_popularity,
        seed=stats_seed,
    )

    coords = city_data['coords']
    geo_feats = city_data.get('geo_feats')
    geo_flag = bool(city_data.get('is_geo', is_lonlat(coords)))
    vocab = np.asarray(city_data['vocab'], dtype=np.int64)
    vocab_to_idx = {int(v): idx for idx, v in enumerate(vocab)}

    test_seqs = city_data['test']
    if max_rows > 0:
        test_seqs = test_seqs[:int(max_rows)]

    eval_rng = np.random.default_rng(int(eval_seed))
    use_sampled_eval = 1 < eval_cands_int < len(vocab)

    hit1_sum = 0.0
    hit5_sum = 0.0
    valid_rows = 0
    skipped_rows = 0

    for seq in test_seqs:
        arr = np.asarray(seq, dtype=np.int64)
        if len(arr) < 2:
            skipped_rows += 1
            continue
        hist = arr[:-1][-int(window):] if window > 0 else arr[:-1]
        if len(hist) == 0:
            skipped_rows += 1
            continue
        target = int(arr[-1])
        target_idx = vocab_to_idx.get(target)
        if target_idx is None:
            skipped_rows += 1
            continue

        if use_sampled_eval:
            eval_negs = sample_negatives_excluding(vocab, target, eval_cands_int - 1, eval_rng)
            cands = np.concatenate([np.array([target], dtype=np.int64), eval_negs])
            cand_target_idx = 0
        else:
            cands = vocab
            cand_target_idx = target_idx

        feats = build_candidate_features(
            hist,
            cands,
            coords,
            geo_flag,
            stats,
            geo_feats=geo_feats,
            disable_fourier=eff_disable_fourier,
            disable_category=eff_disable_category,
        )
        xb = torch.from_numpy(feats).to(dev)
        logits = torch.stack([m(xb).reshape(-1) for m in models], dim=0).mean(dim=0).cpu().numpy()
        hits = compute_hit_at_k(logits, cand_target_idx, ks=(1, 5))
        hit1_sum += hits[1]
        hit5_sum += hits[5]
        valid_rows += 1

    hit1 = (100.0 * hit1_sum / valid_rows) if valid_rows > 0 else 0.0
    hit5 = (100.0 * hit5_sum / valid_rows) if valid_rows > 0 else 0.0

    return {
        'city': cname,
        'mode': mode,
        'use_popularity': bool(use_popularity),
        'feature_dim': int(POI_FEATURE_DIM),
        'disable_fourier': bool(eff_disable_fourier),
        'disable_category': bool(eff_disable_category),
        'data_fraction': float(eff_data_fraction),
        'eval_candidates': int(eval_cands_int),
        'eval_seed': int(eval_seed),
        'has_geo_feats': geo_feats is not None,
        'is_geo': bool(geo_flag),
        'scale': float(stats['scale']),
        'vocab_size': int(len(vocab)),
        'num_models': len(models),
        'sources': sources,
        'valid_rows': int(valid_rows),
        'skipped_rows': int(skipped_rows),
        'total_test_rows': int(len(test_seqs)),
        'hit1': float(hit1),
        'hit5': float(hit5),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=['in_domain', 'zero_shot'], default='in_domain')
    parser.add_argument('--city-dir', type=str, required=True)
    parser.add_argument('--checkpoints', type=str, nargs='+', default=None)
    parser.add_argument('--bundle', type=str, default=None)
    parser.add_argument('--city-name', type=str, default=None)
    parser.add_argument('--seeds', type=int, nargs='+', default=None)
    parser.add_argument('--train-ratio', type=float, default=0.6)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--data-fraction', type=float, default=None)
    parser.add_argument('--disable-fourier', action='store_true', default=None)
    parser.add_argument('--disable-category', action='store_true', default=None)
    parser.add_argument('--window', type=int, default=0)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--stats-seed', type=int, default=42)
    parser.add_argument('--eval-candidates', type=int, default=100)
    parser.add_argument('--eval-seed', type=int, default=42)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--output-json', type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_poi(
        city_dir=args.city_dir,
        mode=args.mode,
        checkpoints=args.checkpoints,
        bundle_path=args.bundle,
        city_name=args.city_name,
        seeds=args.seeds,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        data_fraction=args.data_fraction,
        disable_fourier=args.disable_fourier,
        disable_category=args.disable_category,
        window=args.window,
        max_rows=args.max_rows,
        stats_seed=args.stats_seed,
        eval_candidates=args.eval_candidates,
        eval_seed=args.eval_seed,
        device=args.device,
    )
    text = json.dumps(result, indent=2)
    print(text)
    if args.output_json:
        out_dir = os.path.dirname(os.path.abspath(args.output_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output_json, 'w', encoding='utf-8') as handle:
            handle.write(text + '\n')


if __name__ == '__main__':
    main()
