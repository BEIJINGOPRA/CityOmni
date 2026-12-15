import argparse
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from cityomni.eval.metrics import masked_mae, masked_mape, masked_rmse
from cityomni.train.train_flow_head import (
    DEFAULT_LAGS,
    FLOW_D_IN,
    HORIZON,
    FlowHead,
    FlowHeadNoBias,
    build_window_features,
    load_flow_dataset,
    split_flow_bounds,
)


class _LegacyFlowHead(torch.nn.Module):
    def __init__(
        self,
        d_in: int = 22,
        num_nodes: int = 1,
        hidden: int = 128,
        residual: bool = True,
    ):
        super().__init__()
        self.d_in = int(d_in)
        self.num_nodes = int(num_nodes)
        self.hidden = int(hidden)
        self.residual = bool(residual)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(self.d_in, self.hidden),
            torch.nn.GELU(),
            torch.nn.LayerNorm(self.hidden),
            torch.nn.Linear(self.hidden, self.hidden),
            torch.nn.GELU(),
            torch.nn.Linear(self.hidden, HORIZON),
        )
        self.node_bias = torch.nn.Embedding(self.num_nodes, HORIZON)
        torch.nn.init.zeros_(self.node_bias.weight)

    def forward(
        self,
        x: torch.Tensor,
        node_idx: torch.Tensor,
        last: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self.net(x) + self.node_bias(node_idx)
        if self.residual and last is not None:
            if last.dim() == out.dim() - 1:
                out = last.unsqueeze(-1) + out
            else:
                out = last + out
        return out


class _LegacyFlowHeadNoBias(torch.nn.Module):
    def __init__(
        self,
        d_in: int = 22,
        hidden: int = 128,
        residual: bool = True,
    ):
        super().__init__()
        self.d_in = int(d_in)
        self.hidden = int(hidden)
        self.residual = bool(residual)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(self.d_in, self.hidden),
            torch.nn.GELU(),
            torch.nn.LayerNorm(self.hidden),
            torch.nn.Linear(self.hidden, self.hidden),
            torch.nn.GELU(),
            torch.nn.Linear(self.hidden, HORIZON),
        )

    def forward(
        self,
        x: torch.Tensor,
        last: Optional[torch.Tensor] = None,
        node_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self.net(x)
        if self.residual and last is not None:
            if last.dim() == out.dim() - 1:
                out = last.unsqueeze(-1) + out
            else:
                out = last + out
        return out


def _extract_state_dict(obj: Any) -> Dict[str, torch.Tensor]:
    if isinstance(obj, dict):
        if 'state_dict' in obj and isinstance(obj['state_dict'], dict):
            return obj['state_dict']
        if 'model_state_dict' in obj and isinstance(obj['model_state_dict'], dict):
            return obj['model_state_dict']
    return obj


def _extract_checkpoint_meta(
    obj: Any,
    sd: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    meta = obj if isinstance(obj, dict) else {}
    is_legacy = ('net.0.weight' in sd) and ('in_proj.0.weight' not in sd)
    if is_legacy:
        inferred_d_in = int(sd['net.0.weight'].shape[1])
        inferred_hidden = int(sd['net.0.weight'].shape[0])
    elif 'in_proj.0.weight' in sd:
        inferred_d_in = int(sd['in_proj.0.weight'].shape[1])
        inferred_hidden = int(sd['in_proj.0.weight'].shape[0])
    else:
        inferred_d_in = int(FLOW_D_IN)
        inferred_hidden = 256
    d_in = int(meta['d_in']) if 'd_in' in meta and meta['d_in'] is not None else inferred_d_in
    hidden = int(meta['hidden']) if 'hidden' in meta and meta['hidden'] is not None else inferred_hidden
    disable_fourier = bool(meta.get('disable_fourier', False))
    disable_spatial = bool(meta.get('disable_spatial', False))
    residual = bool(meta.get('residual', True))
    return {
        'd_in': d_in,
        'hidden': hidden,
        'disable_fourier': disable_fourier,
        'disable_spatial': disable_spatial,
        'residual': residual,
        'legacy': is_legacy,
    }


def _select_bundle_entries(
    section: Dict[str, Any],
    mode: str,
    dataset_name: str,
    seeds: Optional[Sequence[int]] = None,
) -> List[Tuple[str, Any]]:
    mode_tags = ('in_domain', 'in') if mode == 'in_domain' else ('zero_shot', 'zs', 'loo')
    name_variants = list(dict.fromkeys([
        dataset_name,
        dataset_name.replace('-', '_'),
        dataset_name.replace('_', '-'),
    ]))
    if seeds:
        selected: List[Tuple[str, Any]] = []
        for seed in seeds:
            matched_key = None
            for tag in mode_tags:
                for nm in name_variants:
                    cand = f'flow_{tag}_{nm}_s{seed}'
                    if cand in section:
                        matched_key = cand
                        break
                if matched_key is not None:
                    break
            if matched_key is None:
                for tag in mode_tags:
                    cand = f'flow_{tag}_loo_s{seed}'
                    if cand in section:
                        matched_key = cand
                        break
            if matched_key is not None:
                selected.append((matched_key, section[matched_key]))
        if selected:
            return selected

    seeded_matches: List[Tuple[int, str, Any]] = []
    exact_matches: List[Tuple[str, Any]] = []
    for tag in mode_tags:
        for nm in name_variants:
            prefix = f'flow_{tag}_{nm}'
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
            prefix = f'flow_{tag}_loo'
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
        f'no matching flow checkpoints in bundle for mode={mode}, dataset={dataset_name}; '
        f'available={sorted(section.keys())}'
    )


def _load_flow_models(
    mode: str,
    device: str,
    default_num_nodes: int,
    checkpoints: Optional[Sequence[str]] = None,
    bundle_path: Optional[str] = None,
    dataset_name: Optional[str] = None,
    seeds: Optional[Sequence[int]] = None,
) -> Tuple[List[torch.nn.Module], List[str], List[Dict[str, Any]]]:
    raw_entries: List[Tuple[str, Any]] = []
    if checkpoints:
        for path in checkpoints:
            loaded = torch.load(path, map_location='cpu', weights_only=False)
            raw_entries.append((path, loaded))
    elif bundle_path:
        if not dataset_name:
            raise ValueError('--dataset-name is required when using --bundle')
        bundle = torch.load(bundle_path, map_location='cpu', weights_only=False)
        section = bundle.get('flow', {})
        raw_entries = _select_bundle_entries(section, mode, dataset_name, seeds=seeds)
    else:
        raise ValueError('either --checkpoints or --bundle must be provided')

    models: List[torch.nn.Module] = []
    sources: List[str] = []
    configs: List[Dict[str, Any]] = []
    for src, obj in raw_entries:
        sd = _extract_state_dict(obj)
        cfg = _extract_checkpoint_meta(obj, sd)
        d_in = int(cfg['d_in'])
        hidden = int(cfg['hidden'])
        residual = bool(cfg['residual'])
        is_legacy = bool(cfg['legacy'])
        if mode == 'zero_shot':
            if is_legacy:
                model: torch.nn.Module = _LegacyFlowHeadNoBias(
                    d_in=d_in,
                    hidden=hidden,
                    residual=residual,
                ).to(device)
            else:
                model = FlowHeadNoBias(
                    d_in=d_in,
                    hidden=hidden,
                    residual=residual,
                ).to(device)
        else:
            if 'node_bias.weight' in sd:
                num_nodes = int(sd['node_bias.weight'].shape[0])
            elif isinstance(obj, dict) and obj.get('num_nodes') is not None:
                num_nodes = int(obj['num_nodes'])
            else:
                num_nodes = int(default_num_nodes)
            if is_legacy:
                model = _LegacyFlowHead(
                    d_in=d_in,
                    num_nodes=num_nodes,
                    hidden=hidden,
                    residual=residual,
                ).to(device)
            else:
                model = FlowHead(
                    d_in=d_in,
                    num_nodes=num_nodes,
                    hidden=hidden,
                    residual=residual,
                ).to(device)
        model.load_state_dict(sd, strict=True)
        model.eval()
        models.append(model)
        sources.append(src)
        configs.append(cfg)
    return models, sources, configs


def _summarize_config_field(values: Sequence[Any]) -> Any:
    unique = list(dict.fromkeys(values))
    if len(unique) == 1:
        return unique[0]
    return list(values)


@torch.no_grad()
def evaluate_flow(
    data_dir: str,
    mode: str = 'in_domain',
    dataset_name: Optional[str] = None,
    checkpoints: Optional[Sequence[str]] = None,
    bundle_path: Optional[str] = None,
    seeds: Optional[Sequence[int]] = None,
    mean: Optional[float] = None,
    std: Optional[float] = None,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    gap_steps: int = 12,
    min_lag: int = 2016,
    time_chunk: int = 256,
    node_chunk: int = 512,
    disable_fourier: bool = False,
    disable_spatial: bool = False,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    ds = load_flow_dataset(data_dir, mean=mean, std=std)
    ds_name = dataset_name or ds['name']
    bounds = split_flow_bounds(
        ds['num_steps'],
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        gap_steps=gap_steps,
        min_lag=min_lag,
    )
    te0, te1 = int(bounds['test'][0]), int(bounds['test'][1])

    models, sources, configs = _load_flow_models(
        mode=mode,
        device=dev,
        default_num_nodes=int(ds['num_nodes']),
        checkpoints=checkpoints,
        bundle_path=bundle_path,
        dataset_name=ds_name,
        seeds=seeds,
    )

    feature_groups: Dict[Tuple[int, bool, bool], List[torch.nn.Module]] = {}
    eff_disable_fourier_list: List[bool] = []
    eff_disable_spatial_list: List[bool] = []
    for model, cfg in zip(models, configs):
        eff_df = bool(cfg['disable_fourier']) or bool(disable_fourier)
        eff_ds = bool(cfg['disable_spatial']) or bool(disable_spatial)
        eff_disable_fourier_list.append(eff_df)
        eff_disable_spatial_list.append(eff_ds)
        key = (int(cfg['d_in']), eff_df, eff_ds)
        feature_groups.setdefault(key, []).append(model)

    x = ds['x']
    sp_gt = ds['sp_gt']
    nbr_x = ds.get('nbr_x')
    mean_val = float(ds['mean'])
    std_val = float(ds['std'])
    num_nodes = int(ds['num_nodes'])
    zero_tol = max(1e-5, 1e-6 * (abs(mean_val) + abs(std_val)))
    num_models = len(models)

    h12_preds: List[np.ndarray] = []
    h12_trues: List[np.ndarray] = []
    avg_abs_sum = 0.0
    avg_sq_sum = 0.0
    avg_ape_sum = 0.0
    avg_cnt = 0

    for t0 in range(te0, te1, int(time_chunk)):
        t1 = min(t0 + int(time_chunk), te1)
        tt = np.arange(t0, t1, dtype=np.int64)
        t_len = len(tt)
        node_h12_preds: List[np.ndarray] = []
        node_h12_trues: List[np.ndarray] = []

        for n0 in range(0, num_nodes, int(node_chunk)):
            n1 = min(n0 + int(node_chunk), num_nodes)
            nn_arr = np.arange(n0, n1, dtype=np.int64)
            n_len = len(nn_arr)
            t_grid = np.repeat(tt, n_len)
            n_grid = np.tile(nn_arr, t_len)
            nb = torch.from_numpy(n_grid).to(dev) if mode == 'in_domain' else None

            pred_sum: Optional[torch.Tensor] = None
            for (d_in_key, key_df, key_ds), grp_models in feature_groups.items():
                feats, last_val = build_window_features(
                    x,
                    sp_gt,
                    t_grid,
                    n_grid,
                    lags=DEFAULT_LAGS,
                    nbr_x=nbr_x,
                    disable_fourier=key_df,
                    disable_spatial=key_ds,
                )
                if d_in_key < feats.shape[1]:
                    feats = feats[:, :d_in_key]
                xb = torch.from_numpy(feats).to(dev)
                lb = torch.from_numpy(last_val).to(dev)
                for m in grp_models:
                    out = m(xb, nb, lb) if mode == 'in_domain' else m(xb, lb)
                    pred_sum = out if pred_sum is None else (pred_sum + out)

            pred = (pred_sum / float(num_models)).cpu().numpy()

            fut_idx = t_grid[:, None] + np.arange(HORIZON, dtype=np.int64)[None, :]
            gt_all = x[fut_idx, n_grid[:, None]]

            raw_p_all = pred.astype(np.float64) * std_val + mean_val
            raw_y_all = gt_all.astype(np.float64) * std_val + mean_val
            valid_all = np.isfinite(raw_y_all) & np.isfinite(raw_p_all) & (np.abs(raw_y_all) > zero_tol)
            if np.any(valid_all):
                diff_all = raw_p_all[valid_all] - raw_y_all[valid_all]
                avg_abs_sum += float(np.sum(np.abs(diff_all)))
                avg_sq_sum += float(np.sum(diff_all ** 2))
                avg_ape_sum += float(np.sum(np.abs(diff_all) / np.abs(raw_y_all[valid_all])))
                avg_cnt += int(diff_all.size)

            node_h12_preds.append(pred[:, HORIZON - 1].reshape(t_len, n_len))
            node_h12_trues.append(gt_all[:, HORIZON - 1].reshape(t_len, n_len))

        h12_preds.append(np.concatenate(node_h12_preds, axis=1))
        h12_trues.append(np.concatenate(node_h12_trues, axis=1))

    pred_h12_all = np.concatenate(h12_preds, axis=0)
    true_h12_all = np.concatenate(h12_trues, axis=0)
    raw_p_h12 = pred_h12_all.astype(np.float64) * std_val + mean_val
    raw_y_h12 = true_h12_all.astype(np.float64) * std_val + mean_val
    h12_mae = masked_mae(raw_p_h12, raw_y_h12, null_val=0.0, eps=zero_tol)
    h12_rmse = masked_rmse(raw_p_h12, raw_y_h12, null_val=0.0, eps=zero_tol)
    h12_mape = masked_mape(raw_p_h12, raw_y_h12, null_val=0.0, eps=zero_tol)

    avg12_mae = (avg_abs_sum / avg_cnt) if avg_cnt > 0 else 0.0
    avg12_rmse = float(np.sqrt(avg_sq_sum / avg_cnt)) if avg_cnt > 0 else 0.0
    avg12_mape = (avg_ape_sum / avg_cnt) if avg_cnt > 0 else 0.0

    return {
        'dataset': ds_name,
        'mode': mode,
        'num_models': num_models,
        'd_in': _summarize_config_field([int(c['d_in']) for c in configs]),
        'hidden': _summarize_config_field([int(c['hidden']) for c in configs]),
        'disable_fourier': _summarize_config_field(eff_disable_fourier_list),
        'disable_spatial': _summarize_config_field(eff_disable_spatial_list),
        'sources': sources,
        'test_range': [int(te0), int(te1)],
        'num_steps': int(te1 - te0),
        'num_nodes': int(num_nodes),
        'mean': mean_val,
        'std': std_val,
        'h12_mae': float(h12_mae),
        'h12_rmse': float(h12_rmse),
        'h12_mape': float(h12_mape),
        'avg12_mae': float(avg12_mae),
        'avg12_rmse': float(avg12_rmse),
        'avg12_mape': float(avg12_mape),
        'count_avg12': int(avg_cnt),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=str, required=True)
    parser.add_argument('--dataset-name', type=str, default=None)
    parser.add_argument('--mode', type=str, choices=['in_domain', 'zero_shot'], default='in_domain')
    parser.add_argument('--checkpoints', type=str, nargs='+', default=None)
    parser.add_argument('--bundle', type=str, default=None)
    parser.add_argument('--seeds', type=int, nargs='+', default=None)
    parser.add_argument('--mean', type=float, default=None)
    parser.add_argument('--std', type=float, default=None)
    parser.add_argument('--train-ratio', type=float, default=0.6)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--gap-steps', type=int, default=12)
    parser.add_argument('--min-lag', type=int, default=2016)
    parser.add_argument('--time-chunk', type=int, default=256)
    parser.add_argument('--node-chunk', type=int, default=512)
    parser.add_argument('--disable-fourier', action='store_true')
    parser.add_argument('--disable-spatial', action='store_true')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--output-json', type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_flow(
        data_dir=args.data_dir,
        mode=args.mode,
        dataset_name=args.dataset_name,
        checkpoints=args.checkpoints,
        bundle_path=args.bundle,
        seeds=args.seeds,
        mean=args.mean,
        std=args.std,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        gap_steps=args.gap_steps,
        min_lag=args.min_lag,
        time_chunk=args.time_chunk,
        node_chunk=args.node_chunk,
        disable_fourier=args.disable_fourier,
        disable_spatial=args.disable_spatial,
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
