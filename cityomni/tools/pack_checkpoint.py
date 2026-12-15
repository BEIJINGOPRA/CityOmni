import argparse
import hashlib
import json
import os
import re
from typing import Any, Dict, Optional

import torch


def sha256_file(path: str, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _to_cpu(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


def _count_params(obj: Any) -> int:
    if torch.is_tensor(obj):
        return int(obj.numel())
    if isinstance(obj, dict):
        return sum(_count_params(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_count_params(v) for v in obj)
    return 0


def canonical_head_key(prefix: str, filename: str, subdir: Optional[str] = None) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    if subdir:
        seed_match = re.search(r'_s(\d+)$', stem)
        seed_str = seed_match.group(1) if seed_match else None
        core = stem[:seed_match.start()] if seed_match else stem
        norm_sub = subdir.replace('-', '_')

        pat_mode = re.compile(
            rf'^(?:{re.escape(prefix)}(?:_head)?_|head_)?(in_domain|zero_shot|in|zs)(?:_(.+))?$'
        )
        m = pat_mode.match(core)
        if m:
            mode_tag = m.group(1)
            mid_name = m.group(2)
            if (
                mid_name is None
                or mid_name in ('loo', 'head')
                or mid_name.replace('-', '_') == norm_sub
            ):
                target_name = subdir
            else:
                target_name = mid_name
            if seed_str is not None:
                return f'{prefix}_{mode_tag}_{target_name}_s{seed_str}'
            return f'{prefix}_{mode_tag}_{target_name}'

        pat_loo = re.compile(rf'^(?:{re.escape(prefix)}(?:_head)?_|head_)?loo$')
        if pat_loo.match(core):
            if seed_str is not None:
                return f'{prefix}_zero_shot_{subdir}_s{seed_str}'
            return f'{prefix}_zero_shot_{subdir}'

        if subdir in stem or norm_sub in stem.replace('-', '_'):
            return stem if stem.startswith(f'{prefix}_') else f'{prefix}_{stem}'
        base = stem[len(prefix) + 1:] if stem.startswith(f'{prefix}_') else stem
        return f'{prefix}_{subdir}_{base}'
    if stem.startswith(f'{prefix}_'):
        return stem
    return f'{prefix}_{stem}'


def collect_heads(directory: Optional[str], prefix: str) -> Dict[str, Any]:
    heads: Dict[str, Any] = {}
    if not directory:
        return heads
    if not os.path.isdir(directory):
        raise FileNotFoundError(f'heads directory not found: {directory}')
    valid_exts = ('.pt', '.pth', '.bin')
    for entry in sorted(os.listdir(directory)):
        full_path = os.path.join(directory, entry)
        if os.path.isfile(full_path) and entry.endswith(valid_exts):
            key = canonical_head_key(prefix, entry)
            loaded = torch.load(full_path, map_location='cpu', weights_only=False)
            heads[key] = _to_cpu(loaded)
        elif os.path.isdir(full_path):
            for sub_entry in sorted(os.listdir(full_path)):
                sub_path = os.path.join(full_path, sub_entry)
                if os.path.isfile(sub_path) and sub_entry.endswith(valid_exts):
                    key = canonical_head_key(prefix, sub_entry, subdir=entry)
                    loaded = torch.load(sub_path, map_location='cpu', weights_only=False)
                    heads[key] = _to_cpu(loaded)
    return heads


def pack_bundle(
    output_path: str,
    main_checkpoint: Optional[str] = None,
    flow_heads_dir: Optional[str] = None,
    traj_heads_dir: Optional[str] = None,
    poi_heads_dir: Optional[str] = None,
) -> Dict[str, Any]:
    main_state = None
    main_source = None
    if main_checkpoint:
        if not os.path.isfile(main_checkpoint):
            raise FileNotFoundError(f'main checkpoint not found: {main_checkpoint}')
        loaded_main = torch.load(main_checkpoint, map_location='cpu', weights_only=False)
        if isinstance(loaded_main, dict) and 'main' in loaded_main and 'meta' in loaded_main:
            loaded_main = loaded_main['main']
        main_state = _to_cpu(loaded_main)
        main_source = os.path.basename(main_checkpoint)

    flow_heads = collect_heads(flow_heads_dir, 'flow')
    traj_heads = collect_heads(traj_heads_dir, 'traj')
    poi_heads = collect_heads(poi_heads_dir, 'poi')

    param_counts = {
        'main': _count_params(main_state),
        'flow': _count_params(flow_heads),
        'trajectory': _count_params(traj_heads),
        'poi': _count_params(poi_heads),
    }
    param_counts['total'] = sum(param_counts.values())

    counts = {
        'flow': len(flow_heads),
        'trajectory': len(traj_heads),
        'poi': len(poi_heads),
        'total_heads': len(flow_heads) + len(traj_heads) + len(poi_heads),
    }

    bundle = {
        'main': main_state,
        'flow': flow_heads,
        'trajectory': traj_heads,
        'poi': poi_heads,
        'meta': {
            'format': 'cityomni_unified_v1',
            'has_main': main_state is not None,
            'main_source': main_source,
            'counts': counts,
            'keys': {
                'flow': sorted(flow_heads.keys()),
                'trajectory': sorted(traj_heads.keys()),
                'poi': sorted(poi_heads.keys()),
            },
            'param_counts': param_counts,
        },
    }

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(bundle, output_path)
    size_bytes = os.path.getsize(output_path)
    digest = sha256_file(output_path)

    return {
        'output': os.path.abspath(output_path),
        'size_bytes': int(size_bytes),
        'size_mb': round(size_bytes / (1024.0 * 1024.0), 3),
        'sha256': digest,
        'meta': bundle['meta'],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--main-checkpoint', type=str, default=None)
    parser.add_argument('--flow-heads-dir', type=str, default=None)
    parser.add_argument('--traj-heads-dir', type=str, default=None)
    parser.add_argument('--poi-heads-dir', type=str, default=None)
    parser.add_argument('--output', type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = pack_bundle(
        output_path=args.output,
        main_checkpoint=args.main_checkpoint,
        flow_heads_dir=args.flow_heads_dir,
        traj_heads_dir=args.traj_heads_dir,
        poi_heads_dir=args.poi_heads_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
