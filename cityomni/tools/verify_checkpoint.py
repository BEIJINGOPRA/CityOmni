import argparse
import hashlib
import json
import os
import sys
from typing import Any, Dict, List

import torch


def _sha256_file(path: str, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _inspect_tensors(obj: Any, prefix: str = '') -> Dict[str, Any]:
    stats: Dict[str, Any] = {
        'num_tensors': 0,
        'num_params': 0,
        'dtypes': {},
        'nan_tensors': [],
        'inf_tensors': [],
        'empty_tensors': 0,
    }

    def visit(item: Any, path: str) -> None:
        if torch.is_tensor(item):
            stats['num_tensors'] += 1
            numel = int(item.numel())
            stats['num_params'] += numel
            dtype_name = str(item.dtype)
            stats['dtypes'][dtype_name] = stats['dtypes'].get(dtype_name, 0) + 1
            if numel == 0:
                stats['empty_tensors'] += 1
                return
            if item.is_floating_point() or item.is_complex():
                if bool(torch.isnan(item).any().item()):
                    stats['nan_tensors'].append(path or '<tensor>')
                if bool(torch.isinf(item).any().item()):
                    stats['inf_tensors'].append(path or '<tensor>')
        elif isinstance(item, dict):
            for key, val in item.items():
                child = f'{path}.{key}' if path else str(key)
                visit(val, child)
        elif isinstance(item, (list, tuple)):
            for idx, val in enumerate(item):
                child = f'{path}[{idx}]'
                visit(val, child)

    visit(obj, prefix)
    stats['finite'] = len(stats['nan_tensors']) == 0 and len(stats['inf_tensors']) == 0
    return stats


def _detect_format(obj: Any) -> str:
    if not isinstance(obj, dict):
        return 'unknown'
    bundle_keys = {'main', 'flow', 'trajectory', 'poi'}
    present = bundle_keys.intersection(obj.keys())
    if 'meta' in obj and len(present) >= 1:
        return 'unified_bundle'
    if len(present) >= 2:
        return 'unified_bundle'
    if 'state_dict' in obj or 'model_state_dict' in obj:
        return 'standalone_wrapped'
    if obj and all(torch.is_tensor(v) for v in obj.values()):
        return 'standalone_state_dict'
    return 'generic_dict'


def verify_checkpoint(checkpoint_path: str) -> Dict[str, Any]:
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f'checkpoint not found: {checkpoint_path}')

    size_bytes = os.path.getsize(checkpoint_path)
    digest = _sha256_file(checkpoint_path)
    obj = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    ckpt_format = _detect_format(obj)
    errors: List[str] = []
    sections: Dict[str, Any] = {}
    all_nan: List[str] = []
    all_inf: List[str] = []
    total_tensors = 0
    total_params = 0

    if ckpt_format == 'unified_bundle':
        if not isinstance(obj.get('meta'), dict):
            errors.append('missing or invalid meta dict')
        for sec in ('main', 'flow', 'trajectory', 'poi'):
            if sec not in obj:
                errors.append(f'missing section: {sec}')
                continue
            val = obj[sec]
            if sec == 'main':
                if val is None:
                    sections['main'] = {
                        'present': False,
                        'num_tensors': 0,
                        'num_params': 0,
                        'finite': True,
                    }
                else:
                    sec_stats = _inspect_tensors(val, prefix='main')
                    sections['main'] = {
                        'present': True,
                        'num_tensors': sec_stats['num_tensors'],
                        'num_params': sec_stats['num_params'],
                        'dtypes': sec_stats['dtypes'],
                        'finite': sec_stats['finite'],
                    }
                    total_tensors += sec_stats['num_tensors']
                    total_params += sec_stats['num_params']
                    all_nan.extend(sec_stats['nan_tensors'])
                    all_inf.extend(sec_stats['inf_tensors'])
            else:
                if not isinstance(val, dict):
                    errors.append(f'section {sec} must be a dict')
                    continue
                head_summaries: Dict[str, Any] = {}
                sec_tensors = 0
                sec_params = 0
                sec_finite = True
                for head_name, head_obj in sorted(val.items()):
                    h_stats = _inspect_tensors(head_obj, prefix=f'{sec}.{head_name}')
                    head_summaries[head_name] = {
                        'num_tensors': h_stats['num_tensors'],
                        'num_params': h_stats['num_params'],
                        'finite': h_stats['finite'],
                    }
                    sec_tensors += h_stats['num_tensors']
                    sec_params += h_stats['num_params']
                    sec_finite = sec_finite and h_stats['finite']
                    all_nan.extend(h_stats['nan_tensors'])
                    all_inf.extend(h_stats['inf_tensors'])
                sections[sec] = {
                    'count': len(val),
                    'num_tensors': sec_tensors,
                    'num_params': sec_params,
                    'finite': sec_finite,
                    'heads': head_summaries,
                }
                total_tensors += sec_tensors
                total_params += sec_params
        meta = obj.get('meta')
        if isinstance(meta, dict) and isinstance(meta.get('counts'), dict):
            for sec in ('flow', 'trajectory', 'poi'):
                expected = meta['counts'].get(sec)
                actual = sections.get(sec, {}).get('count')
                if expected is not None and actual is not None and int(expected) != int(actual):
                    errors.append(f'meta count mismatch for {sec}: expected {expected}, found {actual}')
    elif ckpt_format in ('standalone_state_dict', 'standalone_wrapped', 'generic_dict'):
        target = obj
        sec_name = 'state_dict'
        if ckpt_format == 'standalone_wrapped':
            sd = obj.get('state_dict')
            target = sd if sd is not None else obj.get('model_state_dict')
        sec_stats = _inspect_tensors(target, prefix=sec_name)
        sections[sec_name] = {
            'num_tensors': sec_stats['num_tensors'],
            'num_params': sec_stats['num_params'],
            'dtypes': sec_stats['dtypes'],
            'finite': sec_stats['finite'],
        }
        total_tensors = sec_stats['num_tensors']
        total_params = sec_stats['num_params']
        all_nan.extend(sec_stats['nan_tensors'])
        all_inf.extend(sec_stats['inf_tensors'])
    else:
        errors.append(f'unsupported checkpoint object type: {type(obj).__name__}')

    if total_tensors == 0:
        errors.append('checkpoint contains zero tensors')
    if all_nan:
        errors.append(f'found {len(all_nan)} tensors containing NaN')
    if all_inf:
        errors.append(f'found {len(all_inf)} tensors containing Inf')

    return {
        'checkpoint': os.path.abspath(checkpoint_path),
        'format': ckpt_format,
        'valid': len(errors) == 0,
        'size_bytes': int(size_bytes),
        'size_mb': round(size_bytes / (1024.0 * 1024.0), 3),
        'sha256': digest,
        'total_tensors': int(total_tensors),
        'total_params': int(total_params),
        'nan_count': len(all_nan),
        'inf_count': len(all_inf),
        'nan_tensors': all_nan,
        'inf_tensors': all_inf,
        'sections': sections,
        'errors': errors,
    }


inspect_checkpoint = verify_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--output-json', type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = verify_checkpoint(args.checkpoint)
    text = json.dumps(report, indent=2)
    print(text)
    if args.output_json:
        out_dir = os.path.dirname(os.path.abspath(args.output_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output_json, 'w', encoding='utf-8') as handle:
            handle.write(text + '\n')
    if not report['valid']:
        sys.exit(1)


if __name__ == '__main__':
    main()
