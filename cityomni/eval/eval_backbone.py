import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from swift.llm import get_model_tokenizer, get_template
from swift.llm.template.template_inputs import StdTemplateInputs
from swift.tuners import LoraConfig, Swift
from swift.utils import seed_everything

from cityomni.data.st_dataset import (
    STDataPreprocessor,
    compute_split_bounds,
    register_st_dataset,
)
from cityomni.eval.metrics import compute_hit_at_k
from cityomni.model.backbone.st_omni_backbone import (
    ST_Omni_Config,
    ST_Omni_Model,
    get_model_tokenizer_st_omni,
)
from cityomni.model.template.pretrain_template import (
    ST_StdTemplateInputs,
    register_pretrain_template,
)

SPECIAL_TOKENS = [
    '<|ST_Start|>',
    '<|ST_End|>',
    '<|ST_pad|>',
    '<|ST_Gen|>',
    '<|sp_mask|>',
    '<|flow_mask_start|>',
    '<|flow_mask_end|>',
    '<|time_mask_start|>',
    '<|time_mask_end|>',
    '<|Traj_Gen|>',
    '<|POI_Gen|>',
]

NON_LORA_MODULES = (
    'st_tokenizer',
    'omni_decoder',
    'static_feature_projection',
    'st_to_llm',
    'direct_st_proj',
    'direct_norm',
    'direct_query_pos',
    'direct_st_head',
    'direct_temporal_head',
    'direct_flow_head',
    'direct_sp_query',
    'direct_sp_key',
)


def _extract_backbone_state_dict(obj: Any) -> Dict[str, torch.Tensor]:
    cur = obj
    while isinstance(cur, dict):
        if 'main' in cur and isinstance(cur['main'], dict):
            cur = cur['main']
        elif 'state_dict' in cur and isinstance(cur['state_dict'], dict):
            cur = cur['state_dict']
        elif 'model_state_dict' in cur and isinstance(cur['model_state_dict'], dict):
            cur = cur['model_state_dict']
        else:
            break
    return cur


def _extract_checkpoint_metadata(obj: Any) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        return {}
    merged: Dict[str, Any] = {}
    for key in ('meta', 'model_config', 'config'):
        val = obj.get(key)
        if isinstance(val, dict):
            merged.update(val)
    main_obj = obj.get('main')
    if isinstance(main_obj, dict):
        for key in ('meta', 'model_config', 'config'):
            val = main_obj.get(key)
            if isinstance(val, dict):
                merged.update(val)
    return merged


def _infer_num_layers(sd: Dict[str, torch.Tensor], marker: str) -> Optional[int]:
    max_idx = -1
    for key in sd.keys():
        if marker in key:
            tail = key.split(marker, 1)[1]
            head = tail.split('.', 1)[0]
            if head.isdigit():
                max_idx = max(max_idx, int(head))
    return (max_idx + 1) if max_idx >= 0 else None


def _resolve_bool_flag(
    explicit: Optional[bool],
    meta: Dict[str, Any],
    key: str,
    inferred: Optional[bool] = None,
) -> bool:
    if explicit is not None:
        return bool(explicit)
    if key in meta and meta[key] is not None:
        return bool(meta[key])
    if inferred is not None:
        return bool(inferred)
    return False


def _resolve_int_flag(
    explicit: Optional[int],
    meta: Dict[str, Any],
    keys: Sequence[str],
    inferred: Optional[int] = None,
) -> Optional[int]:
    if explicit is not None:
        return int(explicit)
    for key in keys:
        if key in meta and meta[key] is not None:
            return int(meta[key])
    if inferred is not None:
        return int(inferred)
    return None


def _infer_lora_rank(sd: Dict[str, torch.Tensor], default_r: int) -> int:
    for key, val in sd.items():
        if 'lora_A' in key and torch.is_tensor(val) and val.ndim == 2:
            return int(val.shape[0])
    return int(default_r)


def _get_lora_target_modules(model: torch.nn.Module) -> List[str]:
    base = model
    if hasattr(base, 'base_model') and hasattr(base.base_model, 'model'):
        base = base.base_model.model
    llm = getattr(base, 'model', None)
    if llm is None:
        return []
    excluded = NON_LORA_MODULES + ('embed_tokens', 'lm_head')
    targets: List[str] = []
    for sub_name, module in llm.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        full_name = f'model.{sub_name}' if sub_name else 'model'
        if any(key in full_name for key in excluded):
            continue
        targets.append(full_name)
    return sorted(targets)


def _load_flow_stats(
    data_dir: str,
    mean_override: Optional[float],
    std_override: Optional[float],
) -> Tuple[float, float]:
    meta: Dict[str, Any] = {}
    meta_path = os.path.join(data_dir, 'meta.json')
    if os.path.isfile(meta_path):
        with open(meta_path, 'r', encoding='utf-8') as handle:
            meta = json.load(handle)

    npz_mean: Optional[float] = None
    npz_std: Optional[float] = None
    if 'mean' not in meta or 'std' not in meta:
        npz_path = os.path.join(data_dir, 'data.npz')
        if os.path.isfile(npz_path):
            with np.load(npz_path, allow_pickle=True) as z:
                if 'mean' in z:
                    npz_mean = float(np.asarray(z['mean']).reshape(-1)[0])
                if 'std' in z:
                    npz_std = float(np.asarray(z['std']).reshape(-1)[0])

    if mean_override is not None:
        mean_val = float(mean_override)
    elif 'mean' in meta:
        mean_val = float(meta['mean'])
    elif npz_mean is not None:
        mean_val = npz_mean
    else:
        mean_val = 0.0

    if std_override is not None:
        std_val = float(std_override)
    elif 'std' in meta:
        std_val = float(meta['std'])
    elif npz_std is not None:
        std_val = npz_std
    else:
        std_val = 1.0

    return mean_val, std_val


def _move_batch_to_device(batch: Dict[str, Any], device: str) -> Dict[str, Any]:
    moved = dict(batch)
    for key, val in list(moved.items()):
        if torch.is_tensor(val):
            moved[key] = val.to(device)
    if isinstance(moved.get('data_location'), dict):
        moved['data_location'] = {
            k: (
                tuple(x.to(device) if torch.is_tensor(x) else x for x in v)
                if v is not None
                else None
            )
            for k, v in moved['data_location'].items()
        }
    return moved


def _valid_graph_ids(prep: STDataPreprocessor, row: pd.Series) -> np.ndarray:
    gids_raw = np.asarray(row['graph_ids'], dtype=np.int64)
    n_nodes = min(
        len(prep.sp_gt),
        len(prep.coords),
        len(prep.geo_features),
        len(prep.structure_features),
    )
    if prep.flow is not None:
        n_nodes = min(n_nodes, int(prep.flow.shape[1]))
    if prep.spd_csr is not None:
        n_nodes = min(n_nodes, int(prep.spd_csr.shape[0]), int(prep.spd_csr.shape[1]))
    valid_mask = (gids_raw >= 0) & (gids_raw < n_nodes)
    return gids_raw[valid_mask]


@torch.no_grad()
def evaluate_backbone(
    model_path: str,
    checkpoint: Optional[str],
    data_dir: str,
    data_type: str = 'flow',
    split: str = 'test',
    pre_split: bool = False,
    use_instruction: bool = False,
    max_samples: int = 1000,
    batch_size: int = 8,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    gap_steps: int = 12,
    max_nodes: int = 512,
    eval_middle: bool = False,
    eval_centers: bool = False,
    output_type: str = '',
    mean: Optional[float] = None,
    std: Optional[float] = None,
    lora_r: int = 8,
    lora_alpha: int = 32,
    topk: Sequence[int] = (1, 5, 10),
    device: Optional[str] = None,
    seed: int = 42,
    disable_fourier: Optional[bool] = None,
    disable_category: Optional[bool] = None,
    disable_st_tokenizer: Optional[bool] = None,
    disable_generator: Optional[bool] = None,
    st_layers: Optional[int] = None,
    head_layers: Optional[int] = None,
) -> Dict[str, Any]:
    _ = (ST_Omni_Config, ST_Omni_Model, get_model_tokenizer_st_omni, register_st_dataset)
    torch.backends.mha.set_fastpath_enabled(False)
    seed_everything(int(seed))
    dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    sd: Optional[Dict[str, torch.Tensor]] = None
    ckpt_meta: Dict[str, Any] = {}
    if checkpoint:
        raw_ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
        ckpt_meta = _extract_checkpoint_metadata(raw_ckpt)
        sd = _extract_backbone_state_dict(raw_ckpt)

    inferred_disable_st_tok = (
        any('direct_st_proj' in k for k in sd.keys()) if sd is not None else None
    )
    inferred_disable_gen = (
        any('direct_st_head' in k for k in sd.keys()) if sd is not None else None
    )
    inferred_st_layers = (
        _infer_num_layers(sd, 'st_tokenizer.layers.') if sd is not None else None
    )
    inferred_head_layers = (
        _infer_num_layers(sd, 'omni_decoder.decoder.layers.') if sd is not None else None
    )

    eff_disable_fourier = _resolve_bool_flag(disable_fourier, ckpt_meta, 'disable_fourier')
    eff_disable_category = _resolve_bool_flag(
        disable_category, ckpt_meta, 'disable_category'
    )
    eff_disable_st_tokenizer = _resolve_bool_flag(
        disable_st_tokenizer,
        ckpt_meta,
        'disable_st_tokenizer',
        inferred=inferred_disable_st_tok,
    )
    eff_disable_generator = _resolve_bool_flag(
        disable_generator,
        ckpt_meta,
        'disable_generator',
        inferred=inferred_disable_gen,
    )
    eff_st_layers = _resolve_int_flag(
        st_layers,
        ckpt_meta,
        ('tokenizer_num_layers', 'st_layers'),
        inferred=inferred_st_layers,
    )
    eff_head_layers = _resolve_int_flag(
        head_layers,
        ckpt_meta,
        ('decoder_num_layers', 'head_layers'),
        inferred=inferred_head_layers,
    )

    model_extra_kwargs: Dict[str, Any] = {
        'disable_fourier': eff_disable_fourier,
        'disable_category': eff_disable_category,
        'disable_st_tokenizer': eff_disable_st_tokenizer,
        'disable_generator': eff_disable_generator,
    }
    if eff_st_layers is not None:
        model_extra_kwargs['tokenizer_num_layers'] = eff_st_layers
    if eff_head_layers is not None:
        model_extra_kwargs['decoder_num_layers'] = eff_head_layers

    model, processor = get_model_tokenizer(
        model_path,
        model_type='st-omni-qwen',
        new_special_tokens=SPECIAL_TOKENS,
        attn_impl='eager',
        **model_extra_kwargs,
    )
    processor.add_special_tokens({'additional_special_tokens': SPECIAL_TOKENS})
    token_ids = [processor.convert_tokens_to_ids(tok) for tok in SPECIAL_TOKENS]
    token2ids = {tok: tid for tok, tid in zip(SPECIAL_TOKENS, token_ids)}
    embed_rows = model.get_input_embeddings().weight.shape[0]
    if max(token_ids) >= embed_rows:
        model.resize_token_embeddings(len(processor))

    resolved_st_layers = int(model.config.graph_config.num_layers)
    resolved_head_layers = int(model.config.decoder_config.num_layers)

    register_pretrain_template(
        template_type='st_omni_template',
        use_instruction=bool(use_instruction),
        exist_ok=True,
    )
    template = get_template(
        'st_omni_template',
        processor,
        default_system=None,
        max_length=512,
        remove_unused_columns=False,
    )
    template.use_instruction = bool(use_instruction)
    template.static_feature_dim = int(getattr(model.config, 'static_feature_dim', 134))
    template.set_mode('train')
    if template.use_model:
        template.model = model
    template.set_special_token_ids(token2ids)

    missing_keys: List[str] = []
    unexpected_keys: List[str] = []
    lora_applied = False
    if sd is not None:
        has_lora = any('lora_' in k for k in sd.keys())
        if has_lora:
            eff_r = _infer_lora_rank(sd, default_r=lora_r)
            target_modules = _get_lora_target_modules(model)
            model = Swift.prepare_model(
                model,
                LoraConfig(
                    task_type='CAUSAL_LM',
                    r=eff_r,
                    lora_alpha=int(lora_alpha),
                    target_modules=target_modules,
                ),
            )
            lora_applied = True
        missing_keys, unexpected_keys = model.load_state_dict(sd, strict=False)

    model.to(dev)
    model.eval()

    prep = STDataPreprocessor(
        dir_path=data_dir,
        data_type=data_type,
        eval_mode=True,
        eval_middle=bool(eval_middle),
        eval_centers=bool(eval_centers),
        max_nodes=int(max_nodes),
        split=split,
        train_ratio=float(train_ratio),
        val_ratio=float(val_ratio),
        gap_steps=int(gap_steps),
        pre_split=bool(pre_split),
    )

    parquet_path = os.path.join(data_dir, 'data.parquet')
    df = pd.read_parquet(parquet_path)
    start_idx, end_idx = compute_split_bounds(
        total_rows=len(df),
        split=split,
        train_ratio=float(train_ratio),
        val_ratio=float(val_ratio),
        gap_steps=int(gap_steps),
        pre_split=bool(pre_split),
    )
    split_df = df.iloc[start_idx:end_idx]
    if max_samples > 0:
        split_df = split_df.iloc[:int(max_samples)]

    mean_val, std_val = _load_flow_stats(data_dir, mean, std)
    zero_tol = max(1e-5, 1e-6 * (abs(mean_val) + abs(std_val)))
    topk_list = [int(k) for k in topk]

    sp_abs_sum = 0.0
    sp_sq_sum = 0.0
    sp_elem_cnt = 0
    sp_euclid_sum = 0.0
    sp_pos_cnt = 0

    flow_h12_abs = 0.0
    flow_h12_sq = 0.0
    flow_h12_ape = 0.0
    flow_h12_cnt = 0
    flow_avg_abs = 0.0
    flow_avg_sq = 0.0
    flow_avg_ape = 0.0
    flow_avg_cnt = 0

    coord_hit_sums = {k: 0.0 for k in topk_list}
    cand_cnt = 0
    ptr_hit_sums = {k: 0.0 for k in topk_list}
    ptr_cnt = 0

    evaluated_samples = 0
    skipped_samples = 0
    buffer: List[Dict[str, Any]] = []
    meta_buffer: List[Dict[str, Any]] = []

    def flush_batch() -> None:
        nonlocal sp_abs_sum, sp_sq_sum, sp_elem_cnt, sp_euclid_sum, sp_pos_cnt
        nonlocal flow_h12_abs, flow_h12_sq, flow_h12_ape, flow_h12_cnt
        nonlocal flow_avg_abs, flow_avg_sq, flow_avg_ape, flow_avg_cnt
        nonlocal cand_cnt, ptr_cnt, evaluated_samples
        if not buffer:
            return
        batch = template.data_collator(buffer)
        batch = _move_batch_to_device(batch, dev)
        out = model(**batch, output_type=output_type)

        sp_pred = out.sp_logits.float().cpu().numpy()
        sp_gt = out.sp_ground_truth.float().cpu().numpy()
        pad = out.padding_loss_mask
        if pad.dim() == 3:
            pad = pad.squeeze(-1)
        pad_np = pad.bool().cpu().numpy()

        ptr_np = (
            out.sp_node_scores.float().cpu().numpy()
            if out.sp_node_scores is not None
            else None
        )
        flow_pred = (
            out.flow_logits.float().cpu().numpy()
            if out.flow_logits is not None
            else None
        )
        flow_gt = (
            out.flow_ground_truth.float().cpu().numpy()
            if out.flow_ground_truth is not None
            else None
        )

        bsz = sp_pred.shape[0]
        for i in range(bsz):
            valid_q = pad_np[i]
            num_q = int(np.sum(valid_q))
            if num_q == 0:
                continue

            sp_diff = sp_pred[i, valid_q] - sp_gt[i, valid_q]
            finite_elem = np.isfinite(sp_diff)
            if np.any(finite_elem):
                sp_diff_finite = sp_diff[finite_elem]
                sp_abs_sum += float(np.sum(np.abs(sp_diff_finite)))
                sp_sq_sum += float(np.sum(sp_diff_finite ** 2))
                sp_elem_cnt += int(sp_diff_finite.size)
            finite_pos = np.all(finite_elem, axis=-1)
            if np.any(finite_pos):
                sp_diff_pos = sp_diff[finite_pos]
                sp_euclid_sum += float(np.sum(np.sqrt(np.sum(sp_diff_pos ** 2, axis=-1))))
                sp_pos_cnt += int(np.sum(finite_pos))

            if data_type == 'flow' and flow_pred is not None and flow_gt is not None:
                fp = flow_pred[i, valid_q].astype(np.float64) * std_val + mean_val
                fg = flow_gt[i, valid_q].astype(np.float64) * std_val + mean_val

                mask_all = np.isfinite(fg) & np.isfinite(fp) & (np.abs(fg) > zero_tol)
                if np.any(mask_all):
                    diff_all = fp[mask_all] - fg[mask_all]
                    flow_avg_abs += float(np.sum(np.abs(diff_all)))
                    flow_avg_sq += float(np.sum(diff_all ** 2))
                    flow_avg_ape += float(np.sum(np.abs(diff_all) / np.abs(fg[mask_all])))
                    flow_avg_cnt += int(diff_all.size)

                fp_h12 = fp[:, -1]
                fg_h12 = fg[:, -1]
                mask_h12 = np.isfinite(fg_h12) & np.isfinite(fp_h12) & (np.abs(fg_h12) > zero_tol)
                if np.any(mask_h12):
                    diff_h12 = fp_h12[mask_h12] - fg_h12[mask_h12]
                    flow_h12_abs += float(np.sum(np.abs(diff_h12)))
                    flow_h12_sq += float(np.sum(diff_h12 ** 2))
                    flow_h12_ape += float(np.sum(np.abs(diff_h12) / np.abs(fg_h12[mask_h12])))
                    flow_h12_cnt += int(diff_h12.size)

            row_meta = meta_buffer[i]
            mid_positions = row_meta['mid_positions']
            cand_matrix = row_meta['cand_matrix']
            valid_gids = row_meta['valid_gids']
            if cand_matrix is not None:
                q_limit = min(num_q, len(mid_positions), len(cand_matrix))
                for j in range(q_limit):
                    mid_pos = int(mid_positions[j])
                    cand_row = cand_matrix[j]
                    valid_c = cand_row >= 0
                    cand_pos = cand_row[valid_c]
                    if len(cand_pos) < 2:
                        continue
                    matches = np.where(cand_pos == mid_pos)[0]
                    if len(matches) == 0:
                        continue
                    true_c = int(matches[0])

                    cand_coords = prep.sp_gt[valid_gids[cand_pos]]
                    neg_dist_sq = -np.sum(
                        (cand_coords - sp_pred[i, j][None, :]) ** 2,
                        axis=-1,
                    )
                    coord_hits = compute_hit_at_k(neg_dist_sq, true_c, ks=topk_list)
                    for k in topk_list:
                        coord_hit_sums[k] += coord_hits[k]
                    cand_cnt += 1

                    if ptr_np is not None and j < ptr_np.shape[1]:
                        ptr_row = ptr_np[i, j, :len(cand_row)]
                        ptr_scores = ptr_row[valid_c[:len(ptr_row)]]
                        if len(ptr_scores) == len(cand_pos):
                            ptr_hits = compute_hit_at_k(ptr_scores, true_c, ks=topk_list)
                            for k in topk_list:
                                ptr_hit_sums[k] += ptr_hits[k]
                            ptr_cnt += 1

        evaluated_samples += len(buffer)
        buffer.clear()
        meta_buffer.clear()

    for idx in range(len(split_df)):
        row = split_df.iloc[idx]
        sample = prep.preprocess(row)
        if sample is None:
            skipped_samples += 1
            continue
        std_inputs, extra_kwargs = StdTemplateInputs.from_dict(sample)
        enc = template.encode(ST_StdTemplateInputs(std_inputs=std_inputs, extra_kwargs=extra_kwargs))
        mid_tensor = enc['input_middle_tensor']
        cand_tensor = enc.get('output_cand_index')
        meta_buffer.append({
            'mid_positions': mid_tensor.numpy().astype(np.int64),
            'cand_matrix': cand_tensor.numpy().astype(np.int64) if cand_tensor is not None else None,
            'valid_gids': _valid_graph_ids(prep, row),
        })
        buffer.append(enc)
        if len(buffer) >= int(batch_size):
            flush_batch()
    flush_batch()

    result: Dict[str, Any] = {
        'model_path': model_path,
        'checkpoint': checkpoint,
        'lora_applied': bool(lora_applied),
        'missing_keys': len(missing_keys),
        'unexpected_keys': len(unexpected_keys),
        'model_config': {
            'disable_fourier': bool(eff_disable_fourier),
            'disable_category': bool(eff_disable_category),
            'disable_st_tokenizer': bool(eff_disable_st_tokenizer),
            'disable_generator': bool(eff_disable_generator),
            'st_layers': int(resolved_st_layers),
            'head_layers': int(resolved_head_layers),
        },
        'data_dir': os.path.abspath(data_dir),
        'data_type': data_type,
        'split': split,
        'pre_split': bool(pre_split),
        'split_range': [int(start_idx), int(end_idx)],
        'use_instruction': bool(use_instruction),
        'evaluated_samples': int(evaluated_samples),
        'skipped_samples': int(skipped_samples),
        'sp_elements': int(sp_elem_cnt),
        'sp_positions': int(sp_pos_cnt),
        'sp_mae': float(sp_abs_sum / sp_elem_cnt) if sp_elem_cnt > 0 else 0.0,
        'sp_rmse': float(np.sqrt(sp_sq_sum / sp_elem_cnt)) if sp_elem_cnt > 0 else 0.0,
        'sp_euclid_error': float(sp_euclid_sum / sp_pos_cnt) if sp_pos_cnt > 0 else 0.0,
        'candidate_queries': int(cand_cnt),
        'coord_hit': {
            f'hit@{k}': (float(100.0 * coord_hit_sums[k] / cand_cnt) if cand_cnt > 0 else 0.0)
            for k in topk_list
        },
    }

    if ptr_cnt > 0:
        result['pointer_queries'] = int(ptr_cnt)
        result['pointer_hit'] = {
            f'hit@{k}': float(100.0 * ptr_hit_sums[k] / ptr_cnt)
            for k in topk_list
        }

    if data_type == 'flow':
        result['flow'] = {
            'mean': float(mean_val),
            'std': float(std_val),
            'h12_mae': float(flow_h12_abs / flow_h12_cnt) if flow_h12_cnt > 0 else 0.0,
            'h12_rmse': float(np.sqrt(flow_h12_sq / flow_h12_cnt)) if flow_h12_cnt > 0 else 0.0,
            'h12_mape': float(flow_h12_ape / flow_h12_cnt) if flow_h12_cnt > 0 else 0.0,
            'h12_count': int(flow_h12_cnt),
            'avg12_mae': float(flow_avg_abs / flow_avg_cnt) if flow_avg_cnt > 0 else 0.0,
            'avg12_rmse': float(np.sqrt(flow_avg_sq / flow_avg_cnt)) if flow_avg_cnt > 0 else 0.0,
            'avg12_mape': float(flow_avg_ape / flow_avg_cnt) if flow_avg_cnt > 0 else 0.0,
            'avg12_count': int(flow_avg_cnt),
        }

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--data-dir', type=str, required=True)
    parser.add_argument('--data-type', type=str, choices=['flow', 'traj', 'poi'], required=True)
    parser.add_argument('--split', type=str, choices=['train', 'val', 'test', 'all'], default='test')
    parser.add_argument('--pre-split', action='store_true')
    parser.add_argument('--use-instruction', action='store_true')
    parser.add_argument('--max-samples', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--train-ratio', type=float, default=0.6)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--gap-steps', type=int, default=12)
    parser.add_argument('--max-nodes', type=int, default=512)
    parser.add_argument('--eval-middle', action='store_true')
    parser.add_argument('--eval-centers', action='store_true')
    parser.add_argument('--output-type', type=str, default='')
    parser.add_argument('--mean', type=float, default=None)
    parser.add_argument('--std', type=float, default=None)
    parser.add_argument('--lora-r', type=int, default=8)
    parser.add_argument('--lora-alpha', type=int, default=32)
    parser.add_argument('--disable-fourier', action='store_true', default=None)
    parser.add_argument('--disable-category', action='store_true', default=None)
    parser.add_argument('--disable-st-tokenizer', action='store_true', default=None)
    parser.add_argument('--disable-generator', action='store_true', default=None)
    parser.add_argument('--st-layers', type=int, default=None)
    parser.add_argument('--head-layers', type=int, default=None)
    parser.add_argument('--topk', type=str, default='1,5,10')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-json', type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    topk = [int(x.strip()) for x in args.topk.split(',') if x.strip()]
    result = evaluate_backbone(
        model_path=args.model_path,
        checkpoint=args.checkpoint,
        data_dir=args.data_dir,
        data_type=args.data_type,
        split=args.split,
        pre_split=args.pre_split,
        use_instruction=args.use_instruction,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        gap_steps=args.gap_steps,
        max_nodes=args.max_nodes,
        eval_middle=args.eval_middle,
        eval_centers=args.eval_centers,
        output_type=args.output_type,
        mean=args.mean,
        std=args.std,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        topk=topk,
        device=args.device,
        seed=args.seed,
        disable_fourier=args.disable_fourier,
        disable_category=args.disable_category,
        disable_st_tokenizer=args.disable_st_tokenizer,
        disable_generator=args.disable_generator,
        st_layers=args.st_layers,
        head_layers=args.head_layers,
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
