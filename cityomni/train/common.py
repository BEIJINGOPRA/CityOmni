import argparse
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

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

ST_MODULE_KEYS = (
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

VALID_MODALITIES = ('flow', 'traj', 'poi')

RAW_DATASET_COLUMNS = [
    'geo_features',
    'attention_masks',
    'llm_input_content',
    'llm_data_mask',
    'temporal_features',
    'data_type',
    'llm_output_content',
]


def set_seed(seed: int) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    try:
        from swift.utils import seed_everything

        seed_everything(s)
    except ImportError:
        pass


def get_st_features() -> Any:
    from datasets import Features, Sequence as HfSequence, Value

    return Features(
        {
            'messages': [
                {
                    'role': Value('string'),
                    'content': Value('string'),
                }
            ],
            'geo_features': {
                'coords_feature': Value('binary'),
                'coords_shape': HfSequence(Value('int32')),
                'geo_feature': Value('binary'),
                'geo_shape': HfSequence(Value('int32')),
                'structure_feature': Value('binary'),
                'structure_shape': HfSequence(Value('int32')),
            },
            'attention_masks': {
                'spd_bias': Value('binary'),
                'spd_bias_shape': HfSequence(Value('int32')),
                'atten_mask': Value('binary'),
                'atten_mask_shape': HfSequence(Value('int32')),
            },
            'llm_input_content': {
                'input_prefix': Value('binary'),
                'input_prefix_shape': HfSequence(Value('int32')),
                'input_middle': Value('binary'),
                'input_middle_shape': HfSequence(Value('int32')),
                'input_suffix': Value('binary'),
                'input_suffix_shape': HfSequence(Value('int32')),
            },
            'llm_data_mask': {
                'input_middle_mask': HfSequence(Value('string')),
                'loss_mask': HfSequence(Value('int32')),
            },
            'temporal_features': {
                'input_timestamp': Value('string'),
                'input_prefix_flow': Value('binary'),
                'input_prefix_flow_shape': HfSequence(Value('int32')),
                'input_suffix_flow': Value('binary'),
                'input_suffix_flow_shape': HfSequence(Value('int32')),
            },
            'data_type': Value('string'),
            'llm_output_content': {
                'output_sp_gt': Value('binary'),
                'output_sp_gt_shape': HfSequence(Value('int32')),
                'output_flow_gt': Value('binary'),
                'output_flow_gt_shape': HfSequence(Value('int32')),
                'output_cand_index': Value('binary'),
                'output_cand_index_shape': HfSequence(Value('int32')),
            },
        }
    )


def get_lora_target_modules(model: nn.Module) -> List[str]:
    base = model
    if hasattr(base, 'base_model') and hasattr(base.base_model, 'model'):
        base = base.base_model.model
    llm = getattr(base, 'model', None)
    if llm is None:
        raise ValueError('expected backbone model with inner transformer at model.model')

    excluded = ST_MODULE_KEYS + ('embed_tokens', 'lm_head')
    targets: List[str] = []
    for sub_name, module in llm.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        full_name = f'model.{sub_name}' if sub_name else 'model'
        if any(key in full_name for key in excluded):
            continue
        targets.append(full_name)
    return sorted(targets)


def _extract_state_dict(obj: Any) -> Dict[str, torch.Tensor]:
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


def build_model_and_template(
    model_path: str,
    device: torch.device,
    use_instruction: bool = False,
    freeze_llm: bool = False,
    init_checkpoint: Optional[str] = None,
    lora_r: int = 8,
    lora_alpha: int = 32,
    max_length: int = 512,
    attn_impl: str = 'eager',
    grad_checkpoint: bool = False,
    disable_fourier: bool = False,
    disable_category: bool = False,
    disable_st_tokenizer: bool = False,
    disable_generator: bool = False,
    st_layers: Optional[int] = None,
    head_layers: Optional[int] = None,
    from_scratch: bool = False,
) -> Tuple[nn.Module, Any, Any, Dict[str, int]]:
    from swift.llm import get_model_tokenizer, get_template
    from swift.tuners import LoraConfig, Swift

    from cityomni.model.backbone import st_omni_backbone as _st_omni_backbone
    from cityomni.model.template.pretrain_template import register_pretrain_template

    _ = _st_omni_backbone
    model_extra_kwargs: Dict[str, Any] = {
        'disable_fourier': bool(disable_fourier),
        'disable_category': bool(disable_category),
        'disable_st_tokenizer': bool(disable_st_tokenizer),
        'disable_generator': bool(disable_generator),
    }
    if st_layers is not None:
        model_extra_kwargs['tokenizer_num_layers'] = int(st_layers)
    if head_layers is not None:
        model_extra_kwargs['decoder_num_layers'] = int(head_layers)

    model, processor = get_model_tokenizer(
        model_path,
        model_type='st-omni-qwen',
        new_special_tokens=SPECIAL_TOKENS,
        attn_impl=attn_impl,
        **model_extra_kwargs,
    )
    processor.add_special_tokens({'additional_special_tokens': SPECIAL_TOKENS})
    special_token_ids = [processor.convert_tokens_to_ids(tok) for tok in SPECIAL_TOKENS]
    token2ids = {tok: tid for tok, tid in zip(SPECIAL_TOKENS, special_token_ids)}

    embed_rows = model.get_input_embeddings().weight.shape[0]
    if max(special_token_ids) >= embed_rows:
        model.resize_token_embeddings(len(processor))

    if from_scratch:
        model.model.apply(model._init_weights)

    register_pretrain_template(
        template_type='st_omni_template',
        use_instruction=use_instruction,
        exist_ok=True,
    )
    template = get_template(
        'st_omni_template',
        processor,
        default_system=None,
        max_length=max_length,
        remove_unused_columns=False,
    )
    template.use_instruction = bool(use_instruction)
    template.static_feature_dim = int(getattr(model.config, 'static_feature_dim', 134))
    template.set_mode('train')
    if getattr(template, 'use_model', False):
        template.model = model
    template.set_special_token_ids(token2ids)

    target_modules = get_lora_target_modules(model)
    lora_config = LoraConfig(
        task_type='CAUSAL_LM',
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        target_modules=target_modules,
    )
    model = Swift.prepare_model(model, lora_config)

    embed_weight = model.get_input_embeddings().weight
    if freeze_llm:
        for param in model.parameters():
            param.requires_grad_(False)
        for name, param in model.named_parameters():
            if any(key in name for key in ST_MODULE_KEYS):
                param.requires_grad_(True)
        embed_weight.requires_grad_(False)
    else:
        for name, param in model.named_parameters():
            if any(key in name for key in ST_MODULE_KEYS):
                param.requires_grad_(True)
        embed_weight.requires_grad_(True)
        vocab_size = embed_weight.shape[0]
        row_mask = torch.zeros(vocab_size, dtype=torch.bool)
        row_mask[special_token_ids] = True

        def selective_grad_hook(grad: torch.Tensor) -> torch.Tensor:
            return grad * row_mask.to(grad.device).unsqueeze(-1)

        embed_weight.register_hook(selective_grad_hook)

    if init_checkpoint:
        if not os.path.isfile(init_checkpoint):
            raise FileNotFoundError(f'init checkpoint not found: {init_checkpoint}')
        loaded = torch.load(init_checkpoint, map_location='cpu', weights_only=False)
        sd = _extract_state_dict(loaded)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(
            f'[cityomni] loaded init checkpoint={init_checkpoint} '
            f'missing={len(missing)} unexpected={len(unexpected)}',
            flush=True,
        )

    if hasattr(model, 'enable_input_require_grads'):
        model.enable_input_require_grads()

    if grad_checkpoint:
        inner = getattr(model, 'model', None)
        if inner is None and hasattr(model, 'base_model'):
            inner = getattr(model.base_model, 'model', None)
            if inner is not None:
                inner = getattr(inner, 'model', None)
        if inner is not None and hasattr(inner, 'gradient_checkpointing_enable'):
            inner.gradient_checkpointing_enable()

    model.to(device)
    return model, processor, template, token2ids


def parse_modalities(raw_modalities: Any) -> Tuple[str, ...]:
    if raw_modalities is None:
        return VALID_MODALITIES
    if isinstance(raw_modalities, str):
        parts = [x.strip().lower() for x in raw_modalities.split(',') if x.strip()]
    else:
        parts = [str(x).strip().lower() for x in raw_modalities if str(x).strip()]
    if not parts:
        raise ValueError('modalities must contain at least one modality')
    seen: List[str] = []
    for mod in parts:
        if mod not in VALID_MODALITIES:
            raise ValueError(
                f'unknown modality: {mod!r}; expected subset of {VALID_MODALITIES}'
            )
        if mod not in seen:
            seen.append(mod)
    return tuple(seen)


def parse_probs(raw_probs: str) -> Tuple[float, ...]:
    parts = [float(x.strip()) for x in raw_probs.split(',') if x.strip()]
    if not (1 <= len(parts) <= len(VALID_MODALITIES)):
        raise ValueError(
            f'expected 1 to {len(VALID_MODALITIES)} comma-separated modality probabilities, got {raw_probs}'
        )
    if any(p < 0.0 for p in parts) or sum(parts) <= 0.0:
        raise ValueError(f'invalid modality probabilities: {parts}')
    return tuple(parts)


def build_mixed_streams(
    data_root: str,
    split: str,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    gap_steps: int = 12,
    pre_split: bool = False,
    probs: Sequence[float] = (0.5, 0.25, 0.25),
    seed: int = 42,
    max_nodes: int = 512,
    use_instruction: bool = False,
    template: Any = None,
    data_fraction: float = 1.0,
    modalities: Optional[Sequence[str]] = None,
) -> Any:
    import pyarrow.parquet as pq
    from datasets import interleave_datasets
    from swift.llm import load_dataset
    from swift.llm.template.template_inputs import StdTemplateInputs

    from cityomni.data.st_dataset import (
        discover_modality_dirs,
        register_st_dataset,
        resolve_split_parquet_path,
    )
    from cityomni.model.template.pretrain_template import ST_StdTemplateInputs

    frac = float(data_fraction)
    if not (0.0 < frac <= 1.0):
        raise ValueError(f'data_fraction must be in (0, 1], got {data_fraction}')

    active_modalities = parse_modalities(modalities)
    probs_list = [float(p) for p in probs]
    if len(probs_list) == len(VALID_MODALITIES):
        prob_map = {m: p for m, p in zip(VALID_MODALITIES, probs_list)}
    elif len(probs_list) == len(active_modalities):
        prob_map = {m: p for m, p in zip(active_modalities, probs_list)}
    else:
        raise ValueError(
            f'probs length {len(probs_list)} incompatible with modalities {active_modalities}'
        )

    eff_train_ratio = float(train_ratio) * frac if split == 'train' else float(train_ratio)
    features = get_st_features()
    eval_mode = split != 'train'

    def load_single_stream(ds_name: str) -> Any:
        ds, _ = load_dataset(
            ds_name,
            split_dataset_ratio=0,
            num_proc=1,
            seed=int(seed),
            streaming=True,
            remove_unused_columns=False,
            shuffle=False,
        )
        return ds.cast(features)

    mod_streams = []
    mod_weights = []
    for mod in VALID_MODALITIES:
        if mod not in active_modalities:
            continue
        prob = prob_map[mod]
        if float(prob) <= 0.0:
            continue
        mod_dir = os.path.join(data_root, mod)
        if not os.path.isdir(mod_dir):
            continue
        city_dirs = discover_modality_dirs(
            mod_dir,
            data_type=mod,
            split=split,
            pre_split=pre_split,
        )
        ds_names = register_st_dataset(
            root_dir=mod_dir,
            data_type=mod,
            split=split,
            train_ratio=eff_train_ratio,
            val_ratio=val_ratio,
            gap_steps=gap_steps,
            pre_split=pre_split,
            eval_mode=eval_mode,
            max_nodes=max_nodes,
        )
        if not ds_names:
            continue
        city_streams = []
        for idx, name in enumerate(ds_names):
            stream = load_single_stream(name)
            if pre_split and split == 'train' and frac < 1.0 and idx < len(city_dirs):
                parquet_path = resolve_split_parquet_path(
                    city_dirs[idx], split=split, pre_split=True
                )
                if os.path.isfile(parquet_path):
                    total_rows = pq.ParquetFile(parquet_path).metadata.num_rows
                    keep_rows = max(1, int(total_rows * frac))
                    stream = stream.take(keep_rows)
            city_streams.append(stream)
        if len(city_streams) == 1:
            merged = city_streams[0]
        else:
            n_cities = len(city_streams)
            merged = interleave_datasets(
                city_streams,
                stopping_strategy='all_exhausted',
                probabilities=[1.0 / n_cities] * n_cities,
                seed=int(seed),
            ).cast(features)
        mod_streams.append(merged)
        mod_weights.append(float(prob))

    if not mod_streams:
        raise ValueError(f'no valid modality datasets found under {data_root} for split={split}')

    if len(mod_streams) == 1:
        mixed = mod_streams[0]
    else:
        w_sum = sum(mod_weights)
        norm_probs = [w / w_sum for w in mod_weights]
        mixed = interleave_datasets(
            mod_streams,
            stopping_strategy='all_exhausted',
            probabilities=norm_probs,
            seed=int(seed),
        ).cast(features)

    if template is not None:
        template.use_instruction = bool(use_instruction)

        def preprocess_sample(raw_sample: Dict[str, Any]) -> Dict[str, Any]:
            std_inputs, extra_kwargs = StdTemplateInputs.from_dict(raw_sample)
            st_inputs = ST_StdTemplateInputs(std_inputs=std_inputs, extra_kwargs=extra_kwargs)
            return template.encode(st_inputs)

        mixed = mixed.map(preprocess_sample, remove_columns=RAW_DATASET_COLUMNS)

    return mixed


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    moved: Dict[str, Any] = {}
    for key, val in batch.items():
        if torch.is_tensor(val):
            moved[key] = val.to(device)
        elif key == 'data_location' and isinstance(val, dict):
            moved[key] = {
                loc_k: tuple(x.to(device) if torch.is_tensor(x) else x for x in loc_v)
                if loc_v is not None
                else None
                for loc_k, loc_v in val.items()
            }
        else:
            moved[key] = val
    return moved


def compute_multitask_loss(
    outputs: Any,
    batch: Optional[Dict[str, Any]],
    flow_weight: float = 2.0,
    sp_weight: float = 1.0,
    ce_weight: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    batch = batch or {}
    sp_pred = outputs.sp_logits.float()
    device = sp_pred.device

    sp_gt = outputs.sp_ground_truth
    if sp_gt is None:
        sp_gt = torch.zeros_like(sp_pred)
    else:
        sp_gt = sp_gt.float().to(device)

    flow_pred = outputs.flow_logits.float()
    flow_gt = outputs.flow_ground_truth
    if flow_gt is None:
        flow_gt = torch.zeros_like(flow_pred)
    else:
        flow_gt = flow_gt.float().to(device)
    if (
        flow_gt.shape != flow_pred.shape
        and flow_gt.ndim == 3
        and flow_gt.shape[1] == flow_pred.shape[2]
    ):
        flow_gt = flow_gt.transpose(1, 2)

    pad = outputs.padding_loss_mask
    if pad is None:
        pad = torch.ones((sp_pred.shape[0], sp_pred.shape[1], 1), device=device, dtype=torch.float32)
    else:
        if pad.dim() == 2:
            pad = pad.unsqueeze(-1)
        pad = pad.float().to(device)

    lm = outputs.loss_mask
    if lm is None:
        lm = torch.ones((sp_pred.shape[0], 3), device=device, dtype=torch.float32)
    else:
        lm = lm.float().to(device)

    sp_finite = torch.isfinite(sp_gt).all(dim=-1, keepdim=True).float()
    flow_finite = torch.isfinite(flow_gt).all(dim=-1, keepdim=True).float()
    m_sp = pad * lm[:, 0].view(-1, 1, 1) * sp_finite
    m_flow = pad * lm[:, 2].view(-1, 1, 1) * flow_finite

    safe_sp_gt = torch.nan_to_num(sp_gt, nan=0.0, posinf=0.0, neginf=0.0)
    safe_flow_gt = torch.nan_to_num(flow_gt, nan=0.0, posinf=0.0, neginf=0.0)

    sp_denom = m_sp.sum()
    if float(sp_denom.item()) > 0.0:
        loss_sp = (
            F.smooth_l1_loss(sp_pred, safe_sp_gt, reduction='none').mean(dim=-1, keepdim=True)
            * m_sp
        ).sum() / sp_denom
    else:
        loss_sp = sp_pred.sum() * 0.0

    flow_denom = m_flow.sum()
    if float(flow_denom.item()) > 0.0:
        loss_flow = (
            F.smooth_l1_loss(flow_pred, safe_flow_gt, reduction='none').mean(
                dim=-1, keepdim=True
            )
            * m_flow
        ).sum() / flow_denom
    else:
        loss_flow = flow_pred.sum() * 0.0

    loss_ce = sp_pred.sum() * 0.0
    scores = getattr(outputs, 'sp_node_scores', None)
    if (
        float(ce_weight) > 0.0
        and scores is not None
        and 'output_cand_index' in batch
        and 'input_middle_index' in batch
    ):
        scores_f = scores.float()
        cand = batch['output_cand_index'].to(scores_f.device).long()
        mid = batch['input_middle_index'].to(scores_f.device).long()
        match = (cand == mid.unsqueeze(-1)) & (mid.unsqueeze(-1) >= 0)
        valid = match.any(dim=-1) & pad.squeeze(-1).bool() & lm[:, 0].bool().view(-1, 1)
        if 'data_types' in batch:
            tp_mask = torch.tensor(
                [dt in ('traj', 'poi') for dt in batch['data_types']],
                device=valid.device,
                dtype=torch.bool,
            ).view(-1, 1)
            valid = valid & tp_mask
        if valid.any():
            labels = match.float().argmax(dim=-1)
            loss_ce = F.cross_entropy(scores_f[valid], labels[valid])

    total_loss = (
        float(sp_weight) * loss_sp
        + float(flow_weight) * loss_flow
        + float(ce_weight) * loss_ce
    )
    finite_flag = bool(
        torch.isfinite(total_loss).item()
        and torch.isfinite(loss_sp).item()
        and torch.isfinite(loss_flow).item()
        and torch.isfinite(loss_ce).item()
    )

    stats = {
        'loss': float(total_loss.detach().item()) if finite_flag else float('nan'),
        'loss_sp': float(loss_sp.detach().item()) if torch.isfinite(loss_sp).item() else float('nan'),
        'loss_flow': float(loss_flow.detach().item()) if torch.isfinite(loss_flow).item() else float('nan'),
        'loss_ce': float(loss_ce.detach().item()) if torch.isfinite(loss_ce).item() else float('nan'),
        'is_finite': finite_flag,
        'm_sp': m_sp.detach(),
        'm_flow': m_flow.detach(),
        'sp_pred': sp_pred.detach(),
        'sp_gt': safe_sp_gt.detach(),
        'flow_pred': flow_pred.detach(),
        'flow_gt': safe_flow_gt.detach(),
    }
    return total_loss, stats


@torch.no_grad()
def evaluate_mixed(
    model: nn.Module,
    val_loader: Any,
    device: torch.device,
    output_type: str = 'full',
    max_batches: int = 32,
    flow_weight: float = 2.0,
    sp_weight: float = 1.0,
    ce_weight: float = 0.0,
) -> Dict[str, Any]:
    was_training = model.training
    model.eval()

    loss_sum = 0.0
    sp_loss_sum = 0.0
    flow_loss_sum = 0.0
    ce_loss_sum = 0.0
    valid_batches = 0

    agg = {
        mod: {'sp_sum': 0.0, 'sp_n': 0, 'flow_sum': 0.0, 'flow_n': 0}
        for mod in ('flow', 'traj', 'poi')
    }

    for batch_idx, raw_batch in enumerate(val_loader):
        if max_batches > 0 and batch_idx >= int(max_batches):
            break
        batch = move_batch_to_device(raw_batch, device)
        outputs = model(**batch, output_type=output_type)
        _, stats = compute_multitask_loss(
            outputs,
            batch,
            flow_weight=flow_weight,
            sp_weight=sp_weight,
            ce_weight=ce_weight,
        )
        if not stats['is_finite']:
            continue

        loss_sum += stats['loss']
        sp_loss_sum += stats['loss_sp']
        flow_loss_sum += stats['loss_flow']
        ce_loss_sum += stats['loss_ce']
        valid_batches += 1

        sp_err = (stats['sp_pred'] - stats['sp_gt']).abs().mean(dim=-1, keepdim=True) * stats['m_sp']
        flow_err = (stats['flow_pred'] - stats['flow_gt']).abs().mean(dim=-1, keepdim=True) * stats['m_flow']
        data_types = batch.get('data_types', [batch.get('data_type', 'flow')] * sp_err.shape[0])
        for i, dt in enumerate(data_types):
            if dt not in agg:
                agg[dt] = {'sp_sum': 0.0, 'sp_n': 0, 'flow_sum': 0.0, 'flow_n': 0}
            agg[dt]['sp_sum'] += float(sp_err[i].sum().item())
            agg[dt]['sp_n'] += int(stats['m_sp'][i].sum().item())
            agg[dt]['flow_sum'] += float(flow_err[i].sum().item())
            agg[dt]['flow_n'] += int(stats['m_flow'][i].sum().item())

    if was_training:
        model.train()

    per_mod = {
        mod: {
            'sp_mae_norm': (a['sp_sum'] / a['sp_n']) if a['sp_n'] > 0 else None,
            'flow_mae_norm': (a['flow_sum'] / a['flow_n']) if a['flow_n'] > 0 else None,
            'sp_elements': int(a['sp_n']),
            'flow_elements': int(a['flow_n']),
        }
        for mod, a in agg.items()
    }
    return {
        'val_loss': float(loss_sum / valid_batches) if valid_batches > 0 else float('inf'),
        'val_loss_sp': float(sp_loss_sum / valid_batches) if valid_batches > 0 else float('inf'),
        'val_loss_flow': float(flow_loss_sum / valid_batches) if valid_batches > 0 else float('inf'),
        'val_loss_ce': float(ce_loss_sum / valid_batches) if valid_batches > 0 else float('inf'),
        'num_batches': int(valid_batches),
        'per_modality': per_mod,
    }


def save_checkpoint(
    state_dict: Dict[str, torch.Tensor],
    path: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    cpu_sd = {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in state_dict.items()}
    if metadata is not None:
        payload = {
            'state_dict': cpu_sd,
            'config': dict(metadata),
        }
        torch.save(payload, abs_path)
    else:
        torch.save(cpu_sd, abs_path)
    return abs_path


def save_metrics_json(metrics: Dict[str, Any], path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(abs_path, 'w', encoding='utf-8') as handle:
        json.dump(metrics, handle, indent=2)
    return abs_path


def build_optimizer(
    model: nn.Module,
    lr: float,
    lora_lr: float,
    flow_lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

    embed_ids = set()
    if hasattr(model, 'get_input_embeddings'):
        inp_emb = model.get_input_embeddings()
        if inp_emb is not None and getattr(inp_emb, 'weight', None) is not None:
            embed_ids.add(id(inp_emb.weight))
    embed_params = [
        p for n, p in trainable if id(p) in embed_ids or 'embed_tokens' in n
    ]
    embed_ids |= {id(p) for p in embed_params}

    st_core = [
        (n, p)
        for n, p in trainable
        if id(p) not in embed_ids and any(key in n for key in ST_MODULE_KEYS)
    ]

    flow_params = [p for n, p in st_core if ('flow_head' in n or 'flow_query' in n)]
    flow_ids = {id(p) for p in flow_params}
    spatial_params = [
        p for n, p in st_core if 'spatial_embeddings' in n and id(p) not in flow_ids
    ]
    spatial_ids = {id(p) for p in spatial_params}
    core_params = [
        p for _, p in st_core if id(p) not in flow_ids and id(p) not in spatial_ids
    ]
    used_ids = embed_ids | flow_ids | spatial_ids | {id(p) for p in core_params}

    lora_params = [p for n, p in trainable if 'lora_' in n and id(p) not in used_ids]
    used_ids |= {id(p) for p in lora_params}
    other_params = [p for _, p in trainable if id(p) not in used_ids]

    param_groups = []
    if flow_params:
        param_groups.append({'params': flow_params, 'lr': float(flow_lr)})
    if spatial_params:
        param_groups.append({'params': spatial_params, 'lr': min(float(lr), 1e-5)})
    if core_params:
        param_groups.append({'params': core_params, 'lr': float(lr)})
    if lora_params:
        param_groups.append({'params': lora_params, 'lr': float(lora_lr)})
    if other_params:
        param_groups.append({'params': other_params, 'lr': float(lr)})
    if embed_params:
        param_groups.append(
            {'params': embed_params, 'lr': float(lr), 'weight_decay': 0.0}
        )

    if not param_groups:
        raise ValueError('no trainable parameters found')

    return torch.optim.AdamW(param_groups, weight_decay=float(weight_decay))


def cosine_warmup_scale(
    opt_step: int,
    warmup_steps: int,
    total_opt_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    warm = max(int(warmup_steps), 1)
    prog = min(1.0, float(opt_step) / float(warm))
    decay_denom = max(1, int(total_opt_steps) - int(warmup_steps))
    decay_pos = min(1.0, max(0.0, float(opt_step - int(warmup_steps)) / float(decay_denom)))
    cos_factor = 0.5 * (1.0 + math.cos(math.pi * decay_pos))
    return prog * (float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cos_factor)


def add_stage_arguments(
    parser: argparse.ArgumentParser,
    require_init_checkpoint: bool = False,
    default_max_steps: int = 3000,
    default_eval_interval: int = 250,
    default_eval_batches: int = 32,
    default_batch_size: int = 8,
    default_grad_accum: int = 2,
    default_lr: float = 1e-4,
    default_lora_lr: float = 1e-4,
    default_flow_lr: float = 5e-4,
    default_weight_decay: float = 0.01,
    default_warmup_steps: int = 200,
    default_grad_clip: float = 1.0,
    default_sp_weight: float = 1.0,
    default_flow_weight: float = 2.0,
    default_ce_weight: float = 0.0,
) -> argparse.ArgumentParser:
    parser.add_argument('--model-path', type=str, required=True)
    parser.add_argument('--data-root', type=str, required=True)
    parser.add_argument('--init-checkpoint', type=str, default=None, required=require_init_checkpoint)
    parser.add_argument('--output-path', type=str, required=True)
    parser.add_argument('--metrics-path', type=str, default=None)
    parser.add_argument('--train-ratio', type=float, default=0.6)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--gap-steps', type=int, default=12)
    parser.add_argument('--pre-split', action='store_true')
    parser.add_argument('--max-steps', type=int, default=default_max_steps)
    parser.add_argument('--eval-interval', type=int, default=default_eval_interval)
    parser.add_argument('--eval-batches', type=int, default=default_eval_batches)
    parser.add_argument('--batch-size', type=int, default=default_batch_size)
    parser.add_argument('--grad-accum', type=int, default=default_grad_accum)
    parser.add_argument('--lr', type=float, default=default_lr)
    parser.add_argument('--lora-lr', type=float, default=default_lora_lr)
    parser.add_argument('--flow-lr', type=float, default=default_flow_lr)
    parser.add_argument('--weight-decay', type=float, default=default_weight_decay)
    parser.add_argument('--warmup-steps', type=int, default=default_warmup_steps)
    parser.add_argument('--grad-clip', type=float, default=default_grad_clip)
    parser.add_argument('--max-nodes', type=int, default=512)
    parser.add_argument('--probs', type=str, default='0.5,0.25,0.25')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--sp-weight', type=float, default=default_sp_weight)
    parser.add_argument('--flow-weight', type=float, default=default_flow_weight)
    parser.add_argument('--ce-weight', type=float, default=default_ce_weight)
    parser.add_argument('--lora-r', type=int, default=8)
    parser.add_argument('--lora-alpha', type=int, default=32)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--grad-checkpoint', action='store_true')
    parser.add_argument('--disable-fourier', action='store_true')
    parser.add_argument('--disable-category', action='store_true')
    parser.add_argument('--disable-st-tokenizer', action='store_true')
    parser.add_argument('--disable-generator', action='store_true')
    parser.add_argument('--st-layers', type=int, default=2)
    parser.add_argument('--head-layers', type=int, default=2)
    parser.add_argument('--data-fraction', type=float, default=1.0)
    parser.add_argument('--modalities', type=str, default='flow,traj,poi')
    parser.add_argument('--from-scratch', action='store_true')
    parser.add_argument('--device', type=str, default=None)
    return parser


def build_stage_parser(**kwargs: Any) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    return add_stage_arguments(parser, **kwargs)


def run_mixed_stage_training(
    stage_name: str,
    args: argparse.Namespace,
    output_type: str,
    use_instruction: bool,
    freeze_llm: bool,
) -> Dict[str, Any]:
    torch.backends.mha.set_fastpath_enabled(False)
    set_seed(args.seed)

    device = torch.device(
        args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
    )
    probs = parse_probs(args.probs)
    active_modalities = parse_modalities(getattr(args, 'modalities', 'flow,traj,poi'))
    data_fraction = float(getattr(args, 'data_fraction', 1.0))
    if not (0.0 < data_fraction <= 1.0):
        raise ValueError(f'data_fraction must be in (0, 1], got {data_fraction}')

    disable_fourier = bool(getattr(args, 'disable_fourier', False))
    disable_category = bool(getattr(args, 'disable_category', False))
    disable_st_tokenizer = bool(getattr(args, 'disable_st_tokenizer', False))
    disable_generator = bool(getattr(args, 'disable_generator', False))
    st_layers = int(getattr(args, 'st_layers', 2))
    head_layers = int(getattr(args, 'head_layers', 2))
    from_scratch = bool(getattr(args, 'from_scratch', False))

    model, _, template, _ = build_model_and_template(
        model_path=args.model_path,
        device=device,
        use_instruction=use_instruction,
        freeze_llm=freeze_llm,
        init_checkpoint=args.init_checkpoint,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        max_length=args.max_length,
        attn_impl='eager',
        grad_checkpoint=args.grad_checkpoint,
        disable_fourier=disable_fourier,
        disable_category=disable_category,
        disable_st_tokenizer=disable_st_tokenizer,
        disable_generator=disable_generator,
        st_layers=st_layers,
        head_layers=head_layers,
        from_scratch=from_scratch,
    )

    train_dataset = build_mixed_streams(
        data_root=args.data_root,
        split='train',
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        gap_steps=args.gap_steps,
        pre_split=args.pre_split,
        probs=probs,
        seed=args.seed,
        max_nodes=args.max_nodes,
        use_instruction=use_instruction,
        template=template,
        data_fraction=data_fraction,
        modalities=active_modalities,
    )
    val_dataset = build_mixed_streams(
        data_root=args.data_root,
        split='val',
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        gap_steps=args.gap_steps,
        pre_split=args.pre_split,
        probs=probs,
        seed=args.seed + 1000,
        max_nodes=args.max_nodes,
        use_instruction=use_instruction,
        template=template,
        data_fraction=1.0,
        modalities=active_modalities,
    )

    def make_val_loader() -> DataLoader:
        return DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            collate_fn=template.data_collator,
        )

    optimizer = build_optimizer(
        model=model,
        lr=args.lr,
        lora_lr=args.lora_lr,
        flow_lr=args.flow_lr,
        weight_decay=args.weight_decay,
    )
    base_lrs = [group['lr'] for group in optimizer.param_groups]
    grad_accum = max(1, int(args.grad_accum))
    max_steps = int(args.max_steps)
    total_opt_steps = max(1, math.ceil(max_steps / grad_accum))
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    best_val_loss = float('inf')
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_step = 0
    val_history: List[Dict[str, Any]] = []

    step = 0
    epoch = 0
    t_start = time.time()
    model.train()
    optimizer.zero_grad(set_to_none=True)

    while step < max_steps:
        if hasattr(train_dataset, 'set_epoch'):
            train_dataset.set_epoch(epoch)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            collate_fn=template.data_collator,
        )
        batches_in_epoch = 0
        for raw_batch in train_loader:
            batches_in_epoch += 1
            batch = move_batch_to_device(raw_batch, device)
            outputs = model(**batch, output_type=output_type)
            loss, stats = compute_multitask_loss(
                outputs,
                batch,
                flow_weight=args.flow_weight,
                sp_weight=args.sp_weight,
                ce_weight=args.ce_weight,
            )

            step += 1
            if not stats['is_finite']:
                optimizer.zero_grad(set_to_none=True)
                print(f'[{stage_name}] step={step} non-finite loss skipped', flush=True)
                if step >= max_steps:
                    break
                continue

            (loss / float(grad_accum)).backward()

            is_update = (step % grad_accum == 0) or (step >= max_steps)
            if is_update:
                grad_ok = True
                for param in trainable_params:
                    if param.grad is not None and not torch.isfinite(param.grad).all():
                        grad_ok = False
                        break
                if not grad_ok:
                    optimizer.zero_grad(set_to_none=True)
                    print(f'[{stage_name}] step={step} non-finite grad skipped', flush=True)
                else:
                    opt_step = max(1, math.ceil(step / grad_accum))
                    scale = cosine_warmup_scale(
                        opt_step=opt_step,
                        warmup_steps=args.warmup_steps,
                        total_opt_steps=total_opt_steps,
                    )
                    for group, base_lr in zip(optimizer.param_groups, base_lrs):
                        group['lr'] = base_lr * scale
                    if float(args.grad_clip) > 0.0:
                        torch.nn.utils.clip_grad_norm_(trainable_params, float(args.grad_clip))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            should_eval = (
                int(args.eval_interval) > 0 and step % int(args.eval_interval) == 0
            ) or (step >= max_steps)
            if should_eval:
                val_metrics = evaluate_mixed(
                    model=model,
                    val_loader=make_val_loader(),
                    device=device,
                    output_type=output_type,
                    max_batches=args.eval_batches,
                    flow_weight=args.flow_weight,
                    sp_weight=args.sp_weight,
                    ce_weight=args.ce_weight,
                )
                val_loss = val_metrics['val_loss']
                if math.isfinite(val_loss) and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                    best_step = step
                val_history.append(
                    {
                        'step': int(step),
                        'train_loss': stats['loss'],
                        'val_loss': val_loss,
                        'best_val_loss': best_val_loss,
                    }
                )
                elapsed = time.time() - t_start
                print(
                    f'[{stage_name}] step={step}/{max_steps} '
                    f'train_loss={stats["loss"]:.4f} val_loss={val_loss:.4f} '
                    f'best_val_loss={best_val_loss:.4f} '
                    f'lr={optimizer.param_groups[0]["lr"]:.2e} '
                    f'sec_per_step={elapsed / max(step, 1):.3f}',
                    flush=True,
                )

            if step >= max_steps:
                break

        epoch += 1
        if batches_in_epoch == 0:
            break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_step = step

    model.load_state_dict(best_state, strict=False)
    final_eval = evaluate_mixed(
        model=model,
        val_loader=make_val_loader(),
        device=device,
        output_type=output_type,
        max_batches=args.eval_batches,
        flow_weight=args.flow_weight,
        sp_weight=args.sp_weight,
        ce_weight=args.ce_weight,
    )
    ckpt_metadata = {
        'stage': stage_name,
        'output_type': output_type,
        'use_instruction': bool(use_instruction),
        'freeze_llm': bool(freeze_llm),
        'disable_fourier': bool(disable_fourier),
        'disable_category': bool(disable_category),
        'disable_st_tokenizer': bool(disable_st_tokenizer),
        'disable_generator': bool(disable_generator),
        'st_layers': int(st_layers),
        'head_layers': int(head_layers),
        'tokenizer_num_layers': int(st_layers),
        'decoder_num_layers': int(head_layers),
        'from_scratch': bool(from_scratch),
        'data_fraction': float(data_fraction),
        'effective_train_ratio': float(args.train_ratio) * float(data_fraction),
        'modalities': list(active_modalities),
        'train_ratio': float(args.train_ratio),
        'val_ratio': float(args.val_ratio),
        'gap_steps': int(args.gap_steps),
        'pre_split': bool(args.pre_split),
        'lora_r': int(args.lora_r),
        'lora_alpha': int(args.lora_alpha),
    }
    saved_ckpt = save_checkpoint(best_state, args.output_path, metadata=ckpt_metadata)

    report = {
        'stage': stage_name,
        'output_type': output_type,
        'use_instruction': bool(use_instruction),
        'freeze_llm': bool(freeze_llm),
        'checkpoint': saved_ckpt,
        'init_checkpoint': os.path.abspath(args.init_checkpoint) if args.init_checkpoint else None,
        'steps_completed': int(step),
        'best_step': int(best_step),
        'best_val_loss': float(best_val_loss),
        'final_val_eval': final_eval,
        'val_history': val_history,
        'config': {
            'train_ratio': float(args.train_ratio),
            'val_ratio': float(args.val_ratio),
            'gap_steps': int(args.gap_steps),
            'pre_split': bool(args.pre_split),
            'data_fraction': float(data_fraction),
            'effective_train_ratio': float(args.train_ratio) * float(data_fraction),
            'modalities': list(active_modalities),
            'disable_fourier': bool(disable_fourier),
            'disable_category': bool(disable_category),
            'disable_st_tokenizer': bool(disable_st_tokenizer),
            'disable_generator': bool(disable_generator),
            'st_layers': int(st_layers),
            'head_layers': int(head_layers),
            'tokenizer_num_layers': int(st_layers),
            'decoder_num_layers': int(head_layers),
            'from_scratch': bool(from_scratch),
            'batch_size': int(args.batch_size),
            'grad_accum': int(grad_accum),
            'lr': float(args.lr),
            'lora_lr': float(args.lora_lr),
            'flow_lr': float(args.flow_lr),
            'weight_decay': float(args.weight_decay),
            'warmup_steps': int(args.warmup_steps),
            'grad_clip': float(args.grad_clip),
            'max_nodes': int(args.max_nodes),
            'probs': list(probs),
            'seed': int(args.seed),
            'sp_weight': float(args.sp_weight),
            'flow_weight': float(args.flow_weight),
            'ce_weight': float(args.ce_weight),
            'lora_r': int(args.lora_r),
            'lora_alpha': int(args.lora_alpha),
            'max_length': int(args.max_length),
        },
    }
    saved_metrics = save_metrics_json(report, args.metrics_path)
    if saved_metrics:
        report['metrics_path'] = saved_metrics
    print(
        json.dumps(
            {
                'stage': stage_name,
                'checkpoint': saved_ckpt,
                'best_step': int(best_step),
                'best_val_loss': float(best_val_loss),
                'final_val_loss': final_eval['val_loss'],
                'metrics_path': saved_metrics,
            },
            indent=2,
        ),
        flush=True,
    )
    return report
